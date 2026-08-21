#include "scene_stage.hh"
#include "sh_grid.hh"
#include "environment_map.hh"
#include "shadow_map.hh"
#include "placeholders.hh"
#include "light.hh"
#include "misc.hh"
#include "log.hh"
#include <cmath>

#include <cstring>
#include <type_traits>

namespace
{
using namespace tr;

constexpr uint32_t MATERIAL_FLAG_DOUBLE_SIDED = 1<<0;
constexpr uint32_t MATERIAL_FLAG_TRANSIENT = 1<<1;

struct material_buffer
{
    pvec4 albedo_factor;
    pvec4 metallic_roughness_factor;
    pvec4 emission_factor;
    float transmittance;
    float ior;
    float normal_factor;
    uint32_t flags;
    int albedo_tex_id;
    int metallic_roughness_tex_id;
    int normal_tex_id;
    int emission_tex_id;
};

bool all_finite(vec4 value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
        std::isfinite(value.z) && std::isfinite(value.w);
}

bool all_finite(vec3 value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
        std::isfinite(value.z);
}

bool potentially_emissive(const material& source)
{
    if(!all_finite(source.emission_factor))
        return false;
    if(source.emission_tex.first != nullptr)
        return source.emission_factor != vec3(0.0f);
    return source.emission_factor.x > 0.0f ||
        source.emission_factor.y > 0.0f ||
        source.emission_factor.z > 0.0f;
}

material_buffer make_material_buffer(
    const material& source,
    bool albedo_textured,
    bool metallic_roughness_textured,
    bool emission_textured)
{
    material_buffer result{};

    bool albedo_finite = all_finite(source.albedo_factor);
    if(albedo_textured)
        result.albedo_factor = source.albedo_factor;
    else
    {
        vec3 albedo_rgb = albedo_finite ?
            clamp(vec3(source.albedo_factor), vec3(0.0f), vec3(1.0f)) :
            vec3(0.0f);
        float albedo_alpha = std::isfinite(source.albedo_factor.a) ?
            clamp(source.albedo_factor.a, 0.0f, 1.0f) :
            (source.albedo_factor.a < 1.0f ? 0.0f : 1.0f);
        result.albedo_factor = vec4(albedo_rgb, albedo_alpha);
    }

    vec2 metallic_roughness(
        source.metallic_factor, source.roughness_factor
    );
    bool metallic_roughness_finite =
        std::isfinite(metallic_roughness.x) &&
        std::isfinite(metallic_roughness.y);
    if(!metallic_roughness_textured)
    {
        if(metallic_roughness_finite)
        {
            metallic_roughness = clamp(
                metallic_roughness, vec2(0.0f), vec2(1.0f)
            );
        }
        else metallic_roughness = vec2(0.0f, 1.0f);
    }
    result.metallic_roughness_factor = vec4(metallic_roughness, 0.0f, 0.0f);

    bool emission_finite = all_finite(source.emission_factor);
    vec3 emission = emission_textured ?
        source.emission_factor :
        (emission_finite ?
            max(source.emission_factor, vec3(0.0f)) : vec3(0.0f));
    result.emission_factor = vec4(emission, 0.0f);

    result.transmittance = std::isfinite(source.transmittance) ?
        clamp(source.transmittance, 0.0f, 1.0f) :
        (source.transmittance > 0.0f ? 1.0f : 0.0f);
    result.ior = std::isfinite(source.ior) && source.ior > 0.0f ?
        source.ior : 1.45f;
    result.normal_factor = source.normal_factor;
    result.flags =
        (source.double_sided ? MATERIAL_FLAG_DOUBLE_SIDED : 0) |
        (source.transient ? MATERIAL_FLAG_TRANSIENT : 0);
    return result;
}

struct instance_buffer
{
    // -1 if not an area light source, otherwise base index to triangle light
    // array.
    int32_t light_base_id;
    int32_t sh_grid_index;
    uint32_t has_prev_pos_data;
    float shadow_terminator_mul;
    pmat4 model;
    pmat4 model_normal;
    pmat4 model_prev;
    material_buffer mat;
};

struct directional_light_entry
{
    directional_light_entry() = default;
    directional_light_entry(
        const transformable& t,
        const directional_light& dl,
        int shadow_map_index
    ):  color(dl.get_color()), shadow_map_index(shadow_map_index),
        dir(t.get_global_direction()), dir_cutoff(cos(radians(dl.get_angle())))
    {
    }

    pvec3 color;
    int shadow_map_index;
    pvec3 dir;
    float dir_cutoff;
};

struct point_light_entry
{
    point_light_entry() = default;
    point_light_entry(const transformable& t, const point_light& pl, int shadow_map_index)
    :   color(pl.get_color()), dir(vec3(0)), pos(t.get_global_position()),
        radius(pl.get_radius()), dir_cutoff(0.0f), dir_falloff(0.0f),
        cutoff_radius(pl.get_cutoff_radius()), spot_radius(-1.0f),
        shadow_map_index(shadow_map_index), padding(0)
    {
    }

    point_light_entry(const transformable& t, const spotlight& sl, int shadow_map_index)
    :   color(sl.get_color()), dir(t.get_global_direction()),
        pos(t.get_global_position()), radius(sl.get_radius()),
        dir_cutoff(cos(radians(sl.get_cutoff_angle()))),
        dir_falloff(sl.get_falloff_exponent()),
        cutoff_radius(sl.get_cutoff_radius()),
        spot_radius(
            sl.get_cutoff_radius() * tan(radians(sl.get_cutoff_angle()))
        ),
        shadow_map_index(shadow_map_index), padding(0)
    {
    }

    pvec3 color;
    pvec3 dir;
    pvec3 pos;
    float radius;
    float dir_cutoff;
    float dir_falloff;
    float cutoff_radius;
    float spot_radius;
    int shadow_map_index;
    int padding;
};

// These aren't built on the CPU, so this definition is only used for sizeof.
// They're also not supported with rasterization, so they don't carry any shadow
// mapping info.
struct tri_light_entry
{
    pvec3 pos[3];
    uint32_t emission_factor; // R9G9B9E5
    uint32_t instance_id;
    uint32_t primitive_id;
    uint32_t uv[3];
    int emission_tex_id;
};

struct sh_grid_buffer
{
    alignas(16) pmat4 pos_from_world;
    alignas(16) pmat4 normal_from_world;
    pvec3 grid_clamp;
    float pad0;
    pvec3 grid_resolution;
    float pad1;
};

struct shadow_map_entry
{
    // If directional shadow map, number of additional cascades. Otherwise, 0 if
    // perspective, 1 if omni.
    int type;
    float min_bias;
    float max_bias;
    // Index to the cascade buffer, if directional shadow map and type > 0.
    int cascade_index;
    // The actual shadow map data resides in the atlas. This 'rect' defines the
    // portion of the atlas which contains the actual shadow. For omni shadows,
    // this is the +X face, and the faces are arranged as follows:
    //
    // +X +Y +Z
    // -X -Y -Z
    //
    // So -Z would be found at rect.xy + ivec2(rect.z*2, rect.w).
    // xy = origin, zw = width and height
    pvec4 rect;
    pvec4 projection_info;
    // x = near plane
    // z = far plane
    // zw = PCF radius, adjusted for aspect ratio.
    pvec4 range_radius;
    // Takes a world space point to the light's space.
    pmat4 world_to_shadow;
};

struct shadow_map_cascade_entry
{
    // xy = offset
    // z = scale
    // w = bias_scale
    pvec4 offset_scale;
    // Same as shadow_map_entry.rect
    pvec4 rect;
};

struct light_order_push_constants
{
    uint32_t point_light_count;
    uint32_t morton_shift;
    uint32_t morton_bits;
};

struct scene_metadata_buffer
{
    uint32_t instance_count;
    uint32_t point_light_count;
    uint32_t directional_light_count;
    uint32_t tri_light_count;
    pvec4 environment_factor;
    int32_t environment_proj;
    pmat4 environment_to_world;
    pmat4 world_to_environment;
};

struct skinning_push_constants
{
    uint32_t vertex_count;
};

struct extract_tri_light_push_constants
{
    uint32_t triangle_count;
    uint32_t instance_id;
};

struct pre_tranform_push_constants
{
    uint32_t vertex_count;
    uint32_t instance_id;
};

struct temporal_instance_data
{
    uint64_t frame_stamp;
    uint32_t static_base_index;
    uint32_t dynamic_base_index;
    uint32_t group_count;
    mat4 cur_transform;
    mat4 cur_normal_transform;
    mat4 prev_transform;
    mat4 prev_normal_transform;
};

struct temporal_light_data
{
    uint32_t prev_index;
};

template<typename T>
void append_snapshot_value(std::vector<uint8_t>& snapshot, const T& value)
{
    static_assert(
        std::is_trivially_copyable_v<T>,
        "Scene snapshots only support trivially-copyable values."
    );
    const size_t offset = snapshot.size();
    snapshot.resize(offset + sizeof(T));
    std::memcpy(snapshot.data() + offset, &value, sizeof(T));
}

void append_point_light_snapshot(
    std::vector<uint8_t>& snapshot,
    const point_light_entry& light
){
    append_snapshot_value(snapshot, light.color);
    append_snapshot_value(snapshot, light.dir);
    append_snapshot_value(snapshot, light.pos);
    append_snapshot_value(snapshot, light.radius);
    append_snapshot_value(snapshot, light.dir_cutoff);
    append_snapshot_value(snapshot, light.dir_falloff);
    append_snapshot_value(snapshot, light.cutoff_radius);
    append_snapshot_value(snapshot, light.spot_radius);
    append_snapshot_value(snapshot, light.shadow_map_index);
}

void append_directional_light_snapshot(
    std::vector<uint8_t>& snapshot,
    const directional_light_entry& light
){
    append_snapshot_value(snapshot, light.color);
    append_snapshot_value(snapshot, light.shadow_map_index);
    append_snapshot_value(snapshot, light.dir);
    append_snapshot_value(snapshot, light.dir_cutoff);
}

void append_material_snapshot(
    std::vector<uint8_t>& snapshot,
    const material& mat,
    float shadow_terminator_offset
){
    append_snapshot_value(snapshot, mat.albedo_factor);
    append_snapshot_value(snapshot, mat.metallic_factor);
    append_snapshot_value(snapshot, mat.roughness_factor);
    append_snapshot_value(snapshot, mat.emission_factor);
    append_snapshot_value(snapshot, mat.transmittance);
    append_snapshot_value(snapshot, mat.ior);
    append_snapshot_value(snapshot, mat.normal_factor);

    const uint8_t double_sided = mat.double_sided ? 1u : 0u;
    const uint8_t transient = mat.transient ? 1u : 0u;
    append_snapshot_value(snapshot, double_sided);
    append_snapshot_value(snapshot, transient);

    const combined_tex_sampler textures[] = {
        mat.albedo_tex,
        mat.metallic_roughness_tex,
        mat.normal_tex,
        mat.emission_tex
    };
    for(const combined_tex_sampler& texture: textures)
    {
        append_snapshot_value(snapshot, texture.first);
        append_snapshot_value(snapshot, texture.second);
    }
    append_snapshot_value(snapshot, shadow_terminator_offset);
}

const quat face_orientations[6] = {
    glm::quatLookAt(vec3(-1,0,0), vec3(0,1,0)),
    glm::quatLookAt(vec3(1,0,0), vec3(0,1,0)),
    glm::quatLookAt(vec3(0,-1,0), vec3(0,0,1)),
    glm::quatLookAt(vec3(0,1,0), vec3(0,0,1)),
    glm::quatLookAt(vec3(0,0,-1), vec3(0,1,0)),
    glm::quatLookAt(vec3(0,0,1), vec3(0,1,0))
};

vec2 align_cascade(vec2 offset, vec2 area, float scale, uvec2 resolution)
{
    vec2 cascade_step_size = (area*scale)/vec2(resolution);
    return round(offset / cascade_step_size) * cascade_step_size;
}

}

namespace tr
{

scene_stage::scene_stage(device_mask dev, const options& opt)
:   multi_device_stage(dev),
    prev_was_rebuild(false),
    envmap_change_counter(1),
    geometry_change_counter(1),
    light_change_counter(1),
    material_change_counter(1),
    camera_change_counter(1),
    descriptor_change_counter(1),
    temporal_light_revision(1),
    accumulation_revision(1),
    geometry_outdated(true),
    geometry_semantic_outdated(false),
    lights_outdated(true),
    descriptor_sets_initialized(false),
    force_instance_refresh_frames(0),
    cur_scene(nullptr),
    envmap(nullptr),
    ambient(0),
    pre_transformed_vertices(dev),
    group_strategy(opt.group_strategy),
    total_shadow_map_count(0),
    total_cascade_count(0),
    shadow_map_range(0),
    shadow_map_cascade_range(0),
    s_table(dev, true),
    instance_data(dev, 0, vk::BufferUsageFlagBits::eStorageBuffer),
    scene_metadata(dev, sizeof(scene_metadata_buffer), vk::BufferUsageFlagBits::eUniformBuffer),
    directional_light_data(dev, 4, vk::BufferUsageFlagBits::eStorageBuffer),
    point_light_data(dev, max(opt.max_lights * sizeof(point_light_entry), (size_t)4), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc),
    tri_light_data(dev, 4, vk::BufferUsageFlagBits::eStorageBuffer),
    sh_grid_data(dev, 0, vk::BufferUsageFlagBits::eStorageBuffer),
    shadow_map_data(dev, 0, vk::BufferUsageFlagBits::eStorageBuffer),
    camera_data(dev, 0, vk::BufferUsageFlagBits::eStorageBuffer),
    envmap_sampler(
        dev, vk::Filter::eLinear, vk::Filter::eLinear,
        vk::SamplerAddressMode::eRepeat,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0, true, false
    ),
    shadow_sampler(
        dev,
        vk::Filter::eLinear,
        vk::Filter::eLinear,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0,
        true,
        false,
        true
    ),
    sh_grid_sampler(
        dev,
        vk::Filter::eLinear,
        vk::Filter::eLinear,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0,
        true,
        false
    ),
    brdf_integration_sampler(
        dev,
        vk::Filter::eLinear,
        vk::Filter::eLinear,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0,
        true,
        false
    ),
    brdf_integration(dev, get_resource_path("data/brdf_integration.exr")),
    noise_vector_2d(dev, get_resource_path("data/noise_vector_2d.exr")),
    noise_vector_3d(dev, get_resource_path("data/noise_vector_3d.exr")),
    prev_instance_count(0),
    prev_point_light_count(0),
    temporal_tables(dev, max(2 * (opt.max_instances + opt.max_lights) * sizeof(uint32_t), (size_t)4), vk::BufferUsageFlagBits::eStorageBuffer),
    prev_point_light_data(dev, max(opt.max_lights * sizeof(point_light_entry), (size_t)4), vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst),
    scene_desc(dev),
    scene_raster_desc(dev),
    temporal_tables_desc(dev),
    skinning_desc(dev),
    pre_transform_desc(dev),
    opt(opt), stage_timer(dev, "scene update")
{
    skinning.emplace(dev);
    extract_tri_lights.emplace(dev);
    pre_transform.emplace(dev);

    init_descriptor_set_layout();
    {
        shader_source src("shader/skinning.comp");
        skinning_desc.add(src);
        for(const auto&[dev, p]: skinning)
            p.init(src, {&skinning_desc});
    }

    for(const auto&[dev, p]: extract_tri_lights)
    {
        p.init(
            {"shader/extract_tri_lights.comp", opt.pre_transform_vertices ?
                std::map<std::string, std::string>{{"PRE_TRANSFORMED_VERTICES", ""}} :
                std::map<std::string, std::string>()
            }, {&scene_desc}
        );
    }

    {
        shader_source src("shader/pre_transform.comp");
        pre_transform_desc.add(src);
        for(const auto&[dev, p]: pre_transform)
            p.init(src, {&pre_transform_desc, &scene_desc});
    }

    if(opt.shadow_mapping)
    {
        shadow_atlas.reset(new atlas(
            dev, {}, 1, vk::Format::eD32Sfloat,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eDepthStencilAttachment,
            vk::ImageLayout::eShaderReadOnlyOptimal
        ));
    }

    if(dev.get_context()->is_ray_tracing_supported())
    {
        tlas.emplace(dev, opt.max_instances);
        if(opt.track_prev_tlas)
            prev_tlas.emplace(dev, opt.max_instances);

        if(opt.max_lights > 0)
        {
            light_aabb_buffer = gpu_buffer(
                dev, opt.max_lights * sizeof(vk::AabbPositionsKHR),
                vk::BufferUsageFlagBits::eStorageBuffer |
                vk::BufferUsageFlagBits::eTransferDst |
                vk::BufferUsageFlagBits::eShaderDeviceAddress|
                vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR
            );

            const size_t light_blas_count = opt.track_prev_tlas ? 2 : 1;
            for(size_t i = 0; i < light_blas_count; ++i)
            {
                light_blas[i].emplace(
                    dev,
                    std::vector<bottom_level_acceleration_structure::entry>{
                        {nullptr, opt.max_lights, &light_aabb_buffer,
                         mat4(1.0f), true}
                    },
                    false, true, false
                );
            }
        }
    }
}

void scene_stage::set_scene(scene* target)
{
    cur_scene = target;

    events[0].emplace(target->subscribe([this](
        scene&, const add_component<model>&
    ){
        geometry_outdated = true;
        geometry_semantic_outdated = true;
    }));
    events[1].emplace(target->subscribe([this](
        scene&, const remove_component<model>&
    ){
        geometry_outdated = true;
        geometry_semantic_outdated = true;
    }));
    events[2].emplace(target->subscribe([this](scene&, const add_component<point_light>&){ lights_outdated = true; }));
    events[3].emplace(target->subscribe([this](scene&, const remove_component<point_light>&){ lights_outdated = true; }));
    events[4].emplace(target->subscribe([this](scene&, const add_component<directional_light>&){ lights_outdated = true; }));
    events[5].emplace(target->subscribe([this](scene&, const remove_component<directional_light>&){ lights_outdated = true; }));
    events[6].emplace(target->subscribe([this](scene&, const add_component<spotlight>&){ lights_outdated = true; }));
    events[7].emplace(target->subscribe([this](scene&, const remove_component<spotlight>&){ lights_outdated = true; }));
    events[8].emplace(target->subscribe([this](scene&, const add_component<sh_grid>&){ lights_outdated = true; }));
    events[9].emplace(target->subscribe([this](scene&, const remove_component<sh_grid>&){ lights_outdated = true; }));

    prev_was_rebuild = false;
    force_instance_refresh_frames = MAX_FRAMES_IN_FLIGHT;

    envmap_change_counter++;
    geometry_change_counter++;
    light_change_counter++;
    material_change_counter++;
    camera_change_counter++;
    environment_content_snapshot.clear();
    light_content_snapshot.clear();
    material_content_snapshot.clear();
    camera_layout_snapshot.clear();
    geometry_semantic_outdated = false;
    temporal_light_revision++;
    accumulation_revision++;
    environment_state.clear();
    next_environment_state.clear();
    temporal_light_state.clear();
    next_temporal_light_state.clear();
    material_payload_state.clear();
    next_material_payload_state.clear();
    material_texture_state.clear();
    next_material_texture_state.clear();
    material_as_state.clear();
    next_material_as_state.clear();
    emissive_instance_state.clear();
    next_emissive_instance_state.clear();
    joint_state.clear();
    next_joint_state.clear();
    joint_transform_scratch.clear();
    sh_grid_state.clear();
    next_sh_grid_state.clear();
    previous_instance_identities.clear();
    previous_point_light_entries.clear();
    next_point_light_entries.clear();
    backward_instance_ids.clear();
    forward_instance_ids.clear();
    backward_point_light_ids.clear();
    forward_point_light_ids.clear();
    geometry_outdated = true;
    lights_outdated = true;
}

scene* scene_stage::get_scene() const
{
    return cur_scene;
}

bool scene_stage::check_update(uint32_t /*categories*/, uint32_t& prev_counter) const
{
    uint32_t new_counter = 0;
    // HACK: Descriptor sets are currently updated from changes that we aren't tracking here
    // which causes all command buffers to require updating
    /*if (categories & ENVMAP)*/ new_counter += envmap_change_counter;
    /*if (categories & GEOMETRY)*/ new_counter += geometry_change_counter;
    /*if (categories & LIGHT)*/ new_counter += light_change_counter;
    /*if (categories & MATERIAL)*/ new_counter += material_change_counter;
    /*if (categories & CAMERA)*/ new_counter += camera_change_counter;
    // Any scene descriptor replacement invalidates every pre-recorded command
    // buffer that binds the previous set, regardless of its semantic cause.
    new_counter += descriptor_change_counter;
    if(prev_counter != new_counter)
    {
        prev_counter = new_counter;
        return true;
    }
    return false;
}

scene_stage::change_counters scene_stage::get_change_counters() const
{
    return {
        envmap_change_counter,
        geometry_change_counter,
        light_change_counter,
        material_change_counter,
        camera_change_counter
    };
}

bool scene_stage::has_prev_tlas() const
{
    return opt.track_prev_tlas;
}

uint64_t scene_stage::get_temporal_light_revision() const
{
    return temporal_light_revision;
}

uint64_t scene_stage::get_accumulation_revision() const
{
    return accumulation_revision;
}

environment_map* scene_stage::get_environment_map() const
{
    return envmap;
}

vec3 scene_stage::get_ambient() const
{
    return ambient;
}

const std::vector<scene_stage::instance>& scene_stage::get_instances() const
{
    return instances;
}

const std::unordered_map<sh_grid*, texture>& scene_stage::get_sh_grid_textures() const
{
    return sh_grid_textures;
}

descriptor_set& scene_stage::get_descriptors()
{
    return scene_desc;
}

const gpu_buffer& scene_stage::get_camera_data_buffer() const
{
    return camera_data;
}

size_t scene_stage::get_camera_count() const
{
    return camera_data_offsets.size();
}

descriptor_set& scene_stage::get_raster_descriptors()
{
    return scene_raster_desc;
}

descriptor_set& scene_stage::get_temporal_tables()
{
    return temporal_tables_desc;
}

void scene_stage::get_defines(std::map<std::string, std::string>& defines)
{
    if(opt.pre_transform_vertices)
        defines["PRE_TRANSFORMED_VERTICES"];
}

vec2 scene_stage::get_shadow_map_atlas_pixel_margin() const
{
    if(shadow_atlas)
        return vec2(0.5)/vec2(shadow_atlas->get_size());
    else
        return vec2(0);
}

const std::vector<scene_stage::shadow_map_instance>&
scene_stage::get_shadow_maps() const
{
    return shadow_maps;
}

atlas* scene_stage::get_shadow_map_atlas() const
{
    return shadow_atlas.get();
}

bool scene_stage::update_shadow_map_params()
{
    std::vector<uvec2> shadow_map_sizes;

    // Cascades don't count towards this, but do count towards the above.
    total_shadow_map_count = 0;
    total_cascade_count = 0;
    size_t total_viewport_count = 0;

    shadow_maps.clear();
    shadow_map_indices.clear();

    cur_scene->foreach([&](transformable& t, directional_light& dl, directional_shadow_map& spec){
        total_shadow_map_count++;
        total_viewport_count++;

        shadow_map_indices[&dl] = shadow_maps.size();
        shadow_map_instance* sm = &shadow_maps.emplace_back();
        mat4 transform = t.get_global_transform();

        sm->atlas_index = shadow_map_sizes.size();
        sm->map_index = shadow_maps.size()-1;
        sm->face_size = spec.resolution;

        shadow_map_sizes.push_back(spec.resolution);

        // Bias is adjusted here so that it's independent of depth range. The
        // constant is simply so that the values are in similar ranges to other
        // shadow types.
        float bias_scale = 20.0f/abs(spec.depth_range.x - spec.depth_range.y);
        vec2 area_size = abs(vec2(
            spec.x_range.y-spec.x_range.x, spec.y_range.y-spec.y_range.x
        ));
        sm->min_bias = spec.min_bias*bias_scale;
        sm->max_bias = spec.max_bias*bias_scale;
        sm->radius = tan(radians(dl.get_angle()))/area_size;
        vec2 top_offset = spec.cascades.empty() ? vec2(0) : align_cascade(
            spec.cascades[0], area_size, 1.0f, spec.resolution
        );
        camera face_cam;
        face_cam.ortho(
            spec.x_range.x+top_offset.x, spec.x_range.y+top_offset.x,
            spec.y_range.x+top_offset.y, spec.y_range.y+top_offset.y,
            spec.depth_range.x, spec.depth_range.y
        );
        sm->faces = {{face_cam, transform}};

        float cascade_scale = 2.0f;
        for(size_t i = 1; i < spec.cascades.size(); ++i)
        {
            shadow_map_instance::cascade c;
            c.atlas_index = (unsigned)shadow_map_sizes.size();
            shadow_map_sizes.push_back(spec.resolution);
            total_cascade_count++;
            total_viewport_count++;

            vec2 offset = align_cascade(
                spec.cascades[i], area_size, cascade_scale, spec.resolution
            );
            vec4 area = vec4(
                spec.x_range * cascade_scale + offset.x,
                spec.y_range * cascade_scale + offset.y
            );

            c.offset = (top_offset-offset)/
                abs(0.5f*vec2(area.x-area.y, area.z-area.w));
            c.scale = cascade_scale;
            c.bias_scale = sqrt(cascade_scale);
            c.cam = sm->faces[0];
            c.cam.cam.ortho(
                area.x, area.y, area.z, area.w,
                spec.depth_range.x, spec.depth_range.y
            );

            cascade_scale *= 2.0f;
            sm->cascades.push_back(c);
        }
    });

    cur_scene->foreach([&](transformable& t, point_light& pl, point_shadow_map& spec){
        total_shadow_map_count++;

        shadow_map_indices[&pl] = shadow_maps.size();
        shadow_map_instance* sm = &shadow_maps.emplace_back();

        sm->atlas_index = shadow_map_sizes.size();
        sm->map_index = shadow_maps.size()-1;
        sm->face_size = spec.resolution;

        shadow_map_sizes.push_back(spec.resolution*uvec2(3,2));

        mat4 transform = t.get_global_transform();

        sm->min_bias = spec.min_bias;
        sm->max_bias = spec.max_bias;
        sm->radius = vec2(pl.get_radius()); // TODO: Radius scaling for PCF?

        // Omnidirectional
        sm->faces.clear();
        transformable temp;

        temp.set_position(get_matrix_translation(transform));

        for(int i = 0; i < 6; ++i)
        {
            camera face_cam;
            face_cam.perspective(
                90.0f, 1.0f, spec.near, pl.get_cutoff_radius()
            );

            temp.set_orientation(face_orientations[i]);
            sm->faces.push_back({face_cam, temp.get_global_transform()});
            total_viewport_count++;
        }
    });

    cur_scene->foreach([&](transformable& t, spotlight& sl, point_shadow_map& spec){
        mat4 transform = t.get_global_transform();
        shadow_map_indices[&sl] = shadow_maps.size();
        shadow_map_instance* sm = &shadow_maps.emplace_back();

        // Perspective shadow map, if cutoff angle is small enough.
        if(sl.get_cutoff_angle() < 60)
        {
            shadow_map_sizes.push_back(spec.resolution);
            camera face_cam;
            face_cam.perspective(
                sl.get_cutoff_angle()*2, 1.0f,
                spec.near, sl.get_cutoff_radius()
            );
            sm->faces = {{face_cam, transform}};
        }
        // Otherwise, just use omnidirectional shadow map like other point
        // lights
        else
        {
            shadow_map_sizes.push_back(spec.resolution * uvec2(3,2));
            sm->faces.clear();
            transformable temp;
            temp.set_position(get_matrix_translation(transform));
            for(int i = 0; i < 6; ++i)
            {
                camera face_cam;
                temp.set_orientation(face_orientations[i]);
                face_cam.perspective(
                    90.0f, 1.0f, spec.near, sl.get_cutoff_radius()
                );
                sm->faces.push_back({face_cam, temp.get_global_transform()});
            }
        }
        total_viewport_count += sm->faces.size();
        total_shadow_map_count++;

        sm->atlas_index = shadow_map_sizes.size()-1;
        sm->map_index = shadow_maps.size()-1;
        sm->face_size = spec.resolution;
        sm->min_bias = spec.min_bias;
        sm->max_bias = spec.max_bias;
        sm->radius = vec2(sl.get_radius());
    });

    return shadow_atlas->set_sub_textures(shadow_map_sizes, 0);
}

int scene_stage::get_shadow_map_index(const light* l)
{
    auto it = shadow_map_indices.find(l);
    if(it == shadow_map_indices.end())
        return -1;
    return shadow_maps[it->second].map_index;
}

bool scene_stage::refresh_instance_cache(bool* render_state_changed)
{
    uint64_t frame_counter = get_context()->get_frame_counter();
    uint32_t i = 0;
    entity last_object_id = INVALID_ENTITY;
    group_cache.clear();

    prev_instance_count = backward_instance_ids.size();
    backward_instance_ids.clear();

    // set_scene() clears the temporal identity cache. Treat that as a topology
    // refresh even if the newly selected scene happens to reuse every slot.
    bool scene_changed =
        previous_instance_identities.size() != instances.size();
    bool transform_changed = false;

    auto add_instances = [&](bool static_mesh, bool static_transformable){
        cur_scene->foreach([&](entity id, transformable& t, model& mod, temporal_instance_data* td){
            // If requesting dynamic meshes, we don't care about the
            // transformable staticness any more.
            if(static_mesh && static_transformable != t.is_static())
                return;

            mat4 transform;
            mat4 normal_transform;
            mat4 prev_transform;
            uint32_t prev_i = 0xFFFFFFFFu;

            if(td)
            {
                if(td->group_count == mod.group_count())
                    prev_i = static_mesh ? td->static_base_index : td->dynamic_base_index;
                if(static_mesh) td->static_base_index = i;
                else td->dynamic_base_index = i;

                td->group_count = mod.group_count();

                if(td->frame_stamp == frame_counter || t.is_static())
                {
                    td->frame_stamp = frame_counter;
                    transform = td->cur_transform;
                    normal_transform = td->cur_normal_transform;
                    prev_transform = td->prev_transform;
                }
                else
                {
                    transform = t.get_global_transform();
                    normal_transform = t.get_global_inverse_transpose_transform();
                    prev_transform = td->cur_transform;
                    td->frame_stamp = frame_counter;
                    td->prev_transform = td->cur_transform;
                    td->prev_normal_transform = td->cur_normal_transform;
                    td->cur_transform = transform;
                    td->cur_normal_transform = normal_transform;
                }
            }
            else
            {
                transform = t.get_global_transform();
                normal_transform = t.get_global_inverse_transpose_transform();
                prev_transform = transform;
                cur_scene->attach(id, temporal_instance_data{
                    frame_counter,
                    static_mesh ? i : 0xFFFFFFFFu,
                    static_mesh ? 0xFFFFFFFFu : i,
                    (uint32_t)mod.group_count(), transform, normal_transform, transform, normal_transform
                });
            }

            bool flip_winding_order = flipped_winding_order(transform);
            for(const auto& vg: mod)
            {
                bool is_static = !vg.m->is_skinned() && !vg.m->get_animation_source();
                if(static_mesh != is_static)
                    continue;

                if(i == instances.size())
                {
                    instances.push_back({
                        mat4(0),
                        mat4(0),
                        mat4(0),
                        nullptr,
                        nullptr,
                        0u,
                        nullptr,
                        frame_counter,
                        flip_winding_order
                    });
                    scene_changed = true;
                }
                instance& inst = instances[i];
                // A temporal instance ID is only meaningful when it still
                // names the same mesh/material slot. A model replacement can
                // keep the same group count while changing triangle counts;
                // mapping that old primitive ID into the new mesh can index
                // past its buffers (and reusing an old path with a different
                // material is invalid even when the topology happens to fit).
                const bool temporal_slot_matches =
                    prev_i < previous_instance_identities.size() &&
                    previous_instance_identities[prev_i].m == vg.m &&
                    previous_instance_identities[prev_i].mat == &vg.mat &&
                    previous_instance_identities[prev_i].mod == &mod;
                const uint32_t mapped_prev_i =
                    temporal_slot_matches ? prev_i : 0xFFFFFFFFu;

                // Opaque and face-culling flags are baked into the BLAS. Fold
                // them into its cache key so mutable material flags cannot
                // accidentally reuse an incompatible acceleration structure.
                uint64_t blas_id = hash_combine(
                    vg.m->get_id(), uint64_t(vg.mat.double_sided)
                );
                blas_id = hash_combine(
                    blas_id, uint64_t(vg.mat.potentially_transparent())
                );
                assign_group_cache(
                    blas_id,
                    static_mesh,
                    static_transformable,
                    id,
                    last_object_id
                );

                if(inst.mat != &vg.mat)
                {
                    inst.mat = &vg.mat;
                    inst.last_refresh_frame = frame_counter;
                }
                const uint64_t mesh_id = vg.m->get_id();
                if(inst.m != vg.m || inst.mesh_id != mesh_id)
                {
                    inst.m = vg.m;
                    inst.mesh_id = mesh_id;
                    inst.prev_transform = mat4(0);
                    inst.last_refresh_frame = frame_counter;
                    scene_changed = true;
                }
                if(inst.mod != &mod)
                {
                    inst.mod = &mod;
                    inst.prev_transform = mat4(0);
                    inst.last_refresh_frame = frame_counter;
                    scene_changed = true;
                }

                if(inst.last_refresh_frame+1 >= frame_counter || !t.is_static())
                {
                    if(inst.prev_transform != prev_transform)
                    {
                        inst.prev_transform = prev_transform;
                        inst.last_refresh_frame = frame_counter;
                    }
                    if(inst.transform != transform)
                    {
                        inst.transform = transform;
                        inst.normal_transform = normal_transform;
                        inst.last_refresh_frame = frame_counter;
                        transform_changed = true;
                    }
                }
                backward_instance_ids.push_back(mapped_prev_i);
                if(prev_i != 0xFFFFFFFFu)
                    prev_i++;
                ++i;
            }
        });
    };
    add_instances(true, true);
    add_instances(true, false);
    add_instances(false, false);
    if(instances.size() > i)
    {
        instances.resize(i);
        scene_changed = true;
    }

    if(scene_changed)
        ensure_blas();

    if(instances.size() > opt.max_instances)
        throw std::runtime_error("The scene has more meshes than max_instances allows!");

    if(scene_changed)
    {
        previous_instance_identities.resize(instances.size());
        for(size_t identity_index = 0;
            identity_index < instances.size();
            ++identity_index)
        {
            const instance& inst = instances[identity_index];
            previous_instance_identities[identity_index] = {
                inst.mat, inst.m, inst.mod
            };
        }
    }

    if(render_state_changed)
        *render_state_changed |= scene_changed || transform_changed;
    return scene_changed;
}

void scene_stage::ensure_blas()
{
    if(!get_context()->is_ray_tracing_supported())
        return;
    bool built_one = false;
    // Goes through all groups and ensures they have valid BLASes.
    size_t offset = 0;
    std::vector<bottom_level_acceleration_structure::entry> entries;
    for(const instance_group& group: group_cache)
    {
        auto it = blas_cache.find(group.id);
        if(it != blas_cache.end())
        {
            offset += group.size;
            continue;
        }

        if(!built_one)
            TR_LOG("Building acceleration structures");

        built_one = true;

        entries.clear();
        bool double_sided = false;
        for(size_t i = 0; i < group.size; ++i, ++offset)
        {
            const instance& inst = instances[offset];
            if(inst.mat->double_sided) double_sided = true;
            entries.push_back({
                inst.m,
                0, nullptr,
                group.static_transformable ? inst.transform : mat4(1),
                !inst.mat->potentially_transparent()
            });
        }

        bool dynamic = group_strategy == blas_strategy::ALL_MERGED_STATIC ? false : !group.static_mesh;
        blas_info info;
        info.blas[0] = bottom_level_acceleration_structure(
            get_device_mask(), entries, !double_sided, dynamic, group.static_mesh
        );
        if (dynamic && opt.track_prev_tlas)
        {
            info.blas[1] = bottom_level_acceleration_structure(
                get_device_mask(), entries, !double_sided, true, false
            );
        }
        blas_cache.emplace(group.id, std::move(info));
    }
    if(built_one)
        TR_LOG("Finished building acceleration structures");
}

void scene_stage::assign_group_cache(
    uint64_t id,
    bool static_mesh,
    bool static_transformable,
    entity object_index,
    entity& last_object_index
){
    switch(group_strategy)
    {
    case blas_strategy::PER_MATERIAL:
        group_cache.push_back({id, 1, static_mesh, false});
        break;
    case blas_strategy::PER_MODEL:
        if(last_object_index == object_index)
        {
            instance_group& group = group_cache.back();
            group.id = hash_combine(group.id, id);
            if(!static_mesh) group.static_mesh = false;
            group.size++;
        }
        else group_cache.push_back({id, 1, static_mesh, false});
        break;
    case blas_strategy::STATIC_MERGED_DYNAMIC_PER_MODEL:
        if(group_cache.size() == 0)
        {
            bool is_static = static_mesh && static_transformable;
            group_cache.push_back({
                id, 1, static_mesh, is_static
            });
        }
        else
        {
            instance_group& group = group_cache.back();
            bool prev_is_static = group.static_mesh && group.static_transformable;
            bool is_static = static_mesh && static_transformable;
            if(prev_is_static && is_static)
            {
                group.id = hash_combine(group.id, id);
                group.size++;
            }
            else
            {
                if(last_object_index == object_index)
                {
                    group.id = hash_combine(group.id, id);
                    if(!static_mesh) group.static_mesh = false;
                    group.size++;
                }
                else group_cache.push_back({id, 1, static_mesh, false});
            }
        }
        break;
    case blas_strategy::ALL_MERGED_STATIC:
        {
            if(group_cache.size() == 0)
                group_cache.push_back({0, 0, true, true});
            instance_group& group = group_cache.back();
            group.id = hash_combine(group.id, id);
            if(!static_mesh) group.static_mesh = false;
            group.size++;
        }
        break;
    }
    last_object_index = object_index;
}

bool scene_stage::reserve_pre_transformed_vertices(size_t max_vertex_count)
{
    if(!get_context()->is_ray_tracing_supported())
        return false;

    bool ret = false;
    for(auto[dev, ptv]: pre_transformed_vertices)
    {
        if(ptv.count < max_vertex_count)
        {
            ptv.buf = create_buffer(
                dev,
                {
                    {}, max_vertex_count * sizeof(mesh::vertex),
                    vk::BufferUsageFlagBits::eVertexBuffer|vk::BufferUsageFlagBits::eStorageBuffer,
                    vk::SharingMode::eExclusive
                },
                VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
            );
            ptv.count = max_vertex_count;
            ret = true;
        }
    }
    return ret;
}

void scene_stage::clear_pre_transformed_vertices()
{
    if(!get_context()->is_ray_tracing_supported())
        return;

    for(auto[dev, ptv]: pre_transformed_vertices)
    {
        if(ptv.count != 0)
        {
            ptv.buf.drop();
            ptv.count = 0;
        }
    }
}

bool scene_stage::update_temporal_tables(uint32_t frame_index)
{
    forward_instance_ids.clear();
    forward_instance_ids.resize(prev_instance_count, 0xFFFFFFFFu);
    forward_point_light_ids.clear();
    forward_point_light_ids.resize(prev_point_light_count, 0xFFFFFFFFu);

    for(uint32_t new_id = 0; new_id < backward_instance_ids.size(); ++new_id)
    {
        uint32_t& prev_id = backward_instance_ids[new_id];
        if(prev_id < forward_instance_ids.size())
            forward_instance_ids[prev_id] = new_id;
        else prev_id = 0xFFFFFFFFu;
    }
    for(uint32_t new_id = 0; new_id < backward_point_light_ids.size(); ++new_id)
    {
        uint32_t& prev_id = backward_point_light_ids[new_id];
        if(prev_id < forward_point_light_ids.size())
            forward_point_light_ids[prev_id] = new_id;
        else prev_id = 0xFFFFFFFFu;
    }

    size_t alignment = get_device_mask().get_min_storage_buffer_alignment();
    size_t instance_backward_map_offset =  0;
    size_t instance_forward_map_offset = align_up_to(
        instance_backward_map_offset + std::max((size_t)1, backward_instance_ids.size()) * sizeof(uint32_t),
        alignment
    );
    size_t point_light_backward_map_offset = align_up_to(
        instance_forward_map_offset + std::max((size_t)1, forward_instance_ids.size()) * sizeof(uint32_t),
        alignment
    );
    size_t point_light_forward_map_offset = align_up_to(
        point_light_backward_map_offset + std::max((size_t)1, backward_point_light_ids.size()) * sizeof(uint32_t),
        alignment
    );
    size_t end_offset = point_light_forward_map_offset + std::max((size_t)1, forward_point_light_ids.size()) * sizeof(uint32_t);

    bool descriptor_outdated = temporal_tables.resize(end_offset);
    const uint32_t invalid_id = 0xFFFFFFFFu;
    auto update_table = [&](const std::vector<uint32_t>& table, size_t offset)
    {
        if(table.empty())
        {
            // Empty storage-buffer ranges still occupy one uint so Vulkan can
            // bind them.  Initialize that dummy entry as an invalid mapping;
            // its shader-visible length is one, so leaving it undefined would
            // turn an accidental index zero into a random valid ID.
            temporal_tables.update(
                frame_index, &invalid_id, offset, sizeof(invalid_id)
            );
        }
        else
        {
            temporal_tables.update(
                frame_index, table.data(), offset,
                table.size() * sizeof(uint32_t)
            );
        }
    };
    update_table(backward_instance_ids, instance_backward_map_offset);
    update_table(forward_instance_ids, instance_forward_map_offset);
    update_table(backward_point_light_ids, point_light_backward_map_offset);
    update_table(forward_point_light_ids, point_light_forward_map_offset);
    return descriptor_outdated;
}

void scene_stage::update(uint32_t frame_index)
{
    if(!cur_scene) return;

    bool descriptor_ranges_outdated = false;
    bool accumulation_outdated = false;
    uint64_t frame_counter = get_context()->get_frame_counter();
    auto append_float_bits = [](std::vector<uint32_t>& state, float value)
    {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(value));
        memcpy(&bits, &value, sizeof(bits));
        state.push_back(bits);
    };
    auto append_pointer_bits = [](std::vector<uint32_t>& state, const void* value)
    {
        uintptr_t bits = reinterpret_cast<uintptr_t>(value);
        state.push_back(uint32_t(bits));
        if constexpr(sizeof(uintptr_t) > sizeof(uint32_t))
            state.push_back(uint32_t(bits >> 32u));
    };
    auto append_matrix_bits = [&](std::vector<uint32_t>& state, const mat4& value)
    {
        for(int column = 0; column < 4; ++column)
            for(int row = 0; row < 4; ++row)
                append_float_bits(state, value[column][row]);
    };

    environment_map* new_envmap = tr::get_environment_map(*cur_scene);
    const bool envmap_resource_changed = new_envmap != envmap;
    // Factor/projection changes alter uploaded scene metadata and therefore
    // the semantic ENVMAP counter. Only replacing the texture object requires
    // rebuilding the shared scene descriptor; resetting it for an in-place
    // factor change can retire a set still referenced by another frame slot.
    std::vector<uint8_t> new_environment_snapshot;
    append_snapshot_value(new_environment_snapshot, new_envmap);
    const pvec4 uploaded_environment_factor = new_envmap ?
        pvec4(new_envmap->get_factor(), 1.0f) : pvec4(0.0f);
    const int32_t uploaded_environment_projection = new_envmap ?
        int32_t(new_envmap->get_projection()) : -1;
    append_snapshot_value(
        new_environment_snapshot, uploaded_environment_factor
    );
    append_snapshot_value(
        new_environment_snapshot, uploaded_environment_projection
    );

    bool envmap_outdated =
        new_environment_snapshot != environment_content_snapshot;
    envmap = new_envmap;
    if(envmap_outdated)
    {
        environment_content_snapshot = std::move(
            new_environment_snapshot
        );
        envmap_change_counter++;
        envmap_outdated = true;
        accumulation_outdated = true;
    }

    vec3 new_ambient = tr::get_ambient_light(*cur_scene);
    if(ambient != new_ambient)
    {
        ambient = new_ambient;
        lights_outdated = true;
        accumulation_outdated = true;
    }

    const bool geometry_content_changed =
        refresh_instance_cache(&accumulation_outdated);
    geometry_outdated |= geometry_content_changed;
    track_shadow_maps(*cur_scene);

    // Point/spot lights have explicit previous-frame buffers and ID maps.
    // Environment and directional lights do not, so retain an exact CPU-side
    // state signature and let temporal consumers reject history on change.
    std::vector<uint32_t>& new_temporal_light_state =
        next_temporal_light_state;
    new_temporal_light_state.clear();
    auto append_uint = [&](uint32_t value)
    {
        new_temporal_light_state.push_back(value);
    };
    auto append_float = [&](float value)
    {
        append_float_bits(new_temporal_light_state, value);
    };

    std::vector<uint32_t>& new_environment_state = next_environment_state;
    new_environment_state.clear();
    auto append_environment_uint = [&](uint32_t value)
    {
        new_environment_state.push_back(value);
        append_uint(value);
    };
    auto append_environment_float = [&](float value)
    {
        append_float_bits(new_environment_state, value);
        append_float(value);
    };

    // Materials are public mutable structs, so adding/removing scene
    // components is not sufficient change tracking. Numeric payload, sampled
    // image identity and flags baked into BLAS geometry have deliberately
    // separate invalidation paths.
    std::vector<uint32_t>& new_material_payload_state =
        next_material_payload_state;
    std::vector<uint32_t>& new_material_texture_state =
        next_material_texture_state;
    std::vector<uint32_t>& new_material_as_state = next_material_as_state;
    std::vector<uint32_t>& new_emissive_instance_state =
        next_emissive_instance_state;
    size_t tri_light_count = 0;
    size_t vertex_count = 0;
    bool refresh_instance_data =
        force_instance_refresh_frames > 0 || opt.alloc_sh_grids;
    constexpr size_t material_payload_word_count = 15;
    constexpr size_t material_texture_pointer_count = 8;
    constexpr size_t pointer_word_count =
        sizeof(uintptr_t) / sizeof(uint32_t);
    constexpr size_t material_texture_word_count =
        material_texture_pointer_count * pointer_word_count;
    constexpr size_t material_as_word_count = 2;
    static_assert(sizeof(float) == sizeof(uint32_t));
    static_assert(sizeof(uintptr_t) == sizeof(uint32_t) ||
                  sizeof(uintptr_t) == 2 * sizeof(uint32_t));
    new_material_payload_state.resize(
        instances.size() * material_payload_word_count
    );
    new_material_texture_state.resize(
        instances.size() * material_texture_word_count
    );
    new_material_as_state.resize(
        instances.size() * material_as_word_count
    );
    new_emissive_instance_state.resize(
        opt.gather_emissive_triangles ? instances.size() : 0
    );
    for(size_t instance_index = 0;
        instance_index < instances.size();
        ++instance_index)
    {
        const instance& inst = instances[instance_index];
        const material& mat = *inst.mat;
        bool emissive = potentially_emissive(mat);
        if(emissive)
            tri_light_count += inst.m->get_indices().size() / 3;
        vertex_count += inst.m->get_indices().size();
        if(inst.last_refresh_frame + MAX_FRAMES_IN_FLIGHT >= frame_counter)
            refresh_instance_data = true;

        // This model parameter is stored next to the material in the GPU
        // instance record and is mutable without a scene event as well.
        const float material_payload[] = {
            inst.mod->get_shadow_terminator_offset(),
            mat.albedo_factor[0],
            mat.albedo_factor[1],
            mat.albedo_factor[2],
            mat.albedo_factor[3],
            mat.metallic_factor,
            mat.roughness_factor,
            mat.normal_factor,
            mat.ior,
            mat.emission_factor[0],
            mat.emission_factor[1],
            mat.emission_factor[2],
            mat.transmittance
        };
        static_assert(
            sizeof(material_payload) ==
                (material_payload_word_count - 2) * sizeof(uint32_t)
        );
        uint32_t* payload_words = new_material_payload_state.data() +
            instance_index * material_payload_word_count;
        memcpy(payload_words, material_payload, sizeof(material_payload));
        payload_words[material_payload_word_count - 2] =
            mat.double_sided ? 1u : 0u;
        payload_words[material_payload_word_count - 1] =
            mat.transient ? 1u : 0u;

        uint32_t* as_words = new_material_as_state.data() +
            instance_index * material_as_word_count;
        as_words[0] = mat.double_sided ? 1u : 0u;
        as_words[1] = mat.potentially_transparent() ? 1u : 0u;
        if(opt.gather_emissive_triangles)
        {
            new_emissive_instance_state[instance_index] =
                emissive ? 1u : 0u;
        }

        const void* texture_pointers[] = {
            mat.albedo_tex.first,
            mat.albedo_tex.second,
            mat.metallic_roughness_tex.first,
            mat.metallic_roughness_tex.second,
            mat.normal_tex.first,
            mat.normal_tex.second,
            mat.emission_tex.first,
            mat.emission_tex.second
        };
        static_assert(
            sizeof(texture_pointers) / sizeof(texture_pointers[0]) ==
                material_texture_pointer_count
        );
        uint32_t* texture_words = new_material_texture_state.data() +
            instance_index * material_texture_word_count;
        for(size_t pointer_index = 0;
            pointer_index < material_texture_pointer_count;
            ++pointer_index)
        {
            uintptr_t bits = reinterpret_cast<uintptr_t>(
                texture_pointers[pointer_index]
            );
            size_t word_index = pointer_index * pointer_word_count;
            texture_words[word_index] = uint32_t(bits);
            if constexpr(sizeof(uintptr_t) > sizeof(uint32_t))
                texture_words[word_index + 1] = uint32_t(bits >> 32u);
        }
    }
    bool material_payload_changed =
        new_material_payload_state != material_payload_state;
    bool material_textures_changed =
        new_material_texture_state != material_texture_state;
    bool material_as_changed = new_material_as_state != material_as_state;
    bool emissive_instances_changed =
        new_emissive_instance_state != emissive_instance_state;
    if(material_payload_changed || material_textures_changed ||
        material_as_changed)
    {
        material_change_counter++;
        accumulation_outdated = true;
        if(material_textures_changed)
        {
            force_instance_refresh_frames = MAX_FRAMES_IN_FLIGHT;
            refresh_instance_data = true;
        }

        auto state_slice_matches = [](
            const std::vector<uint32_t>& previous,
            size_t previous_index,
            const std::vector<uint32_t>& current,
            size_t current_index,
            size_t words_per_instance)
        {
            size_t previous_offset = previous_index * words_per_instance;
            size_t current_offset = current_index * words_per_instance;
            if(previous_offset + words_per_instance > previous.size() ||
               current_offset + words_per_instance > current.size())
                return false;
            return std::equal(
                previous.begin() + previous_offset,
                previous.begin() + previous_offset + words_per_instance,
                current.begin() + current_offset
            );
        };
        // There is no previous-material payload buffer. Invalidate only the
        // temporal instance mappings whose material state changed; unrelated
        // pixels retain ReSTIR history instead of paying a full-screen reset.
        for(size_t current_index = 0;
            current_index < backward_instance_ids.size();
            ++current_index)
        {
            uint32_t previous_index = backward_instance_ids[current_index];
            bool has_previous = previous_index != 0xFFFFFFFFu;
            bool payload_matches =
                has_previous && state_slice_matches(
                    material_payload_state, previous_index,
                    new_material_payload_state, current_index,
                    material_payload_word_count
                );
            bool texture_matches =
                has_previous && state_slice_matches(
                    material_texture_state, previous_index,
                    new_material_texture_state, current_index,
                    material_texture_word_count
                );
            bool as_matches =
                has_previous && state_slice_matches(
                    material_as_state, previous_index,
                    new_material_as_state, current_index,
                    material_as_word_count
                );
            // Numeric/AS changes use the existing per-instance staging refresh
            // window. Texture changes can renumber every sampler-table entry,
            // so they retain the global refresh above.
            if(!payload_matches || !as_matches)
            {
                instances[current_index].last_refresh_frame = frame_counter;
                refresh_instance_data = true;
            }
            if(!payload_matches || !texture_matches || !as_matches)
                backward_instance_ids[current_index] = 0xFFFFFFFFu;
        }
    }
    if(material_payload_changed)
        material_payload_state.swap(new_material_payload_state);
    if(material_textures_changed)
    {
        material_texture_state.swap(new_material_texture_state);
        // Rebuild the sampler table and replace the texture descriptor set,
        // but do not rebuild acceleration structures.
        descriptor_ranges_outdated = true;
    }
    if(material_as_changed)
    {
        material_as_state.swap(new_material_as_state);
        geometry_outdated = true;
        // refresh_instance_cache() already built group_cache using the new
        // material flags; populate any newly keyed BLAS entries now.
        ensure_blas();
    }
    if(emissive_instances_changed)
    {
        emissive_instance_state.swap(new_emissive_instance_state);
        // The extraction pass records one dispatch per emissive instance.
        // Re-record that command topology without rebuilding acceleration
        // structures when emission crosses the zero/non-zero boundary.
        lights_outdated = true;
    }
    uintptr_t env_identity = reinterpret_cast<uintptr_t>(envmap);
    append_environment_uint(uint32_t(env_identity));
    if constexpr(sizeof(uintptr_t) > sizeof(uint32_t))
        append_environment_uint(uint32_t(env_identity >> 32u));
    if(envmap)
    {
        vec3 factor = envmap->get_factor();
        append_environment_float(factor.x);
        append_environment_float(factor.y);
        append_environment_float(factor.z);
        append_environment_uint(uint32_t(envmap->get_projection()));
        mat4 transform = envmap->get_global_transform();
        for(int column = 0; column < 4; ++column)
            for(int row = 0; row < 4; ++row)
                append_environment_float(transform[column][row]);
    }
    if(new_environment_state != environment_state)
    {
        environment_state.swap(new_environment_state);
        // envmap_stage records the factor/projection into push constants, so
        // an in-place mutation needs the same invalidation as replacing the
        // component.  Avoid a redundant increment when replacement was
        // already detected above.
        if(!envmap_outdated)
        {
            envmap_change_counter++;
            envmap_outdated = true;
        }
    }
    append_uint(uint32_t(cur_scene->count<directional_light>()));
    cur_scene->foreach(
        [&](transformable& t, directional_light& dl)
        {
            vec3 color = dl.get_color();
            vec3 direction = t.get_global_direction();
            append_float(color.x);
            append_float(color.y);
            append_float(color.z);
            append_float(direction.x);
            append_float(direction.y);
            append_float(direction.z);
            append_float(dl.get_angle());
            append_uint(uint32_t(get_shadow_map_index(&dl)));
        }
    );
    if(new_temporal_light_state != temporal_light_state)
    {
        temporal_light_state.swap(new_temporal_light_state);
        temporal_light_revision++;
        accumulation_outdated = true;
    }

    std::vector<uint32_t>& new_joint_state = next_joint_state;
    new_joint_state.clear();
    joint_transform_scratch.clear();
    cur_scene->foreach([&](model& mod){
        if(mod.has_joints_buffer())
        {
            append_pointer_bits(new_joint_state, &mod);
            size_t joint_count = mod.get_joints().size();
            new_joint_state.push_back(uint32_t(joint_count));
            size_t transform_offset = joint_transform_scratch.size();
            joint_transform_scratch.resize(transform_offset + joint_count);
            mat4* transform_output = joint_count == 0 ? nullptr :
                joint_transform_scratch.data() + transform_offset;
            mod.update_joints(
                frame_index, transform_output
            );
            for(size_t i = 0; i < joint_count; ++i)
                append_matrix_bits(
                    new_joint_state,
                    joint_transform_scratch[transform_offset + i]
                );
        }
    });
    if(new_joint_state != joint_state)
    {
        joint_state.swap(new_joint_state);
        accumulation_outdated = true;
        // Previous skinned positions, the previous TLAS and stable instance
        // mappings preserve local temporal correspondence. Previous skinned
        // normals/tangents are not retained, so affected pixels remain subject
        // to the renderer's normal/visibility rejection; unrelated pixels must
        // not lose ReSTIR history through temporal_light_revision.
    }

    if(geometry_outdated || material_textures_changed)
    {
        s_table.update_scene(this);
    }

    size_t instance_data_size = sizeof(instance_buffer) * instances.size();
    descriptor_ranges_outdated |=
        instance_data.get_size() != instance_data_size;
    if(instance_data.resize(instance_data_size))
    {
        // A growth replaces every per-frame staging allocation. Populate all
        // instances in each ring slot instead of leaving unchanged entries
        // uninitialized after their usual per-instance early return.
        force_instance_refresh_frames = MAX_FRAMES_IN_FLIGHT;
        refresh_instance_data = true;
    }
    if(refresh_instance_data)
    {
        size_t light_base_id = 0;
        instance_data.foreach<instance_buffer>(
            frame_index, instances.size(),
            [&](instance_buffer& inst, size_t i){
                if(potentially_emissive(*instances[i].mat))
                {
                    inst.light_base_id = light_base_id;
                    light_base_id +=
                        instances[i].m->get_indices().size() / 3;
                }
                else inst.light_base_id = -1;

                // Skip unchanged instances.
                if(
                    force_instance_refresh_frames == 0 &&
                    !opt.alloc_sh_grids &&
                    instances[i].last_refresh_frame +
                        MAX_FRAMES_IN_FLIGHT < frame_counter
                ) return;

                pmat4 model = instances[i].transform;
                inst.model = model;
                inst.model_normal = instances[i].normal_transform;
                inst.model_prev = instances[i].prev_transform;
                int index = -1;
                if(opt.alloc_sh_grids &&
                   !get_sh_grid(*cur_scene, model[3], &index))
                    get_largest_sh_grid(*cur_scene, &index);
                inst.sh_grid_index = index;
                inst.has_prev_pos_data =
                    instances[i].m->get_animation_source() != nullptr;
                inst.shadow_terminator_mul = 1.0f/(
                    1.0f - 0.5f *
                        instances[i].mod->get_shadow_terminator_offset()
                );

                const material& mat = *instances[i].mat;
                int albedo_tex_id = s_table.find_tex_id(mat.albedo_tex);
                int metallic_roughness_tex_id =
                    s_table.find_tex_id(mat.metallic_roughness_tex);
                int normal_tex_id = s_table.find_tex_id(mat.normal_tex);
                int emission_tex_id = s_table.find_tex_id(mat.emission_tex);

                // Material fields are publicly mutable. Sanitize untextured
                // factors once at the upload boundary; textured factors retain
                // multiply-then-clamp semantics and are checked after sampling.
                inst.mat = make_material_buffer(
                    mat,
                    albedo_tex_id >= 0,
                    metallic_roughness_tex_id >= 0,
                    emission_tex_id >= 0
                );
                inst.mat.albedo_tex_id = albedo_tex_id;
                inst.mat.metallic_roughness_tex_id =
                    metallic_roughness_tex_id;
                inst.mat.normal_tex_id = normal_tex_id;
                inst.mat.emission_tex_id = emission_tex_id;
            }
        );
    }
    if(force_instance_refresh_frames > 0) force_instance_refresh_frames--;

    size_t sh_grid_count = cur_scene->count<sh_grid>();
    std::vector<uint32_t>& new_sh_grid_state = next_sh_grid_state;
    new_sh_grid_state.clear();
    new_sh_grid_state.push_back(uint32_t(sh_grid_count));
    cur_scene->foreach([&](transformable& t, sh_grid& grid) {
        append_pointer_bits(new_sh_grid_state, &grid);
        uvec3 resolution = grid.get_resolution();
        new_sh_grid_state.push_back(resolution.x);
        new_sh_grid_state.push_back(resolution.y);
        new_sh_grid_state.push_back(resolution.z);
        new_sh_grid_state.push_back(uint32_t(grid.get_order()));
        append_float_bits(new_sh_grid_state, grid.get_radius());
        append_matrix_bits(new_sh_grid_state, t.get_global_transform());
    });
    if(new_sh_grid_state != sh_grid_state)
    {
        sh_grid_state.swap(new_sh_grid_state);
        accumulation_outdated = true;
    }
    size_t sh_grid_data_size = sizeof(sh_grid_buffer) * sh_grid_count;
    descriptor_ranges_outdated |=
        sh_grid_data.get_size() != sh_grid_data_size;
    descriptor_ranges_outdated |= sh_grid_data.resize(sh_grid_data_size);
    sh_grid_data.map<sh_grid_buffer>(
        frame_index,
        [&](sh_grid_buffer* sh_data){
            size_t i =0;
            cur_scene->foreach([&](transformable& t, sh_grid& s) {
                sh_data[i].grid_clamp = 0.5f/vec3(s.get_resolution());
                sh_data[i].grid_resolution = s.get_resolution();
                mat4 transform = t.get_global_transform();
                quat orientation = get_matrix_orientation(transform);
                sh_data[i].pos_from_world = glm::affineInverse(transform);
                sh_data[i].normal_from_world = mat4(inverse(orientation));

                if(sh_grid_textures.count(&s) == 0)
                {
                    sh_grid_textures.emplace(&s, s.create_texture(get_device_mask()));
                    lights_outdated = true;
                }
                ++i;
            });
        }
    );

    //auto& si = cur_scene->scene_infos[dev->index];

    camera_data_offsets.clear();
    size_t start_offset = 0;
    std::vector<entity> camera_entities = get_sorted_cameras(*cur_scene);
    std::vector<uint8_t> new_camera_layout_snapshot;
    for(entity id: camera_entities)
    {
        camera* cam = cur_scene->get<camera>(id);
        append_snapshot_value(new_camera_layout_snapshot, id);
        append_snapshot_value(
            new_camera_layout_snapshot,
            int32_t(cam->get_projection_type())
        );
        size_t buf_size = camera::get_projection_type_uniform_buffer_size(cam->get_projection_type()) * 2;
        camera_data_offsets.push_back({start_offset, buf_size});
        start_offset += buf_size;
    }
    const bool camera_layout_changed =
        new_camera_layout_snapshot != camera_layout_snapshot;
    if(camera_layout_changed)
    {
        camera_layout_snapshot = std::move(new_camera_layout_snapshot);
        camera_change_counter++;
    }
    descriptor_ranges_outdated |= camera_data.get_size() != start_offset;
    descriptor_ranges_outdated |= camera_data.resize(start_offset);
    old_camera_data.resize(start_offset);
    camera_data.map<uint8_t>(
        frame_index, [&](uint8_t* data){
            uint8_t* old_data = old_camera_data.data();
            size_t i = 0;
            for(entity id: camera_entities)
            {
                camera* cam = cur_scene->get<camera>(id);
                transformable* t = cur_scene->get<transformable>(id);
                uint8_t* cur_data = data + camera_data_offsets[i].first;
                size_t buf_size = camera::get_projection_type_uniform_buffer_size(cam->get_projection_type());
                cam->write_uniform_buffer(*t, cur_data);
                // A switched/reordered camera has no compatible previous
                // transform. Pair it with itself for this frame so motion
                // vectors remain finite while temporal renderers hard-reset.
                memcpy(
                    cur_data + buf_size,
                    camera_layout_changed ? cur_data : old_data,
                    buf_size
                );
                memcpy(old_data, cur_data, buf_size);
                old_data += buf_size;
                ++i;
            }
        }
    );

    if(opt.shadow_mapping)
    {
        lights_outdated |= update_shadow_map_params();

        shadow_map_range = sizeof(shadow_map_entry) * total_shadow_map_count;

        shadow_map_cascade_range =
            sizeof(shadow_map_cascade_entry) * total_cascade_count;

        size_t shadow_map_data_size =
            shadow_map_range + shadow_map_cascade_range;
        descriptor_ranges_outdated |=
            shadow_map_data.get_size() != shadow_map_data_size;
        descriptor_ranges_outdated |=
            shadow_map_data.resize(shadow_map_data_size);
        shadow_map_data.map<uint8_t>(
            frame_index, [&](uint8_t* sm_data){
            shadow_map_entry* shadow_map_data =
                reinterpret_cast<shadow_map_entry*>(sm_data);
            shadow_map_cascade_entry* shadow_map_cascade_data =
                reinterpret_cast<shadow_map_cascade_entry*>(
                    sm_data + shadow_map_range
                );

            int cascade_index = 0;
            for(const auto& sm: shadow_maps)
            {
                shadow_map_entry& map = shadow_map_data[sm.map_index];
                const auto& first_cam = sm.faces[0];

                map.projection_info = first_cam.cam.get_projection_info();
                map.range_radius = vec4(
                    first_cam.cam.get_near(),
                    first_cam.cam.get_far(),
                    sm.radius
                );

                // Determine shadow map type from projection
                switch(first_cam.cam.get_projection_type())
                {
                case camera::PERSPECTIVE:
                    { // Cubemap / perspective shadow map
                        if(sm.faces.size() == 6)
                        {
                            map.type = 1;
                            map.world_to_shadow = glm::inverse(
                                sm.faces[5].transform);
                        }
                        else
                        {
                            map.type = 0;
                            map.world_to_shadow = glm::inverse(
                                first_cam.transform);
                        }
                    }
                    break;
                case camera::ORTHOGRAPHIC:
                    { // Directional
                        map.type = sm.cascades.size();
                        map.cascade_index = cascade_index;
                        map.world_to_shadow = first_cam.cam.get_view_projection(first_cam.transform);
                    }
                    break;
                default:
                    throw std::runtime_error(
                        "Only perspective & ortho projections are supported in "
                        "shadow maps!"
                    );
                }

                map.min_bias = sm.min_bias;
                map.max_bias = sm.max_bias;
                map.rect = vec4(
                    ivec2(shadow_atlas->get_rect_px(sm.atlas_index)),
                    sm.face_size
                )/vec4(
                    shadow_atlas->get_size(),
                    shadow_atlas->get_size()
                );

                for(auto& c: sm.cascades)
                {
                    shadow_map_cascade_entry& cascade =
                        shadow_map_cascade_data[cascade_index];
                    cascade.offset_scale = vec4(
                        c.offset,
                        1.0f/c.scale,
                        c.bias_scale
                    );
                    cascade.rect = vec4(
                        ivec2(shadow_atlas->get_rect_px(c.atlas_index)),
                        sm.face_size
                    )/vec4(
                        shadow_atlas->get_size(),
                        shadow_atlas->get_size()
                    );

                    cascade_index++;
                }
            }
        });
    }

    prev_point_light_count = backward_point_light_ids.size();
    backward_point_light_ids.clear();

    size_t point_light_count = cur_scene->count<point_light>() + cur_scene->count<spotlight>();
    std::vector<uint8_t> new_light_snapshot;
    append_snapshot_value(new_light_snapshot, ambient);
    append_snapshot_value(new_light_snapshot, point_light_count);
    bool point_light_topology_outdated =
        point_light_count != prev_point_light_count;
    if(point_light_count > opt.max_lights)
    {
        throw std::runtime_error(
            "The scene has more point/spot lights than max_lights allows!"
        );
    }
    size_t point_light_data_size =
        sizeof(point_light_entry) * point_light_count;
    if(point_light_data.get_size() != point_light_data_size)
        lights_outdated = true;
    descriptor_ranges_outdated |=
        point_light_data.get_size() != point_light_data_size;
    lights_outdated |= point_light_data.resize(point_light_data_size);

    size_t prev_point_light_data_size =
        sizeof(point_light_entry) * prev_point_light_count;
    descriptor_ranges_outdated |=
        prev_point_light_data.get_size() != prev_point_light_data_size;
    descriptor_ranges_outdated |=
        prev_point_light_data.resize(prev_point_light_data_size);

    std::vector<uint8_t>& current_point_light_entries =
        next_point_light_entries;
    current_point_light_entries.resize(point_light_data_size);
    point_light_data.map<uint8_t>(frame_index, [&](uint8_t* light_data){
        point_light_entry* point_light_data =
            reinterpret_cast<point_light_entry*>(light_data);

        uint32_t i = 0;
        cur_scene->foreach([&](entity id, transformable& t, point_light& pl, temporal_light_data* td) {
            if(td)
            {
                backward_point_light_ids.push_back(td->prev_index);
                td->prev_index = i;
            }
            else
            {
                backward_point_light_ids.push_back(0xFFFFFFFFu);
                cur_scene->attach(id, temporal_light_data{i});
            }
            point_light_entry pe = point_light_entry(t, pl, get_shadow_map_index(&pl));
            point_light_data[i] = pe;
            append_point_light_snapshot(new_light_snapshot, pe);
            ++i;
        });
        cur_scene->foreach([&](entity id, transformable& t, spotlight& sl, temporal_light_data* td) {
            if(td)
            {
                backward_point_light_ids.push_back(td->prev_index);
                td->prev_index = i;
            }
            else
            {
                backward_point_light_ids.push_back(0xFFFFFFFFu);
                cur_scene->attach(id, temporal_light_data{i});
            }
            point_light_entry pe = point_light_entry(t, sl, get_shadow_map_index(&sl));
            point_light_data[i] = pe;
            append_point_light_snapshot(new_light_snapshot, pe);
            ++i;
        });
        memcpy(
            current_point_light_entries.data(), light_data,
            point_light_data_size
        );
    });
    bool point_lights_changed =
        current_point_light_entries != previous_point_light_entries;
    if(point_lights_changed)
    {
        accumulation_outdated = true;
        previous_point_light_entries.swap(current_point_light_entries);
    }

    size_t directional_light_count = cur_scene->count<directional_light>();
    append_snapshot_value(new_light_snapshot, directional_light_count);
    lights_outdated |= directional_light_data.resize(sizeof(directional_light_entry) * directional_light_count);
    size_t directional_light_data_size =
        sizeof(directional_light_entry) * directional_light_count;
    if(directional_light_data.get_size() != directional_light_data_size)
        lights_outdated = true;
    descriptor_ranges_outdated |=
        directional_light_data.get_size() != directional_light_data_size;
    lights_outdated |=
        directional_light_data.resize(directional_light_data_size);
    directional_light_data.map<uint8_t>(frame_index, [&](uint8_t* light_data){
        directional_light_entry* directional_light_data =
            reinterpret_cast<directional_light_entry*>(light_data);

        // Punctual directional lights
        size_t i = 0;
        cur_scene->foreach([&](transformable& t, directional_light& dl) {
            directional_light_entry entry(
                t, dl, get_shadow_map_index(&dl)
            );
            directional_light_data[i] = entry;
            append_directional_light_snapshot(
                new_light_snapshot, entry
            );
            ++i;
        });
    });
    const bool light_content_changed =
        new_light_snapshot != light_content_snapshot;
    if(light_content_changed)
        light_content_snapshot = std::move(new_light_snapshot);

    if(opt.gather_emissive_triangles)
    {
        size_t tri_light_data_size =
            tri_light_count * sizeof(tri_light_entry);
        if(tri_light_data.get_size() != tri_light_data_size)
            lights_outdated = true;
        descriptor_ranges_outdated |=
            tri_light_data.get_size() != tri_light_data_size;
        lights_outdated |= tri_light_data.resize(tri_light_data_size);
    }
    else
    {
        descriptor_ranges_outdated |= tri_light_data.get_size() != 0;
        tri_light_data.resize(0);
    }

    scene_metadata.map<scene_metadata_buffer>(
        frame_index, [&](scene_metadata_buffer* data){
            data->instance_count = instances.size();
            data->point_light_count = point_light_count;
            data->directional_light_count = directional_light_count;
            data->tri_light_count = tri_light_count;
            if(envmap)
            {
                data->environment_factor = vec4(envmap->get_factor(), 1);
                data->environment_proj = (int)envmap->get_projection();
                data->environment_to_world = envmap->get_global_transform();
                data->world_to_environment = inverse(envmap->get_global_transform());
            }
            else
            {
                data->environment_factor = vec4(0);
                data->environment_proj = -1;
                data->environment_to_world = pmat4(1);
                data->world_to_environment = pmat4(1);
            }
        }
    );

    size_t light_aabb_count = 0;
    if(get_context()->is_ray_tracing_supported())
    {
        light_aabb_buffer.map<vk::AabbPositionsKHR>(
            frame_index,
            [&](vk::AabbPositionsKHR* aabb){
                size_t i = 0;

                cur_scene->foreach([&](transformable& t, point_light& pl){
                    if(i >= opt.max_lights) return;

                    float radius = pl.get_radius();
                    vec3 pos = radius == 0.0f ? vec3(0) : t.get_global_position();
                    vec3 min = pos - vec3(radius);
                    vec3 max = pos + vec3(radius);
                    aabb[i] = vk::AabbPositionsKHR(
                        min.x, min.y, min.z, max.x, max.y, max.z);
                    i++;
                });
                cur_scene->foreach([&](transformable& t, spotlight& sl){
                    if(i >= opt.max_lights) return;
                    float radius = sl.get_radius();
                    vec3 pos = radius == 0.0f ? vec3(0) : t.get_global_position();
                    vec3 min = pos - vec3(radius);
                    vec3 max = pos + vec3(radius);
                    aabb[i] = vk::AabbPositionsKHR(
                        min.x, min.y, min.z, max.x, max.y, max.z);
                    i++;
                });
                light_aabb_count = i;
            }
        );

        for(device& dev: get_device_mask())
        {
            if(geometry_outdated)
                ensure_blas();

            // Run BLAS matrix updates. Only necessary when merged BLASes have dynamic
            // transformables.
            if(group_strategy == blas_strategy::ALL_MERGED_STATIC)
            {
                size_t offset = 0;
                std::vector<bottom_level_acceleration_structure::entry> entries;
                for(const instance_group& group: group_cache)
                {
                    entries.clear();
                    for(size_t i = 0; i < group.size; ++i, ++offset)
                    {
                        const instance& inst = instances[offset];
                        entries.push_back({
                            inst.m,
                            0, nullptr,
                            group.static_transformable ? inst.transform : mat4(1),
                            !inst.mat->potentially_transparent()
                        });
                    }
                    // Since all BLASes are static in this strategy, only
                    // blas[0] is ever allocated.
                    blas_cache.at(group.id).blas[0]->update_transforms(frame_index, entries);
                }
            }

            auto& instance_buffer = tlas->get_instances_buffer();

            as_instance_count = 0;
            uint32_t total_max_capacity = opt.max_instances + opt.max_lights;
            instance_buffer.map_one<vk::AccelerationStructureInstanceKHR>(
                dev.id,
                frame_index,
                [&](vk::AccelerationStructureInstanceKHR* as_instances){
                    // Update instance staging buffer
                    size_t offset = 0;
                    for(size_t j = 0; j < group_cache.size() && as_instance_count < total_max_capacity; ++j)
                    {
                        const instance_group& group = group_cache[j];
                        const blas_info& bi = blas_cache.at(group.id);

                        bool dynamic = group_strategy == blas_strategy::ALL_MERGED_STATIC ? false : !group.static_mesh;
                        int blas_index = dynamic && opt.track_prev_tlas ? (frame_index&1) : 0;

                        const bottom_level_acceleration_structure& blas = *bi.blas[blas_index];
                        vk::AccelerationStructureInstanceKHR inst = vk::AccelerationStructureInstanceKHR(
                            {}, offset, 1<<0, 0, // Hit group 0 for triangle meshes.
                            {}, blas.get_blas_address(dev.id)
                        );
                        if(!blas.is_backface_culled())
                            inst.setFlags(vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable);

                        mat4 global_transform = group.static_transformable ?
                            mat4(1) : transpose(instances[offset].transform);
                        memcpy(
                            (void*)&inst.transform,
                            (void*)&global_transform,
                            sizeof(inst.transform)
                        );
                        as_instances[as_instance_count++] = inst;
                        offset += group.size;
                    }

                    const size_t light_blas_index =
                        opt.track_prev_tlas ? (frame_index & 1u) : 0u;
                    if(light_aabb_count != 0 &&
                       as_instance_count < total_max_capacity &&
                       light_blas[light_blas_index].has_value())
                    {
                        vk::AccelerationStructureInstanceKHR& inst = as_instances[as_instance_count++];
                        inst = vk::AccelerationStructureInstanceKHR(
                            {}, as_instance_count, 1<<1, 2,
                            vk::GeometryInstanceFlagBitsKHR::eTriangleCullDisable,
                            light_blas[light_blas_index]->get_blas_address(
                                dev.id
                            )
                        );
                        mat4 id_mat = mat4(1.0f);
                        memcpy((void*)&inst.transform, (void*)&id_mat, sizeof(inst.transform));
                    }
                }
            );
        }

        if(opt.pre_transform_vertices)
            descriptor_ranges_outdated |=
                reserve_pre_transformed_vertices(vertex_count);
        else
            clear_pre_transformed_vertices();
    }

    descriptor_ranges_outdated |= update_temporal_tables(frame_index);
    std::array<size_t, 5> temporal_sizes = {
        backward_instance_ids.size(),
        forward_instance_ids.size(),
        backward_point_light_ids.size(),
        forward_point_light_ids.size(),
        prev_point_light_data.get_size()
    };
    descriptor_ranges_outdated |=
        temporal_sizes != temporal_descriptor_sizes;
    temporal_descriptor_sizes = temporal_sizes;
    if(accumulation_outdated)
        accumulation_revision++;
    if(light_content_changed || lights_outdated)
        light_change_counter++;
    if(geometry_content_changed || geometry_outdated ||
       geometry_semantic_outdated)
        geometry_change_counter++;
    geometry_semantic_outdated = false;
    if(lights_outdated || geometry_outdated || envmap_resource_changed ||
       descriptor_ranges_outdated)
        update_descriptor_set();

    if(lights_outdated || geometry_outdated)
    {
        bool rebuild_as = geometry_outdated || point_light_topology_outdated;
        record_command_buffers(light_aabb_count, rebuild_as);
        prev_was_rebuild = rebuild_as;
        lights_outdated = false;
        geometry_outdated = false;
    }
    else if(prev_was_rebuild || descriptor_ranges_outdated)
    {
        record_command_buffers(light_aabb_count, false);
        prev_was_rebuild = false;
    }
}

void scene_stage::record_command_buffers(size_t light_aabb_count, bool rebuild_as)
{
    clear_commands();

    for(device& dev: get_device_mask())
    {
        for(size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        {
            vk::CommandBuffer cb = begin_graphics(dev.id);
            stage_timer.begin(cb, dev.id, i);

            // Both light buffers are preallocated to max_lights, so logical
            // count changes never replace their allocations. Preserve exactly
            // the preceding frame's variable-length payload with a device-local
            // copy before uploading the current staging data.
            if(prev_point_light_count != 0)
            {
                size_t copy_size =
                    prev_point_light_count * sizeof(point_light_entry);
                cb.copyBuffer(
                    point_light_data[dev.id],
                    prev_point_light_data[dev.id],
                    vk::BufferCopy{0, 0, copy_size}
                );
                // The current-light buffer is the copy source and immediately
                // becomes the upload destination below.
                vk::BufferMemoryBarrier copy_before_upload{
                    vk::AccessFlagBits::eTransferRead,
                    vk::AccessFlagBits::eTransferWrite,
                    VK_QUEUE_FAMILY_IGNORED,
                    VK_QUEUE_FAMILY_IGNORED,
                    point_light_data[dev.id],
                    0,
                    copy_size
                };
                cb.pipelineBarrier(
                    vk::PipelineStageFlagBits::eTransfer,
                    vk::PipelineStageFlagBits::eTransfer,
                    {}, {}, copy_before_upload, {}
                );
            }

            instance_data.upload(dev.id, i, cb);
            directional_light_data.upload(dev.id, i, cb);
            point_light_data.upload(dev.id, i, cb);
            sh_grid_data.upload(dev.id, i, cb);
            shadow_map_data.upload(dev.id, i, cb);
            camera_data.upload(dev.id, i, cb);
            scene_metadata.upload(dev.id, i, cb);
            light_aabb_buffer.upload(dev.id, i, cb);
            temporal_tables.upload(dev.id, i, cb);

            // Most uploaded scene buffers feed compute shaders, while the
            // light AABB buffer is consumed directly by a BLAS build. Make
            // transfer writes visible to both kinds of readers.
            bulk_upload_barrier(
                cb,
                vk::PipelineStageFlagBits::eComputeShader |
                vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR
            );

            record_skinning(dev.id, i, cb);
            if(dev.ctx->is_ray_tracing_supported())
            {
                record_as_build(dev.id, i, cb, light_aabb_count, rebuild_as);
                if(opt.pre_transform_vertices)
                    record_pre_transform(dev.id, cb);
                if(tri_light_data.get_size() != 0)
                    record_tri_light_extraction(dev.id, cb);
            }

            stage_timer.end(cb, dev.id, i);
            end_graphics(cb, dev.id, i);
        }
    }
}

void scene_stage::record_skinning(device_id id, uint32_t frame_index, vk::CommandBuffer cb)
{
    skinning[id].bind(cb);

    // Joint matrices are copied from per-frame staging buffers. Upload every
    // animated model first, then make those transfer writes visible before
    // any skinning dispatch reads them.
    bool has_animated_models = false;
    cur_scene->foreach([&](model& mod){
        if(!mod.has_joints_buffer()) return;
        has_animated_models = true;
        mod.upload_joints(cb, id, frame_index);
    });
    if(has_animated_models)
        bulk_upload_barrier(cb, vk::PipelineStageFlagBits::eComputeShader);

    // Update vertex buffers
    cur_scene->foreach([&](model& mod){
        if(!mod.has_joints_buffer()) return;

        for(auto& vg: mod)
        {
            mesh* dst = vg.m;
            mesh* src = dst->get_animation_source();
            uint32_t vertex_count = vg.m->get_vertices().size();

            skinning[id].push_constants(cb, skinning_push_constants{vertex_count});
            skinning_desc.set_buffer(id, "source_data", {{src->get_vertex_buffer(id), 0, VK_WHOLE_SIZE}});
            skinning_desc.set_buffer(id, "destination_data", {{dst->get_vertex_buffer(id), 0, VK_WHOLE_SIZE}});
            skinning_desc.set_buffer(id, "skin_data", {{src->get_skin_buffer(id), 0, VK_WHOLE_SIZE}});
            skinning_desc.set_buffer(id, "joint_data", {{mod.get_joint_buffer()[id], 0, VK_WHOLE_SIZE}});
            skinning_desc.set_buffer(id, "prev_pos_data", {{dst->get_prev_pos_buffer(id), 0, VK_WHOLE_SIZE}});
            skinning[id].push_descriptors(cb, skinning_desc, 0);
            cb.dispatch((vertex_count+31u)/32u, 1, 1);
        }
    });

    // Update acceleration structures
    if(get_context()->is_ray_tracing_supported())
    {
        // Skinned vertices are read by BLAS builds and, depending on the
        // selected pipeline, by pre-transform / emissive-triangle compute
        // passes later in this same command buffer.
        vk::MemoryBarrier barrier(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eAccelerationStructureReadKHR |
            vk::AccessFlagBits::eShaderRead
        );

        cb.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR |
            vk::PipelineStageFlagBits::eComputeShader,
            {}, barrier, {}, {}
        );

        // Run BLAS updates
        size_t offset = 0;
        std::vector<bottom_level_acceleration_structure::entry> entries;
        for(const instance_group& group: group_cache)
        {
            if(group.static_mesh)
            {
                offset += group.size;
                continue;
            }

            entries.clear();
            for(size_t i = 0; i < group.size; ++i, ++offset)
            {
                const instance& inst = instances[offset];
                entries.push_back({
                    inst.m,
                    0, nullptr,
                    group.static_transformable ? inst.transform : mat4(1),
                    !inst.mat->potentially_transparent()
                });
            }
            bool dynamic = group_strategy == blas_strategy::ALL_MERGED_STATIC ? false : !group.static_mesh;
            int prev_blas_index = dynamic && opt.track_prev_tlas ? ((frame_index+1)&1) : 0;
            int cur_blas_index = dynamic && opt.track_prev_tlas ? (frame_index&1) : 0;

            blas_info& bi = blas_cache.at(group.id);
            bi.blas[cur_blas_index]->rebuild_from(
                id, *bi.blas[prev_blas_index], frame_index, cb, entries,
                group_strategy == blas_strategy::ALL_MERGED_STATIC ? false : true
            );
        }
    }
}

void scene_stage::record_as_build(
    device_id id,
    uint32_t frame_index,
    vk::CommandBuffer cb,
    size_t light_aabb_count,
    bool rebuild
){
    auto& instance_buffer = tlas->get_instances_buffer();
    bool as_update = !rebuild;

    if(opt.track_prev_tlas)
        prev_tlas->copy(id, *tlas, cb);

    const size_t light_blas_index =
        opt.track_prev_tlas ? (frame_index & 1u) : 0u;
    if(light_blas[light_blas_index].has_value())
    {
        light_blas[light_blas_index]->rebuild(
            id,
            frame_index,
            cb,
            {bottom_level_acceleration_structure::entry{nullptr, light_aabb_count, &light_aabb_buffer, mat4(1.0f), true}},
            as_update
        );
    }

    if(as_instance_count > 0)
    {
        instance_buffer.upload(id, frame_index, cb);

        vk::MemoryBarrier barrier(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eAccelerationStructureReadKHR
        );

        cb.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
            {},
            barrier, {}, {}
        );
    }

    tlas->rebuild(id, cb, as_instance_count, as_update);
}

void scene_stage::record_tri_light_extraction(
    device_id id,
    vk::CommandBuffer cb
){
    extract_tri_lights[id].bind(cb);
    extract_tri_lights[id].set_descriptors(cb, scene_desc, 0, 0);
    for(size_t i = 0; i < instances.size(); ++i)
    {
        const instance& inst = instances[i];
        if(!potentially_emissive(*inst.mat))
            continue;

        extract_tri_light_push_constants pc;
        pc.triangle_count = inst.m->get_indices().size() / 3;
        pc.instance_id = i;

        extract_tri_lights[id].push_constants(cb, pc);
        cb.dispatch((pc.triangle_count+255u)/256u, 1, 1);
    }
}

void scene_stage::record_pre_transform(
    device_id id,
    vk::CommandBuffer cb
){
    vk::Buffer ptv_buf = this->pre_transformed_vertices[id].buf;
    pre_transform[id].bind(cb);
    pre_transform[id].set_descriptors(cb, scene_desc, 0, 1);

    size_t offset = 0;
    for(size_t i = 0; i < instances.size(); ++i)
    {
        const instance& inst = instances[i];

        pre_tranform_push_constants pc;
        pc.vertex_count = inst.m->get_vertices().size();
        pc.instance_id = i;

        size_t bytes = pc.vertex_count * sizeof(mesh::vertex);

        pre_transform_desc.set_buffer(id, "input_verts", {{inst.m->get_vertex_buffer(id), 0, bytes}});
        pre_transform_desc.set_buffer(id, "output_verts", {{ptv_buf, offset, bytes}});
        pre_transform[id].push_descriptors(cb, pre_transform_desc, 0);
        pre_transform[id].push_constants(cb, pc);
        cb.dispatch((pc.vertex_count+255u)/256u, 1, 1);

        offset += bytes;
    }
    cb.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        {}, {}, {
            {
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead,
                {}, {}, ptv_buf, 0, VK_WHOLE_SIZE
            },
        }, {}
    );
}

void scene_stage::init_descriptor_set_layout()
{
    scene_desc.add("instances", {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("directional_lights", {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("point_lights", {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("tri_lights", {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("vertices", {4, vk::DescriptorType::eStorageBuffer, opt.max_instances, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_desc.add("indices", {5, vk::DescriptorType::eStorageBuffer, opt.max_instances, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_desc.add("textures", {6, vk::DescriptorType::eCombinedImageSampler, opt.max_samplers, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_desc.add("environment_map_tex", {7, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_desc.add("environment_map_alias_table", {8, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_desc.add("scene_metadata", {9, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("camera", {10, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);

    device_mask dev = get_device_mask();
    if(dev.get_context()->is_ray_tracing_supported())
        scene_desc.add("tlas", {11, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_desc.add("previous_vertex_positions", {12, vk::DescriptorType::eStorageBuffer, opt.max_instances, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);

    scene_raster_desc.add("sh_grid_data", {0, vk::DescriptorType::eCombinedImageSampler, opt.max_3d_samplers, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("sh_grids", {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("shadow_maps", {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("shadow_map_cascades", {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("shadow_map_atlas", {4, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("shadow_map_atlas_test", {5, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    scene_raster_desc.add("pcf_noise_vector_2d", {6, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_raster_desc.add("pcf_noise_vector_3d", {7, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr});
    scene_raster_desc.add("brdf_integration", {8, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eAll, nullptr});

    temporal_tables_desc.add("instance_forward_map", {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    temporal_tables_desc.add("instance_backward_map", {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    temporal_tables_desc.add("point_light_forward_map", {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    temporal_tables_desc.add("point_light_backward_map", {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    temporal_tables_desc.add("prev_point_lights", {4, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eAll, nullptr}, vk::DescriptorBindingFlagBits::ePartiallyBound);
    if(dev.get_context()->is_ray_tracing_supported())
        temporal_tables_desc.add("prev_tlas", {5, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eAll, nullptr});
}

void scene_stage::update_descriptor_set()
{
    // A scene descriptor is shared by pre-recorded command buffers for every
    // frame slot. Waiting for only the current slot is therefore insufficient
    // before replacing it: another slot may still be executing a command that
    // references the old set (and any resized resources behind it).
    //
    // Scene descriptor changes are infrequent lifecycle events. Synchronize
    // only on replacement; the initial allocation has no prior users.
    if(descriptor_sets_initialized)
        get_context()->sync();
    descriptor_sets_initialized = true;
    descriptor_change_counter++;

    scene_desc.reset(scene_desc.get_mask(), 1);
    scene_desc.set_buffer(0, "instances", instance_data);
    scene_desc.set_buffer(0, "directional_lights", directional_light_data);
    scene_desc.set_buffer(0, "point_lights", point_light_data);
    scene_desc.set_buffer(0, "tri_lights", tri_light_data);
    scene_desc.set_buffer(0, "scene_metadata", scene_metadata);
    scene_desc.set_buffer(0, "camera", camera_data);

    if(envmap)
        scene_desc.set_texture(0, "environment_map_tex", *envmap, envmap_sampler);

    for(device& dev: scene_desc.get_mask())
    {
        device_id id = dev.id;
        std::vector<vk::DescriptorBufferInfo> dbi_vertex;
        std::vector<vk::DescriptorBufferInfo> dbi_index;
        std::vector<vk::DescriptorBufferInfo> dbi_prev_position;
        bool got_pre_transformed_vertices = false;
        if(get_context()->is_ray_tracing_supported())
        {
            auto& ptv = pre_transformed_vertices[id];
            if(ptv.count != 0)
            {
                size_t offset = 0;
                for(size_t i = 0; i < instances.size(); ++i)
                {
                    const mesh* m = instances[i].m;
                    size_t bytes = m->get_vertices().size() * sizeof(mesh::vertex);
                    dbi_vertex.push_back({ptv.buf, offset, bytes});
                    offset += bytes;
                }
                got_pre_transformed_vertices = true;
            }
        }
        for(size_t i = 0; i < instances.size(); ++i)
        {
            const mesh* m = instances[i].m;
            if(!got_pre_transformed_vertices)
            {
                vk::Buffer vertex_buffer = m->get_vertex_buffer(id);
                dbi_vertex.push_back({vertex_buffer, 0, VK_WHOLE_SIZE});
            }
            vk::Buffer index_buffer = m->get_index_buffer(id);
            dbi_index.push_back({index_buffer, 0, VK_WHOLE_SIZE});
            dbi_prev_position.push_back({
                m->get_prev_pos_buffer(id), 0, VK_WHOLE_SIZE
            });
        }

        scene_desc.set_buffer(id, 0, "vertices", std::move(dbi_vertex));
        scene_desc.set_buffer(id, 0, "indices", std::move(dbi_index));
        scene_desc.set_buffer(
            id, 0, "previous_vertex_positions",
            std::move(dbi_prev_position)
        );

        std::vector<vk::DescriptorImageInfo> dii = s_table.get_image_infos(id);
        scene_desc.set_image(id, 0, "textures", std::move(dii));

        if(envmap)
        {
            scene_desc.set_buffer(id, 0, "environment_map_alias_table", {{
                envmap ? envmap->get_alias_table(id) : vk::Buffer{}, 0, VK_WHOLE_SIZE
            }});
        }

        if(dev.ctx->is_ray_tracing_supported())
        {
            scene_desc.set_acceleration_structure(id, 0, "tlas", *this->tlas->get_tlas_handle(id));
        }
    }

    placeholders& pl = get_device_mask().get_context()->get_placeholders();

    scene_raster_desc.reset(scene_raster_desc.get_mask(), 1);
    scene_raster_desc.set_buffer(0, "sh_grids", sh_grid_data);

    if(opt.shadow_mapping)
    {
        scene_raster_desc.set_buffer(0, "shadow_maps", shadow_map_data);
        scene_raster_desc.set_buffer(0, "shadow_map_cascades", shadow_map_data, shadow_map_range);
        scene_raster_desc.set_texture(0, "shadow_map_atlas", *shadow_atlas, pl.default_sampler);
        scene_raster_desc.set_texture(0, "shadow_map_atlas_test", *shadow_atlas, shadow_sampler);
    }

    scene_raster_desc.set_texture(0, "pcf_noise_vector_2d", noise_vector_2d, pl.default_sampler);
    scene_raster_desc.set_texture(0, "pcf_noise_vector_3d", noise_vector_3d, pl.default_sampler);
    scene_raster_desc.set_texture(0, "brdf_integration", brdf_integration, brdf_integration_sampler);

    for(device& dev: scene_desc.get_mask())
    {
        device_id id = dev.id;

        std::vector<vk::DescriptorImageInfo> dii_3d;
        if(opt.alloc_sh_grids)
        {
            cur_scene->foreach([&](sh_grid& sg){
                const texture& tex = sh_grid_textures.at(&sg);
                dii_3d.push_back({
                    sh_grid_sampler.get_sampler(id),
                    tex.get_image_view(id),
                    vk::ImageLayout::eShaderReadOnlyOptimal
                });
            });
        }
        scene_raster_desc.set_image(id, 0, "sh_grid_data", std::move(dii_3d));
    }

    temporal_tables_desc.reset(temporal_tables_desc.get_mask(), 1);
    size_t alignment = get_device_mask().get_min_storage_buffer_alignment();
    size_t instance_backward_map_offset =  0;
    size_t instance_forward_map_offset = align_up_to(
        instance_backward_map_offset + std::max((size_t)1, backward_instance_ids.size()) * sizeof(uint32_t),
        alignment
    );
    size_t point_light_backward_map_offset = align_up_to(
        instance_forward_map_offset + std::max((size_t)1, forward_instance_ids.size()) * sizeof(uint32_t),
        alignment
    );
    size_t point_light_forward_map_offset = align_up_to(
        point_light_backward_map_offset + std::max((size_t)1, backward_point_light_ids.size()) * sizeof(uint32_t),
        alignment
    );
    for(device& dev: scene_desc.get_mask())
    {
        auto table_range = [](size_t entry_count)
        {
            return std::max(entry_count * sizeof(uint32_t), sizeof(uint32_t));
        };
        temporal_tables_desc.set_buffer(
            dev.id, 0, "instance_forward_map", {{
                temporal_tables[dev.id], instance_forward_map_offset,
                table_range(forward_instance_ids.size())
            }}
        );
        temporal_tables_desc.set_buffer(
            dev.id, 0, "instance_backward_map", {{
                temporal_tables[dev.id], instance_backward_map_offset,
                table_range(backward_instance_ids.size())
            }}
        );
        temporal_tables_desc.set_buffer(
            dev.id, 0, "point_light_forward_map", {{
                temporal_tables[dev.id], point_light_forward_map_offset,
                table_range(forward_point_light_ids.size())
            }}
        );
        temporal_tables_desc.set_buffer(
            dev.id, 0, "point_light_backward_map", {{
                temporal_tables[dev.id], point_light_backward_map_offset,
                table_range(backward_point_light_ids.size())
            }}
        );
        temporal_tables_desc.set_buffer(
            dev.id, 0, "prev_point_lights", {{
                prev_point_light_data[dev.id], 0,
                std::max(prev_point_light_data.get_size(), sizeof(uint32_t))
            }}
        );
        if(dev.ctx->is_ray_tracing_supported())
        {
            if(opt.track_prev_tlas)
                temporal_tables_desc.set_acceleration_structure(dev.id, 0, "prev_tlas", *this->prev_tlas->get_tlas_handle(dev.id));
            else
                temporal_tables_desc.set_acceleration_structure(dev.id, 0, "prev_tlas", *this->tlas->get_tlas_handle(dev.id));
        }
    }
}

}
