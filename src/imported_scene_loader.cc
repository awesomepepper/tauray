#include "imported_scene_loader.hh"
#include "camera.hh"
#include "environment_map.hh"
#include "light.hh"
#include "log.hh"
#include "material.hh"
#include "mesh.hh"
#include "model.hh"
#include "sampler.hh"
#include "texture.hh"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace fs = std::filesystem;

namespace tr
{
namespace
{

vk::SamplerAddressMode sampler_address(imported_texture::wrap wrap)
{
    switch(wrap)
    {
    case imported_texture::wrap::REPEAT: return vk::SamplerAddressMode::eRepeat;
    case imported_texture::wrap::MIRROR: return vk::SamplerAddressMode::eMirroredRepeat;
    case imported_texture::wrap::CLAMP: return vk::SamplerAddressMode::eClampToEdge;
    case imported_texture::wrap::BLACK: return vk::SamplerAddressMode::eClampToBorder;
    }
    return vk::SamplerAddressMode::eRepeat;
}

material convert_material(
    const imported_material& source,
    const std::vector<texture*>& textures,
    const std::vector<sampler*>& samplers
){
    material result;
    result.name = source.name;
    result.albedo_factor = vec4(source.albedo, 1);
    result.metallic_factor = source.metallic;
    result.roughness_factor = source.roughness;
    result.ior = source.ior;
    result.transmittance = source.transmittance;
    result.double_sided = source.double_sided;
    if(source.albedo_texture != imported_material::no_texture)
        result.albedo_tex = {textures[source.albedo_texture], samplers[source.albedo_texture]};
    if(source.normal_texture != imported_material::no_texture)
        result.normal_tex = {textures[source.normal_texture], samplers[source.normal_texture]};
    return result;
}

std::unique_ptr<mesh> convert_mesh(device_mask dev, const imported_mesh& source)
{
    std::vector<mesh::vertex> vertices(source.vertices.size());
    mat3 normal_matrix = transpose(inverse(mat3(source.local_transform)));
    for(size_t i = 0; i < source.vertices.size(); ++i)
    {
        const imported_vertex& input = source.vertices[i];
        mesh::vertex& output = vertices[i];
        output.pos = pvec3(source.local_transform * vec4(input.position, 1));
        vec3 normal = normal_matrix * vec3(input.normal);
        output.normal = pvec3(length2(normal) > 0 ? normalize(normal) : vec3(0));
        output.uv = input.uv;
        vec3 tangent = mat3(source.local_transform) * vec3(input.tangent);
        output.tangent = pvec4(
            length2(tangent) > 0 ? normalize(tangent) : vec3(0),
            input.tangent.w
        );
    }

    std::vector<uint32_t> indices = source.indices;
    bool swaps_handedness = determinant(mat3(source.local_transform)) < 0;
    if(source.reverse_orientation != swaps_handedness)
    {
        for(size_t i = 0; i < indices.size(); i += 3)
            std::swap(indices[i + 1], indices[i + 2]);
        for(auto& vertex: vertices)
        {
            vertex.normal = -vertex.normal;
            vertex.tangent.w = -vertex.tangent.w;
        }
    }

    auto result = std::make_unique<mesh>(dev, std::move(vertices), std::move(indices));
    if(!source.has_normals) result->calculate_normals();
    if(!source.has_tangents) result->calculate_tangents();
    result->refresh_buffers();
    return result;
}

void add_model_entity(
    scene& destination,
    const std::string& name,
    model&& value,
    const mat4& transform = mat4(1)
){
    transformable node;
    node.set_transform(transform);
    node.set_static(true);
    destination.add(std::move(node), std::move(value), name_component{name});
}

void validate_environment_transform(const imported_environment& environment)
{
    if(length(vec3(environment.environment_to_world[3])) > 1e-5f)
        imported_scene_error(environment.source,
            "Environment transform must be a pure rotation without translation.");
    mat3 rotation(environment.environment_to_world);
    for(int i = 0; i < 3; ++i)
    {
        if(std::abs(length(rotation[i]) - 1.0f) > 1e-4f)
            imported_scene_error(environment.source,
                "Environment transform must be a rigid orthogonal rotation.");
        for(int j = i + 1; j < 3; ++j)
            if(std::abs(dot(rotation[i], rotation[j])) > 1e-4f)
                imported_scene_error(environment.source,
                    "Environment transform must be a rigid orthogonal rotation.");
    }
    if(std::abs(std::abs(determinant(rotation)) - 1.0f) > 1e-4f)
        imported_scene_error(environment.source,
            "Environment transform may not contain scale or shear.");
}

float vertical_fov(const imported_camera& camera, float aspect)
{
    float radians = glm::radians(camera.fov_degrees);
    switch(camera.axis)
    {
    case imported_camera::fov_axis::VERTICAL:
        return camera.fov_degrees;
    case imported_camera::fov_axis::HORIZONTAL:
        return glm::degrees(2.0f * std::atan(std::tan(radians * 0.5f) / aspect));
    case imported_camera::fov_axis::DIAGONAL:
        return glm::degrees(2.0f * std::atan(
            std::tan(radians * 0.5f) / std::sqrt(1.0f + aspect * aspect)));
    case imported_camera::fov_axis::SMALLER:
        return aspect >= 1.0f ? camera.fov_degrees :
            glm::degrees(2.0f * std::atan(std::tan(radians * 0.5f) / aspect));
    case imported_camera::fov_axis::LARGER:
        return aspect >= 1.0f ?
            glm::degrees(2.0f * std::atan(std::tan(radians * 0.5f) / aspect)) :
            camera.fov_degrees;
    }
    return camera.fov_degrees;
}

} // namespace

[[noreturn]] void imported_scene_error(
    const imported_source_location& source,
    const std::string& message
){
    std::ostringstream out;
    out << source.file << ':' << source.line << ':' << source.column << ": " << message;
    if(!source.include_stack.empty())
    {
        out << "\n  included from";
        for(auto it = source.include_stack.rbegin(); it != source.include_stack.rend(); ++it)
            out << "\n    " << *it;
    }
    throw std::runtime_error(out.str());
}

scene_assets load_imported_scene(
    device_mask dev,
    scene& destination,
    const imported_scene& imported,
    const imported_scene_load_options& options
){
    scene_assets assets;
    std::vector<texture*> texture_ptrs(imported.textures.size(), nullptr);
    std::vector<sampler*> sampler_ptrs(imported.textures.size(), nullptr);
    for(size_t i = 0; i < imported.textures.size(); ++i)
    {
        const imported_texture& source = imported.textures[i];
        if(source.type != imported_texture::kind::IMAGEMAP) continue;
        if(!fs::exists(source.filename))
            imported_scene_error(source.source,
                "Texture file does not exist: '" + source.filename + "'.");
        auto tex = std::make_unique<texture>(dev, source.filename);
        texture_ptrs[i] = tex.get();
        assets.textures.push_back(std::move(tex));

        vk::Filter filter = source.filtering == imported_texture::filter::POINT ?
            vk::Filter::eNearest : vk::Filter::eLinear;
        bool mipmaps = source.filtering == imported_texture::filter::TRILINEAR;
        vk::SamplerMipmapMode mip = mipmaps ?
            vk::SamplerMipmapMode::eLinear : vk::SamplerMipmapMode::eNearest;
        vk::SamplerAddressMode address = sampler_address(source.wrapping);
        auto sample = std::make_unique<sampler>(
            dev, filter, filter, address, address, mip, 1, true, mipmaps
        );
        sampler_ptrs[i] = sample.get();
        assets.samplers.push_back(std::move(sample));
    }

    std::vector<material> materials;
    materials.reserve(imported.materials.size());
    for(const imported_material& source: imported.materials)
        materials.push_back(convert_material(source, texture_ptrs, sampler_ptrs));

    std::vector<mesh*> mesh_ptrs(imported.meshes.size(), nullptr);
    size_t skipped_empty_mesh_count = 0;
    for(size_t i = 0; i < imported.meshes.size(); ++i)
    {
        const imported_mesh& source = imported.meshes[i];
        if(source.vertices.empty() || source.indices.size() < 3)
        {
            ++skipped_empty_mesh_count;
            continue;
        }
        auto value = convert_mesh(dev, source);
        mesh_ptrs[i] = value.get();
        assets.meshes.push_back(std::move(value));
    }
    if(skipped_empty_mesh_count != 0)
        TR_WARN("Skipped ", skipped_empty_mesh_count, " ", options.format_name,
            " mesh(es) with no triangles.");

    for(uint32_t mesh_index: imported.world_meshes)
    {
        if(mesh_ptrs.at(mesh_index) == nullptr) continue;
        const imported_mesh& source = imported.meshes.at(mesh_index);
        material mat = materials.at(source.material);
        if(source.emissive) mat.emission_factor = source.emission;
        add_model_entity(destination, source.name, model(mat, mesh_ptrs[mesh_index]));
    }

    for(const imported_instance& instance: imported.instances)
    {
        model value;
        for(uint32_t mesh_index: imported.objects.at(instance.object).meshes)
        {
            if(mesh_ptrs.at(mesh_index) == nullptr) continue;
            const imported_mesh& source = imported.meshes.at(mesh_index);
            material mat = materials.at(source.material);
            if(source.emissive) mat.emission_factor = source.emission;
            value.add_vertex_group(mat, mesh_ptrs[mesh_index]);
        }
        if(value.group_count() != 0)
            add_model_entity(destination, instance.name, std::move(value), instance.transform);
    }

    for(size_t i = 0; i < imported.point_lights.size(); ++i)
    {
        const imported_point_light& source = imported.point_lights[i];
        transformable transform;
        transform.set_position(source.from);
        std::string name = source.name.empty() ?
            options.entity_prefix + " point light " + std::to_string(i) : source.name;
        if(source.type == imported_point_light::kind::POINT)
            destination.add(std::move(transform),
                point_light(source.intensity, source.radius), name_component{name});
        else
        {
            if(length2(source.to - source.from) < 1e-12f)
                imported_scene_error(source.source,
                    "Spot light from/to points are degenerate.");
            transform.set_direction(normalize(source.to - source.from));
            spotlight light(source.intensity,
                source.cone_angle + source.cone_delta, 1, source.radius);
            light.set_inner_angle(source.cone_angle);
            destination.add(std::move(transform), std::move(light), name_component{name});
        }
    }
    for(size_t i = 0; i < imported.directional_lights.size(); ++i)
    {
        const imported_directional_light& source = imported.directional_lights[i];
        transformable transform;
        transform.set_direction(source.direction);
        destination.add(std::move(transform), directional_light(source.radiance, 0),
            name_component{options.entity_prefix + " distant light " + std::to_string(i)});
    }

    if(imported.environment.present)
    {
        validate_environment_transform(imported.environment);
        entity id = destination.add(name_component{options.entity_prefix + " infinite light"});
        environment_map::projection projection =
            imported.environment.mapping == imported_environment::projection::EQUAL_AREA ?
            environment_map::EQUAL_AREA : environment_map::LAT_LONG;
        if(imported.environment.filename.empty())
            destination.emplace<environment_map>(
                id, dev, imported.environment.radiance, projection);
        else
        {
            if(!fs::exists(imported.environment.filename))
                imported_scene_error(imported.environment.source,
                    "Environment map does not exist: '" + imported.environment.filename + "'.");
            destination.emplace<environment_map>(id, dev,
                imported.environment.filename, projection, imported.environment.radiance);
        }
        environment_map* env = destination.get<environment_map>(id);
        if(imported.environment.require_square &&
            !imported.environment.filename.empty() &&
            env->texture::get_size().x != env->texture::get_size().y)
            imported_scene_error(imported.environment.source,
                "Equal-area environment map images must be square.");
        mat4 rotation = imported.environment.environment_to_world;
        rotation[3] = vec4(0, 0, 0, 1);
        env->set_transform(rotation);
    }

    if(imported.camera.present)
    {
        mat4 camera_to_world = inverse(imported.camera.camera_from_world);
        vec3 position = vec3(camera_to_world[3]);
        vec3 forward = normalize(vec3(camera_to_world[2]));
        vec3 up = normalize(vec3(camera_to_world[1]));
        transformable transform;
        transform.set_position(position);
        transform.lookat(position + forward, up);
        camera cam;
        cam.perspective(vertical_fov(imported.camera, options.output_aspect),
            options.output_aspect, imported.camera.near_clip, imported.camera.far_clip);
        destination.add(std::move(transform), std::move(cam),
            name_component{options.entity_prefix + " camera"});
    }

    std::unordered_map<std::string, size_t> warning_counts;
    for(const std::string& warning: imported.warnings) ++warning_counts[warning];
    for(const auto& [warning, count]: warning_counts)
        TR_WARN(warning, count > 1 ? " (" : "",
            count > 1 ? std::to_string(count) : "", count > 1 ? " occurrences)" : "");

    size_t triangle_count = 0;
    for(const imported_mesh& value: imported.meshes)
        triangle_count += value.indices.size() / 3;
    TR_LOG("Finished loading ", options.format_name, " scene: ",
        imported.meshes.size() - skipped_empty_mesh_count, " non-empty meshes, ",
        skipped_empty_mesh_count, " empty mesh(es) skipped, ",
        imported.objects.size(), " object prototype(s), ", imported.instances.size(),
        " instances, ", triangle_count, " unique triangles, ",
        imported.point_lights.size() + imported.directional_lights.size(),
        " finite lights, ", imported.textures.size(), " texture declaration(s), camera=",
        imported.camera.present ? "yes" : "no", ", environment=",
        imported.environment.present ? "yes" : "no", ".");
    return assets;
}

} // namespace tr
