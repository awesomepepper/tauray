#ifndef SCENE_GLSL
#define SCENE_GLSL
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_nonuniform_qualifier : enable
#include "material.glsl"
#include "color.glsl"
#include "camera.glsl"
#include "light.glsl"

#ifndef SCENE_SET
#define SCENE_SET 1
#endif

struct vertex
{
    vec3 pos;
    vec3 normal;
    vec2 uv;
    vec4 tangent;
};

struct vertex_data
{
    vec3 pos;
#ifdef CALC_PREV_VERTEX_POS
    vec3 prev_pos;
#endif
    vec3 hard_normal;
    vec3 smooth_normal;
    vec3 mapped_normal;
    vec2 uv;
    vec3 tangent;
    vec3 bitangent;
    bool back_facing;
    int instance_id;
    int primitive_id;
#ifdef CALC_TRIANGLE_CORNERS
    vec3 triangle_pos[3];
    vec2 triangle_uv[3];
#endif
};

struct instance
{
    int light_base_id;
    int sh_grid_index;
    uint pad;
    float shadow_terminator_mul;
    mat4 model;
    mat4 model_normal;
    mat4 model_prev;
    material mat;
};

layout(binding = 0, set = SCENE_SET, scalar) buffer instance_data_buffer
{
    instance o[];
} instances;

layout(binding = 1, set = SCENE_SET, scalar) buffer directional_light_buffer
{
    directional_light lights[];
} directional_lights;

layout(binding = 2, set = SCENE_SET, scalar) buffer point_light_buffer
{
    point_light lights[];
} point_lights;

layout(binding = 3, set = SCENE_SET, scalar) buffer tri_light_buffer
{
    tri_light lights[];
} tri_lights;

layout(binding = 4, set = SCENE_SET, scalar) buffer vertex_buffer
{
    vertex v[];
} vertices[];

layout(binding = 5, set = SCENE_SET) buffer index_buffer
{
    uint i[];
} indices[];

layout(binding = 6, set = SCENE_SET) uniform sampler2D textures[];

// Explicit light sampling stops its visibility ray before the emitter, so
// any-hit cannot reject a MASK hole at the sampled endpoint. Apply the same
// coverage here. Non-MASK emission sampling keeps its legacy behavior.
float triangle_light_mask_coverage(tri_light light, vec3 bary)
{
    material mat = instances.o[light.instance_id].mat;
    if(!material_is_alpha_mask(mat)) return 1.0f;
    float alpha = mat.albedo_factor.a;
    if(mat.albedo_tex_id >= 0)
    {
        // Use full-precision mesh UVs, not the light's half-packed emission
        // UVs, so a cutoff edge agrees with ray traversal.
        uint i0 = indices[nonuniformEXT(light.instance_id)].i[3*light.primitive_id];
        uint i1 = indices[nonuniformEXT(light.instance_id)].i[3*light.primitive_id+1];
        uint i2 = indices[nonuniformEXT(light.instance_id)].i[3*light.primitive_id+2];
        vec2 uv = bary.x * vertices[nonuniformEXT(light.instance_id)].v[i0].uv +
            bary.y * vertices[nonuniformEXT(light.instance_id)].v[i1].uv +
            bary.z * vertices[nonuniformEXT(light.instance_id)].v[i2].uv;
        // Match the implicit base-LOD alpha test in ray traversal.
        alpha *= textureLod(textures[nonuniformEXT(mat.albedo_tex_id)], uv, 0.0f).a;
    }
    return material_coverage(mat, alpha);
}

#ifdef USE_EXPLICIT_GRADIENTS
sampled_material sample_material(material mat, inout vertex_data v, vec2 duvdx, vec2 duvdy)
#define sample_texture(index, uv) \
    textureGrad(textures[nonuniformEXT(index)], uv, duvdx, duvdy)
#else
sampled_material sample_material(material mat, inout vertex_data v)
#define sample_texture(index, uv) texture(textures[nonuniformEXT(index)], uv)
#endif
{
    sampled_material res;
    res.albedo = mat.albedo_factor;
    if(mat.albedo_tex_id >= 0)
    {
        vec4 tex_col = sample_texture(mat.albedo_tex_id, v.uv);
        tex_col.rgb = inverse_srgb_correction(tex_col.rgb);
        res.albedo *= tex_col;
    }

    res.albedo.a = material_coverage(mat, res.albedo.a);

    vec2 mr = mat.metallic_roughness_factor.xy;
    if(mat.metallic_roughness_tex_id >= 0)
        mr *= sample_texture(mat.metallic_roughness_tex_id, v.uv).bg;
    res.metallic = mr.x;
    // Squaring the roughness is just a thing artists like for some reason,
    // which is why roughness textures are authored to expect that. Which is why
    // we square the roughness here.
    res.roughness = mr.y * mr.y;

    if(mat.normal_tex_id >= 0)
    {
        mat3 tbn = mat3(
            v.tangent,
            v.bitangent,
            v.smooth_normal
        );
        vec3 ts_normal = normalize(sample_texture(mat.normal_tex_id, v.uv).xyz * 2.0f - 1.0f);
        vec3 mapped_normal = tbn *
            (ts_normal * vec3(mat.normal_factor, mat.normal_factor, 1.0f));
        // Sometimes annoying stuff happens and the normal is broken. This isn't
        // usually fatal in rasterization, but is one source of NaN values in
        // path tracing.
        float mapped_normal_length_squared = dot(mapped_normal, mapped_normal);
        bool mapped_normal_valid = !any(isnan(mapped_normal)) &&
            !any(isinf(mapped_normal)) && mapped_normal_length_squared > 1e-20f &&
            !isnan(mapped_normal_length_squared) &&
            !isinf(mapped_normal_length_squared);
        v.mapped_normal = mapped_normal_valid ? normalize(mapped_normal) :
            v.smooth_normal;
    }

    res.emission = mat.emission_factor.rgb;
    if(mat.emission_tex_id >= 0)
        res.emission *= sample_texture(mat.emission_tex_id, v.uv).rgb;

    res.transmittance = mat.transmittance;
    if(v.back_facing && res.transmittance > 0.0001f)
    {
        res.ior_in = mat.ior;
        res.ior_out = 1.0f;
    }
    else
    {
        res.ior_in = 1.0f;
        res.ior_out = mat.ior;
    }

    float f0 = (res.ior_out-res.ior_in)/(res.ior_out+res.ior_in);
    f0 *= f0;
    res.f0 = f0;
    res.flags = mat.flags;
    res.shadow_terminator_mul = 1.0f;
    return res;
}

layout(binding = 7, set = SCENE_SET) uniform sampler2D environment_map_tex;

#include "alias_table.glsl"
layout(binding = 8, set = SCENE_SET) readonly buffer environment_map_alias_table_buffer
{
    alias_table_entry entries[];
} environment_map_alias_table;

layout(binding = 9, set = SCENE_SET, scalar) uniform scene_metadata_buffer
{
    uint instance_count;
    uint point_light_count;
    uint directional_light_count;
    uint tri_light_count;
    vec4 environment_factor;
    int environment_proj;
    mat4 environment_to_world;
    mat4 world_to_environment;
} scene_metadata;

vec3 environment_uv_to_world_direction(vec2 uv)
{
    vec3 local_dir=environment_uv_to_local_direction(uv,scene_metadata.environment_proj);
    return normalize(mat3(scene_metadata.environment_to_world)*local_dir);
}

vec2 environment_world_direction_to_uv(vec3 direction)
{
    vec3 local_dir=normalize(mat3(scene_metadata.world_to_environment)*direction);
    return environment_local_direction_to_uv(local_dir,scene_metadata.environment_proj);
}

float environment_alias_pdf(float table_pdf, vec2 uv)
{
    // UV-to-solid-angle Jacobian. Equal-area tables already store dP/dw.
    return scene_metadata.environment_proj == 0 ?
        table_pdf / max(sin(M_PI * uv.y), 1e-7f) : table_pdf;
}

int environment_world_direction_to_pixel_id(vec3 direction,ivec2 size)
{
    vec3 local_dir=normalize(mat3(scene_metadata.world_to_environment)*direction);
    if(scene_metadata.environment_proj==0)
        return latlong_direction_to_pixel_id(local_dir,size);
    vec2 uv=environment_local_direction_to_uv(local_dir,scene_metadata.environment_proj);
    ivec2 p=clamp(ivec2(uv*vec2(size)),ivec2(0),size-1);
    return p.x+p.y*size.x;
}

#define POINT_LIGHT_FOR_BEGIN(world_pos) \
    for(uint item_index = 0; item_index < scene_metadata.point_light_count; ++item_index) {
#define POINT_LIGHT_FOR_END }

struct camera_pair
{
    camera_data current;
    camera_data previous;
};

layout(binding = 10, set = SCENE_SET) readonly buffer camera_data_buffer
{
    camera_pair pairs[];
} camera;

#ifdef RAY_TRACING
layout(binding = 11, set = SCENE_SET) uniform accelerationStructureEXT tlas;
#endif

#endif
