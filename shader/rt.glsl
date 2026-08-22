#ifndef RT_GLSL
#define RT_GLSL
#define RAY_TRACING
#include "scene.glsl"
#include "gbuffer.glsl"

#ifdef DISTRIBUTION_DATA_BINDING
layout(binding = DISTRIBUTION_DATA_BINDING, set = 0) uniform distribution_data_buffer
{
    uvec2 size;
    uint index;
    uint count;
    uint primary;
    uint samples_accumulated;
} distribution;
#endif

#ifdef PRE_TRANSFORMED_VERTICES
#define TRANSFORM_MAT(name, val) val
#else
#define TRANSFORM_MAT(name, val) (name * val)
#endif

// I would prefer this to be INF, but it's hard to write in glsl.
// Keep the sentinel finite.  Apart from being a valid ray tMax, this value is
// also returned by infinite-light samplers and therefore passes through the
// same finite-value guards as ordinary light distances.  1e39 overflows an
// IEEE-754 float to +inf, which made every environment/directional NEE sample
// look invalid and silently dropped that MIS technique.
#define RAY_MAX_DIST 1e18f

bool rt_valid_direction(vec3 direction)
{
    float length_squared = dot(direction, direction);
    // A NaN component makes the dot product NaN; an infinite component (or an
    // overflowing finite vector) makes it infinity.  The ordered range check
    // therefore validates both the vector and its usable length in one place.
    return length_squared > 1e-20f && length_squared <= FLT_MAX;
}

vec3 rt_safe_normalize(vec3 direction, vec3 fallback)
{
    return rt_valid_direction(direction) ? normalize(direction) : fallback;
}

#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
vertex_data get_interpolated_vertex(vec3 view, vec2 barycentrics, int instance_id, int primitive_id, vec3 pos, out float pdf)
#else
vertex_data get_interpolated_vertex(vec3 view, vec2 barycentrics, int instance_id, int primitive_id)
#endif
{
    instance o = instances.o[instance_id];
    ivec3 i = ivec3(
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+0],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+1],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+2]
    );
    vertex v0 = vertices[nonuniformEXT(instance_id)].v[i.x];
    vertex v1 = vertices[nonuniformEXT(instance_id)].v[i.y];
    vertex v2 = vertices[nonuniformEXT(instance_id)].v[i.z];

    vec3 b = vec3(1.0f - barycentrics.x - barycentrics.y, barycentrics);

    vec4 avg_tangent = v0.tangent * b.x + v1.tangent * b.y + v2.tangent * b.z;

    vertex_data interp;

    vec4 model_pos = vec4(v0.pos * b.x + v1.pos * b.y + v2.pos * b.z, 1);
    interp.pos = TRANSFORM_MAT(o.model, model_pos).xyz;
#ifdef CALC_TRIANGLE_CORNERS
    interp.triangle_pos[0] = TRANSFORM_MAT(o.model, vec4(v0.pos, 1)).xyz;
    interp.triangle_pos[1] = TRANSFORM_MAT(o.model, vec4(v1.pos, 1)).xyz;
    interp.triangle_pos[2] = TRANSFORM_MAT(o.model, vec4(v2.pos, 1)).xyz;
    interp.triangle_uv[0] = v0.uv;
    interp.triangle_uv[1] = v1.uv;
    interp.triangle_uv[2] = v2.uv;
#endif

#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    if(o.light_base_id >= 0)
    {
        pdf = sample_triangle_light_pdf(
            interp.pos - pos,
            TRANSFORM_MAT(o.model, vec4(v0.pos, 1)).xyz - pos,
            TRANSFORM_MAT(o.model, vec4(v1.pos, 1)).xyz - pos,
            TRANSFORM_MAT(o.model, vec4(v2.pos, 1)).xyz - pos
        );
    }
    else pdf = 0.0f;
#endif

#ifdef CALC_PREV_VERTEX_POS
    if(o.has_prev_pos_data != 0u)
    {
        vec3 prev_model_pos =
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.x].xyz * b.x +
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.y].xyz * b.y +
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.z].xyz * b.z;
        interp.prev_pos = (o.model_prev * vec4(prev_model_pos, 1.0f)).xyz;
    }
    else
    {
#ifdef PRE_TRANSFORMED_VERTICES
        interp.prev_pos = (o.model_prev * inverse(o.model) * model_pos).xyz;
#else
        interp.prev_pos = (o.model_prev * model_pos).xyz;
#endif
    }
#endif
    // Degenerate triangles and zero-length vertex normals may still be
    // reported by ray traversal. Keep them from poisoning the whole path.
    vec3 fallback_normal = rt_safe_normalize(-view, vec3(0.0f, 0.0f, 1.0f));
    vec3 smooth_normal = TRANSFORM_MAT(
        mat3(o.model_normal),
        (v0.normal * b.x + v1.normal * b.y + v2.normal * b.z)
    );
    vec3 hard_normal = TRANSFORM_MAT(
        mat3(o.model_normal), cross(v1.pos-v0.pos, v2.pos-v0.pos)
    );
    bool smooth_normal_valid = rt_valid_direction(smooth_normal);
    bool hard_normal_valid = rt_valid_direction(hard_normal);
    interp.smooth_normal = smooth_normal_valid ? normalize(smooth_normal) :
        (hard_normal_valid ? normalize(hard_normal) : fallback_normal);
    interp.hard_normal = hard_normal_valid ? normalize(hard_normal) :
        interp.smooth_normal;

    vec3 tangent = TRANSFORM_MAT(mat3(o.model_normal), avg_tangent.xyz);
    tangent -= interp.smooth_normal * dot(interp.smooth_normal, tangent);
    interp.tangent = rt_valid_direction(tangent) ? normalize(tangent) :
        create_tangent(interp.smooth_normal);
    float tangent_handedness = avg_tangent.w < 0.0f ? -1.0f : 1.0f;
    interp.bitangent = cross(interp.smooth_normal, interp.tangent) *
        tangent_handedness;
    interp.uv = v0.uv * b.x + v1.uv * b.y + v2.uv * b.z;

    // Flip normal if back-facing triangle
    interp.back_facing = dot(interp.hard_normal, view) > 0;
    if(interp.back_facing)
    {
        interp.smooth_normal = -interp.smooth_normal;
        interp.hard_normal = -interp.hard_normal;
    }
    interp.mapped_normal = interp.smooth_normal;
    interp.instance_id = instance_id;
    interp.primitive_id = primitive_id;

    return interp;
}

// Reconnection normally needs only the sampled position, geometric normal and
// triangle-light PDF.  Avoid building the full shading frame (smooth normal,
// tangent, bitangent, UV gradients and cached triangle corners) for that hot
// path.  Unlike the old unchecked interpolation, a collapsed triangle is
// rejected here so it cannot introduce a non-finite direction into reuse.
bool get_reconnection_vertex(
    vec2 barycentrics,
    int instance_id,
    int primitive_id,
    vec3 sample_origin,
    out vertex_data interp,
    out float pdf
){
    instance o = instances.o[instance_id];
    ivec3 i = ivec3(
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+0],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+1],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+2]
    );
    vertex v0 = vertices[nonuniformEXT(instance_id)].v[i.x];
    vertex v1 = vertices[nonuniformEXT(instance_id)].v[i.y];
    vertex v2 = vertices[nonuniformEXT(instance_id)].v[i.z];

    vec3 b = vec3(1.0f - barycentrics.x - barycentrics.y, barycentrics);
    vec4 model_pos = vec4(
        v0.pos * b.x + v1.pos * b.y + v2.pos * b.z, 1.0f
    );
    interp.pos = TRANSFORM_MAT(o.model, model_pos).xyz;

#ifdef CALC_PREV_VERTEX_POS
    if(o.has_prev_pos_data != 0u)
    {
        vec3 prev_model_pos =
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.x].xyz * b.x +
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.y].xyz * b.y +
            previous_vertex_positions[nonuniformEXT(instance_id)].p[i.z].xyz * b.z;
        interp.prev_pos =
            (o.model_prev * vec4(prev_model_pos, 1.0f)).xyz;
    }
    else
    {
#ifdef PRE_TRANSFORMED_VERTICES
        interp.prev_pos =
            (o.model_prev * inverse(o.model) * model_pos).xyz;
#else
        interp.prev_pos = (o.model_prev * model_pos).xyz;
#endif
    }
#endif

    vec3 hard_normal = TRANSFORM_MAT(
        mat3(o.model_normal), cross(v1.pos-v0.pos, v2.pos-v0.pos)
    );
    float hard_normal_length2 = dot(hard_normal, hard_normal);
    if(!(hard_normal_length2 > 1e-20f &&
         hard_normal_length2 <= FLT_MAX))
        return false;
    interp.hard_normal = hard_normal * inversesqrt(hard_normal_length2);

#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    if(o.light_base_id >= 0)
    {
        pdf = sample_triangle_light_pdf(
            interp.pos - sample_origin,
            TRANSFORM_MAT(o.model, vec4(v0.pos, 1.0f)).xyz - sample_origin,
            TRANSFORM_MAT(o.model, vec4(v1.pos, 1.0f)).xyz - sample_origin,
            TRANSFORM_MAT(o.model, vec4(v2.pos, 1.0f)).xyz - sample_origin
        );
    }
    else pdf = 0.0f;
#else
    pdf = 0.0f;
#endif
    return true;
}

void get_interpolated_vertex_light(vec3 view, vec2 barycentrics, int instance_id, int primitive_id, out vec2 uv)
{
    instance o = instances.o[instance_id];
    ivec3 i = ivec3(
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+0],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+1],
        indices[nonuniformEXT(instance_id)].i[3*primitive_id+2]
    );
    vertex v0 = vertices[nonuniformEXT(instance_id)].v[i.x];
    vertex v1 = vertices[nonuniformEXT(instance_id)].v[i.y];
    vertex v2 = vertices[nonuniformEXT(instance_id)].v[i.z];

    vec3 b = vec3(1.0f - barycentrics.x - barycentrics.y, barycentrics);
    uv = v0.uv * b.x + v1.uv * b.y + v2.uv * b.z;
}

#ifdef USE_EXPLICIT_GRADIENTS
sampled_material sample_material(int instance_id, inout vertex_data v, vec2 duvdx, vec2 duvdy)
#else
sampled_material sample_material(int instance_id, inout vertex_data v)
#endif
{
    instance o = instances.o[instance_id];
    material mat = o.mat;
#ifdef USE_EXPLICIT_GRADIENTS
    sampled_material res = sample_material(mat, v, duvdx, duvdy);
#else
    sampled_material res = sample_material(mat, v);
#endif
    res.shadow_terminator_mul = o.shadow_terminator_mul;
    return res;
}

bool is_material_skippable(int instance_id, vec2 uv, float alpha_cutoff)
{
    material mat = instances.o[instance_id].mat;
    vec4 albedo = mat.albedo_factor;
    if(mat.albedo_tex_id >= 0)
        albedo *= texture(textures[nonuniformEXT(mat.albedo_tex_id)], uv);

    return (albedo.a <= alpha_cutoff);
}

// Ray-query and any-hit candidate traversal order is implementation-defined.
// Deriving alpha decisions by advancing one RNG stream per visited candidate
// therefore makes an otherwise identical ray choose different intersections.
// Hash the immutable ray seed together with the candidate identity instead.
float stable_candidate_alpha_cutoff(
    uint ray_seed,
    uint instance_id,
    uint primitive_id
){
    uvec4 hash_state = uvec4(
        ray_seed, instance_id, primitive_id, 0x9E3779B9u
    );
    uvec4 random_value = pcg4d(hash_state);
    // Use the high 24 bits so the converted float is strictly below 1. A
    // rounded cutoff of exactly 1 would occasionally reject opaque alpha=1.
    return float(random_value.x >> 8u) * (1.0f / 16777216.0f);
}

// A workaround for the shadow terminator problem, the idea is from
// the Appleseed renderer. This is not physically based, so it's easy to
// disable. It shouldn't do anything if mul == 1, which should be the default
// for all objects.
void shadow_terminator_fix(inout vec3 contrib, float cos_l, in sampled_material mat)
{
#ifdef USE_SHADOW_TERMINATOR_FIX
    float s = (cos_l <= 0 || mat.shadow_terminator_mul == 1) ?
        1.0f : max(cos(acos(clamp(cos_l, -1.0f, 1.0f)) *
            mat.shadow_terminator_mul) / cos_l, 0.0f);
    contrib *= s;
#endif
}

#ifdef DISTRIBUTION_DATA_BINDING
camera_data get_camera()
{
    return camera.pairs[gl_LaunchIDEXT.z].current;
}

camera_data get_prev_camera()
{
    return camera.pairs[gl_LaunchIDEXT.z].previous;
}

#if DISTRIBUTION_STRATEGY == 2
//Permute region for the pixel i
uint permute_region_id(uint i)
{
    uint total_size = distribution.size.x * distribution.size.y;
    if(total_size == 0u)
        return 0u;

    uint b = min(distribution.count, 31u);
    uint region_count = 1u << b;
    // Avoid both overflow in ceil(total_size / region_count) and an undefined
    // shift by 32 for the single-region (b == 0) case.
    uint region_size = total_size / region_count +
        uint(total_size % region_count != 0u);
    uint region_id = i / region_size; //Get the id of the region
    uint k = b == 0u ? 0u : bitfieldReverse(region_id) >> (32u - b);
    return k * region_size + i % region_size;
}
#endif

ivec2 get_pixel_pos()
{
#if !defined(DISTRIBUTION_STRATEGY) || DISTRIBUTION_STRATEGY == 0
    return ivec2(gl_LaunchIDEXT.xy);
#elif DISTRIBUTION_STRATEGY == 1
    return ivec2(
        gl_LaunchIDEXT.x,
        gl_LaunchIDEXT.y * distribution.count + distribution.index
    );
#elif DISTRIBUTION_STRATEGY == 2
    uint j = permute_region_id(distribution.index + gl_LaunchIDEXT.x);

    if(j < distribution.size.x * distribution.size.y)
        return ivec2(j % distribution.size.x, j / distribution.size.x);
    // Shuffled regions are rounded up to an equal size, so the final region
    // can contain padding invocations.  Give those invocations a safe pixel
    // for RNG/ray setup; get_write_pixel_pos() suppresses their output.
    return ivec2(0);
#endif
}

ivec3 get_write_pixel_pos(in camera_data cam)
{
#if !defined(DISTRIBUTION_STRATEGY) || DISTRIBUTION_STRATEGY == 0
    return ivec3(gl_LaunchIDEXT.xyz);
#elif DISTRIBUTION_STRATEGY == 1
    uvec3 write_pos = gl_LaunchIDEXT.xyz;
    if(distribution.primary == 1)
        write_pos.y = write_pos.y * distribution.count + distribution.index;
    return ivec3(write_pos);
#elif DISTRIBUTION_STRATEGY == 2
    uvec3 write_pos = uvec3(
        gl_LaunchIDEXT.x%distribution.size.x,
        gl_LaunchIDEXT.x/distribution.size.x,
        gl_LaunchIDEXT.z
    );

    uint j = permute_region_id(distribution.index + gl_LaunchIDEXT.x);

    if(distribution.primary == 1)
        write_pos = uvec3(j % distribution.size.x, j / distribution.size.x, gl_LaunchIDEXT.z);

    if(j < distribution.size.x * distribution.size.y)
        return ivec3(write_pos);
    return ivec3(-1);
#endif
}

uvec2 get_screen_size()
{
#if !defined(DISTRIBUTION_STRATEGY) || DISTRIBUTION_STRATEGY == 0
    return uvec2(gl_LaunchSizeEXT.xy);
#else
    return distribution.size;
#endif
}

// DoF version
void get_screen_camera_ray(in camera_data cam, vec2 pixel_offset, vec2 dof_u, out vec3 origin, out vec3 dir)
{
    vec2 p = vec2(get_pixel_pos()) + (pixel_offset*0.5f+0.5f);
    // Flip into OpenGL coordinates.
    uvec2 size = get_screen_size();
    p.y = size.y - p.y;
    get_camera_ray(cam, p, vec2(size), dof_u, origin, dir);
}

// Pinhole version
void get_screen_camera_ray(in camera_data cam, vec2 pixel_offset, out vec3 origin, out vec3 dir)
{
    get_screen_camera_ray(cam, pixel_offset, vec2(0.5), origin, dir);
}
#endif

// Based on CC0 code from https://gist.github.com/juliusikkala/6c8c186f0150fe877a55cee4d266b1b0
vec3 sample_environment_map(
    uvec3 rand,
    out vec3 shadow_ray_direction,
    out float shadow_ray_length,
    out float pdf
){
    vec3 color = scene_metadata.environment_factor.rgb;
    if(scene_metadata.environment_proj >= 0)
    {
        uvec2 size = textureSize(environment_map_tex, 0).xy;
        // Split each 32-bit random integer exactly into a uniform texel index
        // (the high product word) and a uniform in-texel offset (the low word).
        // The former division/multiply scheme had unequal last buckets and
        // incorrectly used the total pixel count for both axis offsets.
        uvec2 ip;
        uvec2 residual;
        umulExtended(rand.x, size.x, ip.x, residual.x);
        umulExtended(rand.y, size.y, ip.y, residual.y);
        int i = int(ip.x + ip.y * size.x);
        alias_table_entry at = environment_map_alias_table.entries[i];
        pdf = at.pdf;
        // `probability` is an exclusive integer threshold. A zero-probability
        // primary entry must therefore always choose its alias. Full-
        // probability entries alias to themselves, so UINT_MAX remains safe.
        if(rand.z >= at.probability)
        {
            i = int(at.alias_id);
            pdf = at.alias_pdf;
        }

        ivec2 p = ivec2(i % size.x, i / size.x);
        // Convert 24 exact high bits to [0,1). Converting the full uint to a
        // float can round UINT_MAX to 2^32 and produce an offset of exactly
        // one, sampling the neighbouring texel under the selected texel's PDF.
        vec2 off = vec2(residual >> 8u) * (1.0f / 16777216.0f);
        vec2 uv = (vec2(p) + off)/vec2(size);

        if(scene_metadata.environment_proj == 0)
        {
            // Uniform UV sampling is not uniform in solid angle for a
            // latitude-longitude texel.  Interpolate cos(theta), then invert,
            // so the constant per-texel PDF stored in the alias table is exact.
            float cos_theta_0 = cos(M_PI * float(p.y) / float(size.y));
            float cos_theta_1 = cos(M_PI * float(p.y + 1) / float(size.y));
            float cos_theta = mix(cos_theta_0, cos_theta_1, off.y);
            uv.y = acos(clamp(cos_theta, -1.0f, 1.0f)) / M_PI;
        }

        shadow_ray_direction = environment_uv_to_world_direction(uv);

        color *= texture(environment_map_tex, vec2(uv.x, uv.y)).rgb;
    }
    else
    {
        pdf = 1.0f / (4.0f * M_PI);
        shadow_ray_direction = sample_sphere(vec2(rand.xy) * INV_UINT32_MAX);
    }
    shadow_ray_length = RAY_MAX_DIST;
    return color;
}

float sample_environment_map_pdf(vec3 dir)
{
    if(scene_metadata.environment_proj >= 0)
    {
        uvec2 size = textureSize(environment_map_tex, 0).xy;
        uint i = environment_world_direction_to_pixel_id(dir, ivec2(size));
        alias_table_entry at = environment_map_alias_table.entries[i];
        return at.pdf;
    }
    else return 1.0f / (4.0f * M_PI);
}

void get_nee_sampling_probabilities(out float point, out float triangle, out float directional, out float envmap)
{
#ifdef NEE_SAMPLE_POINT_LIGHTS
    if(scene_metadata.point_light_count > 0) point = NEE_SAMPLE_POINT_LIGHTS;
    else
#endif
    point = 0.0f;

#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    if(scene_metadata.tri_light_count > 0) triangle = NEE_SAMPLE_EMISSIVE_TRIANGLES;
    else
#endif
    triangle = 0.0f;

#ifdef NEE_SAMPLE_DIRECTIONAL_LIGHTS
    if(scene_metadata.directional_light_count > 0) directional = NEE_SAMPLE_DIRECTIONAL_LIGHTS;
    else
#endif
    directional = 0.0f;

#ifdef NEE_SAMPLE_ENVMAP
    if(scene_metadata.environment_proj >= 0) envmap = NEE_SAMPLE_ENVMAP;
    else
#endif
    envmap = 0.0f;

    // Scale first so finite, highly disparate user weights cannot overflow
    // the normalization sum. Adding an epsilon to 1/sum makes the returned
    // probabilities sum to more than one and biases the final technique.
    float max_weight = max(max(point, triangle), max(directional, envmap));
    if(max_weight <= 0.0f)
        return;

    point /= max_weight;
    triangle /= max_weight;
    directional /= max_weight;
    envmap /= max_weight;
    float sum = point + triangle + directional + envmap;
    float inv_sum = 1.0f / sum;

    point *= inv_sum;
    triangle *= inv_sum;
    directional *= inv_sum;
    envmap *= inv_sum;

    // Sampling subtracts probabilities in point/triangle/environment/
    // directional order. Assign the last enabled technique the exact FP32
    // remainder so every random value in [0,1) is covered without bias.
    if(directional > 0.0f)
        directional = max(1.0f - point - triangle - envmap, 0.0f);
    else if(envmap > 0.0f)
        envmap = max(1.0f - point - triangle, 0.0f);
    else if(triangle > 0.0f)
        triangle = max(1.0f - point, 0.0f);
    else
        point = 1.0f;
}

#endif

