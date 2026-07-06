#ifndef SSC_COMMON_GLSL
#define SSC_COMMON_GLSL

#define SSC_INVALID_INSTANCE 0xFFFFFFFFu
#define SSC_SINGLE_SAMPLING 0u
#define SSC_MULTI_SAMPLING 1u
#define SSC_ADAPTIVE_SAMPLING 2u
#define SSC_SINGLE_SHADING 0u
#define SSC_MULTI_SHADING 1u

uint ssc_occupancy_bits()
{
    return (1u << control.layers) - 1u;
}

uint ssc_visibility_bits()
{
    return ssc_occupancy_bits() << control.layers;
}

uint ssc_occupied(uint mask_value)
{
    return mask_value & ssc_occupancy_bits();
}

uint ssc_visible(uint mask_value)
{
    return (mask_value >> control.layers) & ssc_occupancy_bits() & ssc_occupied(mask_value);
}

uint ssc_active(uint mask_value)
{
    return ssc_occupied(mask_value) | ((mask_value >> control.layers) & ssc_occupancy_bits());
}

bool ssc_is_occupied(uint mask_value, uint slot)
{
    return (mask_value & (1u << slot)) != 0u;
}

bool ssc_is_visible(uint mask_value, uint slot)
{
    uint bit = 1u << slot;
    return (ssc_occupied(mask_value) & bit) != 0u && (((mask_value >> control.layers) & bit) != 0u);
}

uint ssc_set_visible(uint mask_value, uint slot)
{
    return mask_value | (1u << slot) | (1u << (slot + control.layers));
}

uint ssc_set_invisible(uint mask_value, uint slot)
{
    return (mask_value | (1u << slot)) & ~(1u << (slot + control.layers));
}

uint ssc_make_uninitialized(uint mask_value, uint slot)
{
    return (mask_value & ~(1u << slot)) | (1u << (slot + control.layers));
}

uint ssc_disable(uint mask_value, uint slot)
{
    return mask_value & ~(1u << slot) & ~(1u << (slot + control.layers));
}

uint ssc_choose_nth_bit(uint mask_value, uint n)
{
    uint count = bitCount(mask_value);
    if(count == 0u)
        return 0u;
    n = min(n, count - 1u);
    for(uint i = 0u; i < n; ++i)
        mask_value &= ~(1u << uint(findLSB(mask_value)));
    return uint(findLSB(mask_value));
}

uint ssc_first_free_slot(uint mask_value)
{
    uint inactive = (~ssc_active(mask_value)) & ssc_occupancy_bits();
    if(inactive != 0u)
        return uint(findLSB(inactive));

    uint invisible = ssc_occupied(mask_value) & ~ssc_visible(mask_value);
    if(invisible != 0u)
        return uint(findLSB(invisible));

    return 0u;
}

uvec4 ssc_encode_geometry_hit(uint instance_id, uint primitive_id, vec2 bary)
{
    return uvec4(instance_id, primitive_id, packHalf2x16(bary), 0u);
}

uvec4 ssc_encode_miss(vec3 dir)
{
    return uvec4(
        SSC_INVALID_INSTANCE,
        SSC_INVALID_INSTANCE,
        packHalf2x16(octahedral_pack(normalize(dir))),
        0u
    );
}

bool ssc_is_miss(uvec4 hit)
{
    return hit.x == SSC_INVALID_INSTANCE;
}

vec2 ssc_hit_bary(uvec4 hit)
{
    return unpackHalf2x16(hit.z);
}

vec3 ssc_miss_dir(uvec4 hit)
{
    return octahedral_unpack(unpackHalf2x16(hit.z));
}

ivec2 ssc_project_pixel(camera_data cam, vec3 pos)
{
    vec3 uv = get_camera_projection(cam, pos);
    vec2 pixel = vec2(uv.x, 1.0f - uv.y) * vec2(control.display_size);
    return ivec2(pixel);
}

bool ssc_project_pixel(camera_data cam, vec3 pos, out ivec2 pixel)
{
    vec3 uv = get_camera_projection(cam, pos);
    pixel = ivec2(vec2(uv.x, 1.0f - uv.y) * vec2(control.display_size));
    return uv.z > 0.0f &&
        all(greaterThanEqual(uv.xy, vec2(0.0f))) &&
        all(lessThan(uv.xy, vec2(1.0f))) &&
        all(greaterThanEqual(pixel, ivec2(0))) &&
        all(lessThan(pixel, ivec2(control.display_size)));
}

vertex_data ssc_get_vertex(uvec4 hit, vec3 view)
{
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    float pdf;
    return get_interpolated_vertex(view, ssc_hit_bary(hit), int(hit.x), int(hit.y), vec3(0), pdf);
#else
    return get_interpolated_vertex(view, ssc_hit_bary(hit), int(hit.x), int(hit.y));
#endif
}

vec3 ssc_environment_radiance(vec3 dir)
{
    vec3 color = scene_metadata.environment_factor.rgb;
    if(scene_metadata.environment_proj >= 0)
    {
        vec2 uv = vec2(0);
        uv.y = asin(-dir.y) / M_PI + 0.5f;
        uv.x = atan(dir.z, dir.x) / (2.0f * M_PI) + 0.5f;
        color *= texture(environment_map_tex, uv).rgb;
    }
    return color;
}

vec4 ssc_temporal_filter(vec4 old_value, vec3 new_color)
{
    vec4 new_value = vec4(new_color, 1.0f);
    if(old_value.a <= 0.0f || control.max_sample_history == 1.0f)
        return new_value;

    float min_alpha = control.max_sample_history > 0.0f ? 1.0f / control.max_sample_history : 0.0f;
    float alpha = max(min_alpha, new_value.a / (old_value.a + new_value.a));
    return vec4(mix(old_value.rgb, new_value.rgb, alpha), old_value.a + 1.0f);
}

local_sampler ssc_init_sampler(ivec2 pixel, uint slot)
{
    local_sampler ls;
    ls.rs = init_random_sampler(uvec4(
        uvec2(pixel),
        slot + control.camera_index * 65537u,
        control.sample_index + control.rng_seed
    ));
    return ls;
}

void ssc_primary_ray(ivec2 pixel, vec2 jitter, out vec3 origin, out vec3 dir)
{
    camera_data cam = camera.pairs[control.camera_index].current;
    vec2 p = vec2(pixel) + jitter;
    p.y = float(control.display_size.y) - p.y;
    get_camera_ray(cam, p, vec2(control.display_size), vec2(0.5f), origin, dir);
}

#endif
