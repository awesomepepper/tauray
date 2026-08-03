// Independent GLSL implementation based on Philippi, Jensen, and Frisvad,
// "Stable Sample Caching for Interactive Stereoscopic Ray Tracing",
// Pacific Graphics 2025:
// https://people.compute.dtu.dk/jerf/papers/abstracts/stablesample.html
// No reference HLSL source is reproduced here.

#ifndef SSC_COMMON_GLSL
#define SSC_COMMON_GLSL

uint ssc_slot_bits()
{
    return control.slots == 32u ? 0xFFFFFFFFu : (1u << control.slots) - 1u;
}

uint ssc_occupied(uint mask_value)
{
    return mask_value & ssc_slot_bits();
}

uint ssc_visibility(uint mask_value)
{
    return (mask_value >> control.slots) & ssc_slot_bits();
}

uint ssc_visible(uint mask_value)
{
    return ssc_occupied(mask_value) & ssc_visibility(mask_value);
}

uint ssc_active(uint mask_value)
{
    return ssc_occupied(mask_value) | ssc_visibility(mask_value);
}

uint ssc_uninitialized(uint mask_value)
{
    return (~ssc_occupied(mask_value)) & ssc_visibility(mask_value) &
        ssc_slot_bits();
}

bool ssc_is_occupied(uint mask_value, uint slot)
{
    return (ssc_occupied(mask_value) & (1u << slot)) != 0u;
}

bool ssc_is_visible(uint mask_value, uint slot)
{
    return (ssc_visible(mask_value) & (1u << slot)) != 0u;
}

uint ssc_set_visible(uint mask_value, uint slot)
{
    return mask_value | (1u << slot) |
        (1u << (slot + control.slots));
}

uint ssc_set_invisible(uint mask_value, uint slot)
{
    return (mask_value | (1u << slot)) &
        ~(1u << (slot + control.slots));
}

uint ssc_make_uninitialized(uint mask_value, uint slot)
{
    return (mask_value & ~(1u << slot)) |
        (1u << (slot + control.slots));
}

uint ssc_disable(uint mask_value, uint slot)
{
    return mask_value & ~(1u << slot) &
        ~(1u << (slot + control.slots));
}

uint ssc_choose_nth_bit(uint bits, uint n)
{
    uint count = bitCount(bits);
    if(count == 0u)
        return 0u;
    n %= count;
    for(uint i = 0u; i < n; ++i)
        bits &= ~(1u << uint(findLSB(bits)));
    return uint(findLSB(bits));
}

uint ssc_hash(uvec3 v)
{
    v = ((v >> 8u) ^ v.yzx) * 1103515245u;
    v = ((v >> 8u) ^ v.yzx) * 1103515245u;
    return v.x ^ v.y ^ v.z;
}

uint ssc_choose_random_bit(uint bits, ivec2 pixel, uint salt)
{
    uint count = bitCount(bits);
    if(count == 0u)
        return 0u;
    uint n = ssc_hash(uvec3(pixel, control.sample_index + salt +
        control.rng_seed)) % count;
    return ssc_choose_nth_bit(bits, n);
}

uint ssc_allocate_slot(uint mask_value, ivec2 pixel, uint salt)
{
    uint free_bits = (~ssc_active(mask_value)) & ssc_slot_bits();
    if(free_bits != 0u)
        return ssc_choose_random_bit(free_bits, pixel, salt);

    uint invisible = ssc_occupied(mask_value) & ~ssc_visible(mask_value);
    if(invisible != 0u)
        return ssc_choose_random_bit(invisible, pixel, salt);

    return SSC_INVALID_ID;
}

uint ssc_encode_unorm24(float value)
{
    return uint(round(clamp(value, 0.0f, 1.0f) * 16777215.0f)) &
        0x00FFFFFFu;
}

float ssc_decode_unorm24(uint value)
{
    return float(value & 0x00FFFFFFu) / 16777215.0f;
}

// first_hit is (instance id, primitive id, payload 0, payload 1).
// Mesh/environment payloads keep their geometry encoding in the low 24 bits
// of z/w and split a persistent 16-bit RNG seed across their high bytes.
// Point lights keep their full float hit distance in z and the seed in the
// low 16 bits of w. Tags depend only on x/y.
uvec4 ssc_encode_mesh(uint instance_id, uint primitive_id, vec2 bary)
{
    return uvec4(
        instance_id, primitive_id,
        ssc_encode_unorm24(bary.x), ssc_encode_unorm24(bary.y)
    );
}

uvec4 ssc_encode_point_light(uint primitive_id, float hit_t)
{
    return uvec4(
        SSC_INVALID_ID, primitive_id, floatBitsToUint(hit_t), 0u
    );
}

uvec4 ssc_encode_environment(vec3 direction)
{
    vec2 packed = octahedral_pack(normalize(direction)) * 0.5f + 0.5f;
    return uvec4(
        SSC_INVALID_ID, SSC_INVALID_ID,
        ssc_encode_unorm24(packed.x), ssc_encode_unorm24(packed.y)
    );
}

bool ssc_is_mesh(uvec4 hit)
{
    return hit.x != SSC_INVALID_ID;
}

bool ssc_is_point_light(uvec4 hit)
{
    return hit.x == SSC_INVALID_ID && hit.y != SSC_INVALID_ID;
}

bool ssc_is_environment(uvec4 hit)
{
    return hit.x == SSC_INVALID_ID && hit.y == SSC_INVALID_ID;
}

uvec4 ssc_attach_rng_seed(uvec4 hit, uint seed)
{
    seed &= 0xFFFFu;
    if(ssc_is_point_light(hit))
    {
        hit.w = (hit.w & 0xFFFF0000u) | seed;
    }
    else
    {
        hit.z = (hit.z & 0x00FFFFFFu) |
            ((seed & 0x00FFu) << 24u);
        hit.w = (hit.w & 0x00FFFFFFu) |
            ((seed & 0xFF00u) << 16u);
    }
    return hit;
}

uint ssc_extract_rng_seed(uvec4 hit)
{
    if(ssc_is_point_light(hit))
        return hit.w & 0xFFFFu;
    return ((hit.z >> 24u) & 0x00FFu) |
        ((hit.w >> 16u) & 0xFF00u);
}

vec2 ssc_barycentrics(uvec4 hit)
{
    return vec2(
        ssc_decode_unorm24(hit.z), ssc_decode_unorm24(hit.w)
    );
}

vec3 ssc_environment_direction(uvec4 hit)
{
    vec2 packed = vec2(
        ssc_decode_unorm24(hit.z), ssc_decode_unorm24(hit.w)
    ) * 2.0f - 1.0f;
    return octahedral_unpack(packed);
}

float ssc_point_light_t(uvec4 hit)
{
    return uintBitsToFloat(hit.z);
}

bool ssc_mesh_topology_valid(uvec4 hit)
{
    if(!ssc_is_mesh(hit) ||
       hit.x >= scene_metadata.instance_count)
        return false;

    uint index_count = uint(
        indices[nonuniformEXT(hit.x)].i.length()
    );
    // Written this way instead of hit.y * 3 + 2 to avoid integer overflow
    // when a corrupted temporal record contains a very large primitive id.
    return index_count >= 3u &&
        hit.y <= (index_count - 3u) / 3u;
}

vertex_data ssc_get_vertex(uvec4 hit, vec3 view)
{
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    float pdf;
    return get_interpolated_vertex(
        view, ssc_barycentrics(hit), int(hit.x), int(hit.y),
        vec3(0), pdf
    );
#else
    return get_interpolated_vertex(
        view, ssc_barycentrics(hit), int(hit.x), int(hit.y)
    );
#endif
}

bool ssc_sample_position(
    uvec4 hit,
    camera_data cam,
    out vec3 position,
    out vec3 direction
){
    vec3 origin = cam.origin.xyz;
    if(ssc_is_mesh(hit))
    {
        if(!ssc_mesh_topology_valid(hit))
            return false;
        vertex_data vd0 = ssc_get_vertex(hit, vec3(0, 0, 1));
        direction = normalize(vd0.pos - origin);
        vertex_data vd = ssc_get_vertex(hit, direction);
        position = vd.pos;
        direction = normalize(position - origin);
        return !any(isnan(position)) && !any(isinf(position));
    }
    if(ssc_is_point_light(hit))
    {
        if(hit.y >= scene_metadata.point_light_count)
            return false;
        position = point_lights.lights[hit.y].pos;
        direction = normalize(position - origin);
        return !any(isnan(position)) && !any(isinf(position));
    }

    direction = ssc_environment_direction(hit);
    position = origin + direction * 1e6f;
    return !any(isnan(direction)) && !any(isinf(direction));
}

bool ssc_project_sample(
    uvec4 hit,
    camera_data cam,
    out ivec2 pixel
){
    vec3 position;
    vec3 direction;
    if(!ssc_sample_position(hit, cam, position, direction))
        return false;

    vec3 uv = get_camera_projection(cam, position);

    pixel = ivec2(
        uv.x * float(control.display_size.x),
        (1.0f - uv.y) * float(control.display_size.y)
    );
    return uv.z > 0.0f &&
        all(greaterThanEqual(uv.xy, vec2(0.0f))) &&
        all(lessThan(uv.xy, vec2(1.0f))) &&
        all(greaterThanEqual(pixel, ivec2(0))) &&
        all(lessThan(pixel, ivec2(control.display_size)));
}

void ssc_primary_ray(
    ivec2 pixel,
    vec2 jitter,
    out vec3 origin,
    out vec3 direction
){
    camera_data cam = camera.pairs[control.camera_index].current;
    vec2 p = vec2(pixel) + jitter;
    p.y = float(control.display_size.y) - p.y;
    get_camera_ray(
        cam, p, vec2(control.display_size), vec2(0.5f),
        origin, direction
    );
}

local_sampler ssc_init_sampler(ivec2 pixel, uint slot)
{
    local_sampler ls;
    ls.rs = init_random_sampler(uvec4(
        uvec2(pixel),
        slot + uint(control.camera_index) * 65537u,
        control.sample_index + control.rng_seed
    ));
    return ls;
}

// A radiance record contributes to reconstruction only when both its running
// history count and every stored component are finite. Keep this predicate
// shared by the masked fallback and resolve passes so a pixel cannot be
// classified differently by the two dispatches.
bool ssc_valid_radiance(vec4 value)
{
    return value.a > 0.0f &&
        !any(isnan(value)) && !any(isinf(value));
}

vec4 ssc_temporal_filter(
    vec4 old_value,
    vec3 new_color,
    float material_min_alpha
)
{
    if(!ssc_valid_radiance(old_value) ||
       control.max_sample_history == 1.0f)
        return vec4(new_color, 1.0f);

    float history_min_alpha = control.max_sample_history > 0.0f ?
        1.0f / control.max_sample_history : 0.0f;
    float min_alpha = max(history_min_alpha, material_min_alpha);
    float alpha = max(min_alpha, 1.0f / (old_value.a + 1.0f));
    float effective_count;
    if(alpha > min_alpha || min_alpha == 0.0f)
        effective_count = old_value.a + 1.0f;
    else
        effective_count = old_value.a /
            (alpha * alpha * old_value.a +
             (1.0f - alpha) * (1.0f - alpha));
    return vec4(mix(old_value.rgb, new_color, alpha), effective_count);
}

float ssc_dither(ivec2 pixel, uint salt)
{
    return float(ssc_hash(uvec3(pixel, control.sample_index * 37u + salt))) /
        float(0xFFFFFFFFu);
}

float ssc_radical_inverse(uint index, uint base)
{
    float inverse_base = 1.0f / float(base);
    float factor = inverse_base;
    float value = 0.0f;
    while(index != 0u)
    {
        value += float(index % base) * factor;
        index /= base;
        factor *= inverse_base;
    }
    return value;
}

// The paper cycles a (2, 3) Halton sequence every 32 frames. The slot is a
// persistent birth salt, while the per-pixel Cranley rotation decorrelates
// equal slots without destroying the low-discrepancy sequence.
vec2 ssc_halton32(ivec2 pixel, uint slot)
{
    uint index = (control.sample_index + slot * 7u) % 32u + 1u;
    vec2 halton = vec2(
        ssc_radical_inverse(index, 2u),
        ssc_radical_inverse(index, 3u)
    );
    vec2 rotation = vec2(
        float(ssc_hash(uvec3(pixel, control.rng_seed ^ 0xA511E9B3u))),
        float(ssc_hash(uvec3(pixel, control.rng_seed ^ 0x63D83595u)))
    ) / float(0xFFFFFFFFu);
    return fract(halton + rotation);
}

#endif
