#ifndef SSC_SCHEDULER_V1_GLSL
#define SSC_SCHEDULER_V1_GLSL

// Shared rotating square lattice used by V1 primary validation and shading.
// A zero value is treated as one defensively; the host should validate and
// provide a strictly positive baseline_size.
uint ssc_v1_baseline_size()
{
    // Keep size^2 representable so modulo/division remain defined even if a
    // malformed host value bypasses option validation.
    return clamp(control.baseline_size, 1u, 65535u);
}

uint ssc_v1_baseline_area()
{
    uint size = ssc_v1_baseline_size();
    return size * size;
}

bool ssc_v1_is_baseline_pixel(ivec2 pixel)
{
    uint size = ssc_v1_baseline_size();
    uint area = ssc_v1_baseline_area();
    uvec2 local_pixel = uvec2(pixel) % size;
    uint local_index = local_pixel.y * size + local_pixel.x;
    return local_index == control.sample_index % area;
}

uint ssc_v1_choose_nth_bit(uint bits, uint n)
{
    uint count = bitCount(bits);
    if(count == 0u)
        return SSC_INVALID_ID;
    n %= count;
    for(uint i = 0u; i < n; ++i)
        bits &= ~(1u << uint(findLSB(bits)));
    return uint(findLSB(bits));
}

uint ssc_v1_baseline_slot(uint candidates)
{
    if(candidates == 0u)
        return SSC_INVALID_ID;
    uint epoch = control.sample_index / ssc_v1_baseline_area();
    return ssc_v1_choose_nth_bit(candidates, epoch);
}

#endif
