#ifndef SSC_RESTIR_REFRESH_GLSL
#define SSC_RESTIR_REFRESH_GLSL
#include "ssc_scheduler_v1.glsl"

layout(binding = 8, set = 0, r32ui) uniform readonly uimage2D geometry_risk_mask;
layout(binding = 9, set = 0, r32ui) uniform readonly uimage2D new_visible_mask;

// Mandatory updates also supply the lattice donors. They consume budget
// first and are retained even on frames that exceed the requested rate.
uint ssc_required_refresh(ivec2 pixel, uint visible)
{
    if(control.reset_refresh != 0u || imageLoad(geometry_risk_mask, pixel).x != 0u)
        return visible;
    uint required = imageLoad(new_visible_mask, pixel).x & visible;
    if(visible != 0u && ssc_v1_is_baseline_pixel(pixel))
        required |= 1u << ssc_v1_baseline_slot(visible);
    return required;
}

// Bin zero is reserved for mandatory updates. Half-octaves distinguish
// short glossy histories while still covering long diffuse histories.
uint ssc_refresh_bin(ivec2 pixel, uint slot)
{
#ifdef SSC_RESTIR_MATERIAL_FEEDBACK
    float count = imageLoad(cache_radiance, ivec3(pixel, int(slot))).a;
    if(isnan(count) || isinf(count) || count <= 1.0f)
        return 1u;
    return 1u + uint(min(floor(2.0f * log2(count)), 13.0f));
#else
    return 1u;
#endif
}
#endif
