// Independent GLSL implementation based on Philippi, Jensen, and Frisvad,
// "Stable Sample Caching for Interactive Stereoscopic Ray Tracing",
// Pacific Graphics 2025:
// https://people.compute.dtu.dk/jerf/papers/abstracts/stablesample.html
// No reference HLSL source is reproduced here.

#ifndef SSC_STATS_GLSL
#define SSC_STATS_GLSL

#ifndef SSC_STATS_BINDING
#define SSC_STATS_BINDING 15
#endif

// Stable Sample Caching diagnostic counters. This descriptor and every
// associated atomic operation are compiled out unless SSC_DEBUG_STATS is
// defined for the SSC pipeline variant.
#ifdef SSC_DEBUG_STATS
layout(binding = SSC_STATS_BINDING, set = 0, scalar) buffer ssc_stats_buffer
{
    uint reprojection_attempts;
    uint reprojected;
    uint evicted;
    uint primary_new_rays;

    uint primary_validation_rays;
    uint validation_passed;
    uint validation_failed;
    uint fallback_primary_rays;

    uint shade_selected;
    uint shade_forced;
    uint shade_evaluated;
    uint secondary_rays;

    uint shadow_rays;
    uint occupied_samples;
    uint visible_samples;
    uint empty_resolve_pixels;

    uint nonfinite_radiance;
    uint worklist_overflow;
    uint invalid_masks;
    uint invalid_first_hits;

    // Resolve-only reference checks. The first counter detects divergence
    // between the production c_s-weighted reduction and an independent
    // debug reduction. The second records pixels whose closest finite hit is
    // visible but has no valid radiance yet.
    uint resolve_reference_mismatch;
    uint resolve_nearest_unshaded_hits;
    uint reset_refresh;
    uint reserved_1;
} ssc_stats;

#define SSC_STATS_INC(member) atomicAdd(ssc_stats.member, 1u)
#define SSC_STATS_ADD(member, value) atomicAdd(ssc_stats.member, value)
#define SSC_STATS_OR(member, value) atomicOr(ssc_stats.member, value)
#else
#define SSC_STATS_INC(member)
#define SSC_STATS_ADD(member, value)
#define SSC_STATS_OR(member, value)
#endif

#endif
