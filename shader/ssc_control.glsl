// Independent GLSL implementation based on Philippi, Jensen, and Frisvad,
// "Stable Sample Caching for Interactive Stereoscopic Ray Tracing",
// Pacific Graphics 2025:
// https://people.compute.dtu.dk/jerf/papers/abstracts/stablesample.html
// No reference HLSL source is reproduced here.

#ifndef SSC_CONTROL_GLSL
#define SSC_CONTROL_GLSL

layout(push_constant, scalar) uniform ssc_push_constant_buffer
{
    uvec2 display_size;
    uint slots;
    float target_density;
    float density_tolerance;
    float shading_rate;
    float min_ray_dist;
    float visibility_epsilon;
    float edge_epsilon;
    float max_sample_history;
    uint sample_index;
    uint camera_index;
    uint tracing_mode;
    uint shading_mode;
    uint reprojection_mode;
    uint rng_seed;
    uint history_valid;
    uint debug_stats;

    // Fields consumed by path_tracer.glsl.
    uint samples;
    uint previous_samples;
    float indirect_clamping;
    float film_radius;
    float russian_roulette_delta;
    int antialiasing;
    float regularization_gamma;
    // V1 scheduler controls. They remain in the shared ABI for every SSC
    // pipeline, while legacy shaders leave them unread.
    uint baseline_size;
    uint reset_refresh;
    uint reservoir_atlas_columns;
    uint temporal_identity;
} control;

#define SSC_TRACE_SINGLE 0u
#define SSC_TRACE_MULTI 1u
#define SSC_TRACE_ADAPTIVE 2u

#define SSC_SHADE_SINGLE 0u
#define SSC_SHADE_MULTI 1u
#define SSC_SHADE_ADAPTIVE 2u

#define SSC_REPROJECT_SINGLE_PASS 0u
#define SSC_REPROJECT_TWO_PASS 1u

#define SSC_INVALID_ID 0xFFFFFFFFu

#endif
