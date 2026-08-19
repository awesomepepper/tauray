#ifndef STEREO_RESTIR_V2_GLSL
#define STEREO_RESTIR_V2_GLSL
#define USE_RAY_QUERIES
#extension GL_EXT_ray_query : enable

// This ReSTIR implementation follows the SIGGRAPH 2023 course "A Gentle
// Introduction to ReSTIR". I've tried to comment ReSTIR-specific math with
// names that correspond to what is used in the course notes.
//
// Also, I abbreviate "unbiased contribution weight" as UCW, so that's what that
// is.

#ifdef RESTIR_TEMPORAL
#define CALC_PREV_VERTEX_POS
#endif

#define SCENE_SET 1
#define SCENE_RASTER_SET 2
#define USE_EXPLICIT_GRADIENTS
#define CALC_TRIANGLE_CORNERS
#ifdef RAY_TRACING
#include "rt.glsl"
#else
#include "scene.glsl"
#endif
#include "scene_raster.glsl"

#if !defined(USE_RECONNECTION_SHIFT)
#define USE_PRIMARY_SAMPLE_SPACE
#endif

#define RESTIR_DI (MAX_BOUNCES == 1)

#if defined(USE_RANDOM_REPLAY_SHIFT)
#define RESTIR_HAS_RECONNECTION_DATA false
#else
#define RESTIR_HAS_RECONNECTION_DATA true
#endif

#if MAX_BOUNCES != 1 || !defined(USE_RECONNECTION_SHIFT)
#define RESTIR_HAS_SEEDS true
#else
#define RESTIR_HAS_SEEDS false
#endif

struct restir_config
{
    shadow_mapping_parameters sm_params;
    uvec2 display_size;
    float min_ray_dist;
    float max_ray_dist;
    //float regularization_gamma;
    float reconnection_scale;
    float max_confidence;

    float min_spatial_radius;
    float max_spatial_radius;
};

const uint NULL_INSTANCE_ID = 0xFFFFFFFF;
const uint POINT_LIGHT_INSTANCE_ID = 0xFFFFFFFF-1;
const uint DIRECTIONAL_LIGHT_INSTANCE_ID = 0xFFFFFFFF-2;
const uint ENVMAP_INSTANCE_ID = 0xFFFFFFFF-3;
// Both directional + envmap.
const uint MISS_INSTANCE_ID = 0xFFFFFFFF-4;
const uint UNCONNECTED_PATH_ID = MISS_INSTANCE_ID-1;

const uint STEREO_V2_ENDPOINT_INVALID = 0u;
const uint STEREO_V2_ENDPOINT_NEE = 1u;
const uint STEREO_V2_ENDPOINT_EMISSIVE = 2u;
const uint STEREO_V2_ENDPOINT_ENVIRONMENT = 3u;

const uint STEREO_V2_PATH_ELIGIBLE = 1u << 0;
const uint STEREO_V2_PATH_TRANSMISSION = 1u << 1;
const uint STEREO_V2_PATH_NEAR_DELTA = 1u << 2;
const uint STEREO_V2_PATH_MEDIUM = 1u << 3;
const uint STEREO_V2_PATH_OVERFLOW = 1u << 4;
const uint STEREO_V2_PATH_INVALID_TECHNIQUE = 1u << 5;
const uint STEREO_V2_PATH_RECORD_VERSION = 1u;

struct reconnection_vertex
{
    // Either triangle mesh index or type tag (see above INSTANCE_ID constants)
    uint instance_id; // Δ
    // e.g. triangle index, point light index etc.
    uint primitive_id; // Δ
    // e.g. barycentric coords
    vec2 hit_info; // λ_1, λ_2
    vec3 radiance_estimate; // L, emission if terminal
    vec3 incident_direction; // Direction of incoming radiance, ignored if terminal
};

struct restir_sample
{
    reconnection_vertex vertex; // ReVertex
    uint head_rng_seed; // Used to replay path up to reconnection vertex
    uint tail_rng_seed; // Used to replay path after reconnection vertex
    uint head_lobe; // Sampled lobe at last vertex before reconnection
    uint tail_lobe; // Sampled lobe at first vertex after reconnection
    uint head_length; // Number of vertices before reconnection
    uint tail_length; // Number of vertices after reconnection
    bool nee_terminal; // true if terminal vertex is NEE.
    float base_path_jacobian_part; // J
    float tail_nee_pdf;

    // Stereo ReSTIR v2 extended path-space record. The record is stored in a
    // separate reservoir sidecar texture, but lives in the sample in shaders
    // so ordinary reservoir selection automatically propagates it.
    uint packed_lobes;
    uint bsdf_lobe_count;
    uint reconnect_index;
    uint endpoint_technique;
    uint support_flags;
    float source_lobe_probability;
    uint path_signature;
};

struct reservoir
{
    restir_sample output_sample; // Y
    float ucw; // W_Y
    float target_function_value;
    float sum_weight; // w_sum
    float confidence; // c
};

void init_restir_sample(out restir_sample s, uint path_seed)
{
    s.vertex.instance_id = UNCONNECTED_PATH_ID;
    s.vertex.primitive_id = 0;
    s.vertex.hit_info = vec2(0);
    s.vertex.radiance_estimate = vec3(0);
    s.vertex.incident_direction = vec3(0);
    s.head_rng_seed = path_seed;
    s.tail_rng_seed = path_seed;
    s.head_lobe = 0;
    s.tail_lobe = 0;
    s.head_length = 0;
    s.tail_length = 0;
    s.nee_terminal = false;
    s.base_path_jacobian_part = 1.0f;
    s.tail_nee_pdf = 0;
    s.packed_lobes = 0u;
    s.bsdf_lobe_count = 0u;
    s.reconnect_index = 31u;
    s.endpoint_technique = STEREO_V2_ENDPOINT_INVALID;
    s.support_flags = STEREO_V2_PATH_ELIGIBLE;
    s.source_lobe_probability = 1.0f;
    s.path_signature = 0u;
}

void init_reservoir(out reservoir r)
{
    // The initial output value is a null sample.
    // output_sample is invalid if the UCW is negative!
    r.ucw = -1.0f;
    r.target_function_value = 0;
    init_restir_sample(r.output_sample, 0);
    r.output_sample.vertex.instance_id = NULL_INSTANCE_ID;
    r.sum_weight = 0.0f;
    r.confidence = 0;
}

// Collapse a complete scalar producer result to the finite, non-negative
// reservoir domain. Trusted factors need no repeated checks, but their product
// can still overflow FP32.
float sanitize_reservoir_weight(float value)
{
    return value >= 0.0f && value <= FLT_MAX ? value : 0.0f;
}

// Fast path for canonical candidates that were sanitized at construction and
// reservoirs created by init_reservoir(). Direct callers produce rand with
// generate_single_uniform_random() in [0, 1); the generic wrapper below
// establishes the closed unit interval. Finite weights may still overflow, so
// the saturated accumulation path remains part of this core operation.
bool update_reservoir_trusted(
    float rand,
    inout reservoir r,
    float target_function_value, // p^
    float resampling_weight,// w_i
    float confidence // c
){
    float old_sum = r.sum_weight;
    float new_sum = old_sum + resampling_weight;
    bool select_sample = false;
    if(isinf(new_sum))
    {
        float scale = max(old_sum, resampling_weight);
        float normalized_old = old_sum / scale;
        float normalized_weight = resampling_weight / scale;
        select_sample = rand *
            (normalized_old + normalized_weight) < normalized_weight;
        r.sum_weight = 3.402823466e+38f;
    }
    else
    {
        r.sum_weight = new_sum;
        select_sample = rand * r.sum_weight <
            resampling_weight;
    }

    r.confidence = min(r.confidence + confidence, 3.402823466e+38f);
    if(select_sample)
    {
        r.target_function_value = target_function_value;
        return true;
    }
    return false;
}

bool update_reservoir(
    float rand,
    inout reservoir r,
    float target_function_value, // p^
    float resampling_weight,// w_i
    float confidence // c
){
    // Reused reservoirs and candidates loaded from images are untrusted at
    // this boundary and retain the complete defensive validation.
    if(isnan(target_function_value) || isinf(target_function_value) ||
       target_function_value < 0.0f)
        target_function_value = 0.0f;
    if(isnan(resampling_weight) || isinf(resampling_weight) ||
       resampling_weight < 0.0f)
        resampling_weight = 0.0f;
    if(isnan(confidence) || isinf(confidence) || confidence < 0.0f)
        confidence = 0.0f;
    if(isnan(r.sum_weight) || isinf(r.sum_weight) || r.sum_weight < 0.0f)
        r.sum_weight = 0.0f;
    if(isnan(r.confidence) || isinf(r.confidence) || r.confidence < 0.0f)
        r.confidence = 0.0f;

    // The generic trust-boundary entry point does not require an RNG producer.
    // Establish the trusted helper's finite unit-interval precondition here.
    rand = clamp(rand, 0.0f, 1.0f);
    return update_reservoir_trusted(
        rand, r, target_function_value, resampling_weight, confidence
    );
}

// This is the function our ReSTIR is optimizing. You could change it to
// something else if you wanted to, but improvements are probably limited to
// better approximations of luminance. Maybe you could take nonlinear
// tonemapping into account?
float target_function(vec4 primary_bsdf, vec3 radiance)
{
    vec3 value = radiance;
#ifdef DEMODULATE_OUTPUT
    value *= primary_bsdf.rgb;
#endif
    return rgb_to_luminance(value);
}

// Output color can be derived differently from the target function, which is
// the case for demodulated output.
vec4 output_color_function(vec4 primary_bsdf, vec3 radiance)
{
#ifdef DEMODULATE_OUTPUT
    return vec4(primary_bsdf.rgb * radiance, primary_bsdf.a);
    //return vec4(radiance, primary_bsdf.a);
#else
    return vec4(radiance, 0);
#endif
}

struct intersection_info
{
    vertex_data vd;
    sampled_material mat;
    // Light sources are separated due to sampling concerns. This is needed for
    // implementing next event estimation.
    vec3 light;

    // These PDFs are used for MIS. The local PDF is separated from envmap_pdf
    // only because the final PDF calculation is done outside of the intersection
    // function and directional + envmap combo need some more complicated weighting.
    float local_pdf; // PDF of a tri, point or directional light on its own
    float envmap_pdf; // PDF of an envmap
};

#define MAX_CANDIDATE_ATTEMPTS 4

#endif
