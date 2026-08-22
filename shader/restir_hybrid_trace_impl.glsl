#extension GL_EXT_ray_tracing : require
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_control_flow_attributes : enable

// Keep the variable-length path replay in its own dispatch.  In particular,
// the canonical shift must finish before the candidate shift consumes the
// advanced RNG state; this preserves the single-dispatch estimator exactly.
layout(
    local_size_x = SELECTION_TILE_SIZE,
    local_size_y = SELECTION_TILE_SIZE,
    local_size_z = MAX_SPATIAL_SAMPLES
) in;

#define RAY_TRACING
#ifdef RESTIR_HYBRID_STEREO_V2
#include "stereo_restir_v2.glsl"
#else
#include "restir.glsl"
#endif

layout(push_constant) uniform push_constant_buffer
{
    restir_config config;
    uint sample_index;
    uint camera_index;
} pc;

layout(binding = 19, rgba32f) writeonly uniform image2DArray spatial_candidates;
// Trace stores the two directional shifted target/Jacobian pairs here.
// Resolve decodes them and overwrites the image with gather's final MIS layout.
layout(binding = 20, rgba32f) writeonly uniform image2DArray mis_data;
#ifdef DEMODULATE_OUTPUT
#ifdef RESTIR_HYBRID_STEREO_V2
layout(binding = 22, r32f) writeonly uniform image2DArray spatial_candidate_jacobian;
#else
layout(binding = 21, r32f) writeonly uniform image2DArray spatial_candidate_jacobian;
#endif
#endif
#ifdef RESTIR_HYBRID_STEREO_V2
layout(binding = 21, r32f) writeonly uniform image2DArray spatial_path_probability;
#endif

#ifdef RESTIR_HYBRID_STEREO_V2
#define HYBRID_VALID_SHIFT_JACOBIAN stereo_v2_valid_shift_jacobian
#include "stereo_restir_v2_core.glsl"
#else
#define HYBRID_VALID_SHIFT_JACOBIAN restir_valid_shift_jacobian
#include "restir_core.glsl"
#endif

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    bool in_bounds = all(lessThan(p, ivec2(pc.config.display_size)));
    if(!in_bounds)
        return;

    camera_data cam = camera.pairs[pc.camera_index].current;
    domain canonical_domain;
    bool canonical_miss = read_domain(cam, p, canonical_domain);
    bool is_active = !canonical_miss;
    const uint candidate_index = gl_LocalInvocationID.z;

    uint local_key = 0u;
    ivec2 local_s = p;
    int found = 0;
    uvec4 seed = uvec4(0u);
    float jacobian_canonical_to_candidate = 0.0f;
    float jacobian_candidate_to_canonical = 0.0f;
    float canonical_in_other_target_function_value = 0.0f;
    float candidate_in_canonical_target_function_value = 0.0f;
    vec4 candidate_color = vec4(0.0f, 0.0f, 0.0f, -1.0f);
    float shifted_base_path_jacobian = 0.0f;
#ifdef RESTIR_HYBRID_STEREO_V2
    float shifted_source_lobe_probability = 0.0f;
#endif
    bool candidate_available = false;
    bool canonical_shift_valid = false;
    bool candidate_shift_valid = false;

    if(is_active)
    {
        const float max_plane_dist = get_frustum_size(
            cam, canonical_domain.pos
        );
        if(!(max_plane_dist > 0.0f && max_plane_dist <= FLT_MAX))
            is_active = false;
        float inv_max_plane_dist =
            is_active ? 1.0f / max_plane_dist : 0.0f;

        seed = uvec4(p, pc.camera_index, pc.sample_index);
        pcg4d(seed);

        if(is_active)
        {
            mat3 flat_tbn = create_tangent_space(
                canonical_domain.flat_normal
            );
            spatial_candidate_sampler scs = init_spatial_candidate_sampler(
                cam, canonical_domain.pos, flat_tbn, max_plane_dist
            );
            bool canonical_reconnectibility =
                allow_initial_reconnection(canonical_domain.mat);

            [[unroll]] for(uint i = 0u; i < MAX_CANDIDATE_ATTEMPTS; ++i)
            {
                ivec2 s = spatial_candidate_pos(
                    p, ivec2(pc.config.display_size.xy), scs,
                    pc.camera_index, pc.sample_index, candidate_index, i
                );

                vec3 pos;
                bool miss = get_pos(s, cam, pos);
                bool invalid = found == 2 || miss;
                bool suboptimal = invalid || disocclusion_detect(
                    canonical_domain.flat_normal,
                    canonical_domain.pos,
                    pos,
                    inv_max_plane_dist
                ) < 0.99f;

                if(!invalid)
                {
                    bool candidate_reconnectibility =
                        allow_initial_reconnection(get_material(s));
                    if(candidate_reconnectibility !=
                       canonical_reconnectibility)
                        suboptimal = true;
                }

                int local_found = invalid ? 0 : (suboptimal ? 1 : 2);
                if(found < local_found)
                {
                    found = local_found;
                    local_key = i;
                    local_s = s;
                }
            }

            reservoir canonical_pixel = read_reservoir(
                p, pc.config.display_size
            );
            if(found != 0)
            {
                reservoir candidate = read_reservoir(
                    local_s, pc.config.display_size
                );
                domain candidate_domain;
                bool candidate_domain_miss = read_domain(
                    cam, local_s, candidate_domain
                );
                if(!candidate_domain_miss && candidate.confidence > 0.0f)
                {
                    candidate_available = true;
                    bool has_canonical_sample =
                        canonical_pixel.target_function_value > 0.0f &&
                        canonical_pixel.ucw > 0.0f;

                    {
                        vec3 canonical_in_other_value;
                        vec4 canonical_primary_bsdf;
                        bool canonical_shifted = shift_map(
                            seed.x, canonical_pixel.output_sample,
                            candidate_domain, true, false,
                            jacobian_canonical_to_candidate,
                            canonical_in_other_value,
                            canonical_primary_bsdf
                        );
                        canonical_in_other_target_function_value =
                            target_function(
                                canonical_primary_bsdf,
                                canonical_in_other_value
                            );
                        canonical_shift_valid = has_canonical_sample &&
                            canonical_shifted && HYBRID_VALID_SHIFT_JACOBIAN(
                                jacobian_canonical_to_candidate
                            ) &&
                            canonical_pixel.target_function_value <= FLT_MAX &&
                            canonical_in_other_target_function_value >= 0.0f &&
                            canonical_in_other_target_function_value <= FLT_MAX &&
                            canonical_pixel.ucw <= FLT_MAX;
                    }

                    {
                        vec3 candidate_in_canonical_value;
                        vec4 candidate_primary_bsdf;
                        bool candidate_shifted = shift_map(
                            seed.x, candidate.output_sample,
                            canonical_domain, true, true,
                            jacobian_candidate_to_canonical,
                            candidate_in_canonical_value,
                            candidate_primary_bsdf
                        );
                        candidate_in_canonical_target_function_value =
                            target_function(
                                candidate_primary_bsdf,
                                candidate_in_canonical_value
                            );
                        candidate_shift_valid = candidate_shifted &&
                            HYBRID_VALID_SHIFT_JACOBIAN(
                                jacobian_candidate_to_canonical
                            ) &&
                            candidate.target_function_value > 0.0f &&
                            candidate.target_function_value <= FLT_MAX &&
                            candidate_in_canonical_target_function_value >= 0.0f &&
                            candidate_in_canonical_target_function_value <= FLT_MAX &&
                            candidate.ucw > 0.0f && candidate.ucw <= FLT_MAX;
                        if(candidate_shift_valid)
                        {
                            candidate_color = output_color_function(
                                candidate_primary_bsdf,
                                candidate_in_canonical_value
                            );
                            shifted_base_path_jacobian =
                                candidate.output_sample.base_path_jacobian_part;
#ifdef RESTIR_HYBRID_STEREO_V2
                            shifted_source_lobe_probability =
                                candidate.output_sample.source_lobe_probability;
#endif
                        }
                    }
                }
            }
        }
    }

    if(is_active && candidate_available)
    {
#ifndef DEMODULATE_OUTPUT
        // Alpha is not consumed in full-radiance mode. Carry the exact
        // updated base-path Jacobian without allocating another image.
        candidate_color.a = shifted_base_path_jacobian;
#endif
        imageStore(
            spatial_candidates,
            ivec3(p, candidate_index),
            candidate_color
        );
        imageStore(
            mis_data,
            ivec3(p, candidate_index),
            vec4(
                // The four sign bits carry active, candidate-available and
                // the two-bit candidate-attempt key. The magnitudes remain
                // the exact FP32 values consumed by pairwise MIS.
                uintBitsToFloat(
                    floatBitsToUint(canonical_shift_valid ?
                        canonical_in_other_target_function_value : 0.0f) |
                    0x80000000u
                ),
                uintBitsToFloat(
                    floatBitsToUint(canonical_shift_valid ?
                        jacobian_canonical_to_candidate : 0.0f) |
                    0x80000000u
                ),
                uintBitsToFloat(
                    floatBitsToUint(candidate_shift_valid ?
                        candidate_in_canonical_target_function_value : 0.0f) |
                    ((local_key & 1u) != 0u ? 0x80000000u : 0u)
                ),
                uintBitsToFloat(
                    floatBitsToUint(candidate_shift_valid ?
                        jacobian_candidate_to_canonical : 0.0f) |
                    ((local_key & 2u) != 0u ? 0x80000000u : 0u)
                )
            )
        );
#ifdef DEMODULATE_OUTPUT
        imageStore(
            spatial_candidate_jacobian,
            ivec3(p, candidate_index),
            vec4(shifted_base_path_jacobian)
        );
#endif
#ifdef RESTIR_HYBRID_STEREO_V2
        imageStore(
            spatial_path_probability,
            ivec3(p, candidate_index),
            vec4(shifted_source_lobe_probability)
        );
#endif
    }
    else
    {
        imageStore(
            spatial_candidates,
            ivec3(p, candidate_index),
            vec4(0.0f, 0.0f, 0.0f, -1.0f)
        );
        // Negative zero in x marks an active surface with no usable
        // candidate. Positive zero marks an inactive/miss invocation.
        imageStore(
            mis_data, ivec3(p, candidate_index),
            vec4(is_active ? uintBitsToFloat(0x80000000u) : 0.0f, 0.0f, 0.0f, 0.0f)
        );
#ifdef DEMODULATE_OUTPUT
        imageStore(
            spatial_candidate_jacobian,
            ivec3(p, candidate_index), vec4(0.0f)
        );
#endif
#ifdef RESTIR_HYBRID_STEREO_V2
        imageStore(
            spatial_path_probability,
            ivec3(p, candidate_index),
            vec4(0.0f)
        );
#endif
    }
}

#undef HYBRID_VALID_SHIFT_JACOBIAN
