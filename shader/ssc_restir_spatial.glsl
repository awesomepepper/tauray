#include "ssc_restir_common.glsl"
#include "ssc_radiance_history.glsl"

// Spatial owns exactly one persistent destination per work item. Its old
// radiance is the reprojected history; Phase A only wrote the scratch parity.
vec4 ssc_previous_radiance(ivec3 coord)
{
    if(pc.history_valid == 0u || ssc_restir_slot_newly_visible(coord.xy, uint(coord.z)))
        return vec4(0.0f);
    return imageLoad(ssc_output_radiance, coord);
}

vec4 ssc_filtered_estimate(ivec3 coord, vec3 estimate, sampled_material mat)
{
#ifdef SSC_RESTIR_MATERIAL_FEEDBACK
    float min_alpha = ssc_material_min_alpha(mat.metallic, mat.transmittance, mat.roughness);
    return ssc_temporal_filter(ssc_previous_radiance(coord), estimate, min_alpha, 0.0f);
#else
    return vec4(estimate, 1.0f);
#endif
}

bool prepare_receiver(
    ivec2 receiver_pixel, uint receiver_slot, bool owns_output,
    out domain receiver_domain, out reservoir receiver_reservoir
){
    ivec3 receiver_cache_coordinate = ivec3(
        receiver_pixel, int(receiver_slot)
    );
    uint receiver_mask = imageLoad(
        ssc_cache_mask, receiver_pixel
    ).x;

    uvec4 receiver_hit = imageLoad(
        ssc_cache_first_hit, receiver_cache_coordinate
    );
#ifdef SSC_COMPUTE_SPATIAL
    receiver_reservoir = ssc_restir_read_input_at(
        ssc_work_coord(ssc_spatial_item())
    );
#else
    receiver_reservoir = ssc_restir_read_input_reservoir(receiver_pixel, receiver_slot);
#endif

    if(!ssc_restir_slot_visible(receiver_mask, receiver_slot))
    {
        if(!owns_output) return false;
        ssc_restir_write_output_reservoir(
            receiver_pixel, receiver_slot, receiver_reservoir
        );
        imageStore(
            ssc_output_radiance,
            receiver_cache_coordinate,
            imageLoad(ssc_input_radiance, receiver_cache_coordinate)
        );
        return false;
    }

    // Terminal samples have exact current radiance. Count their refreshes
    // for scheduling without filtering a changing light or environment.
    if(!ssc_restir_is_mesh(receiver_hit))
    {
        if(!owns_output) return false;
        ssc_restir_write_output_reservoir(receiver_pixel, receiver_slot, receiver_reservoir);
        vec4 terminal = imageLoad(ssc_input_radiance, receiver_cache_coordinate);
#ifdef SSC_RESTIR_MATERIAL_FEEDBACK
        vec4 previous = ssc_previous_radiance(receiver_cache_coordinate);
        if(ssc_valid_radiance(previous))
            terminal.a = previous.a + 1.0f;
#endif
        imageStore(ssc_output_radiance, receiver_cache_coordinate, terminal);
        return false;
    }

    camera_data current_camera =
        camera.pairs[pc.camera_index].current;
    if(!ssc_restir_read_domain(
        current_camera,
        receiver_pixel,
        receiver_hit,
        receiver_domain
    ))
    {
        if(!owns_output) return false;
        ssc_restir_write_output_reservoir(
            receiver_pixel,
            receiver_slot,
            receiver_reservoir
        );
        imageStore(
            ssc_output_radiance,
            receiver_cache_coordinate,
            imageLoad(ssc_input_radiance, receiver_cache_coordinate)
        );
        return false;
    }

    return true;
}

uint select_spatial_donor(
    ivec2 receiver_pixel, camera_data current_camera, domain receiver_domain,
    uint candidate_index, out ivec2 donor_pixel, out uvec4 hit, out domain donor_domain
){
    const uint baseline_count = uint(SSC_SPATIAL_SAMPLES - SSC_ADAPTIVE_SPATIAL_SAMPLES);
    float max_plane_distance = get_frustum_size(
        current_camera, receiver_domain.pos
    );
    mat3 flat_tangent_space = create_tangent_space(
        receiver_domain.flat_normal
    );
    spatial_candidate_sampler native_sampler =
        init_spatial_candidate_sampler(
            current_camera,
            receiver_domain.pos,
            flat_tangent_space,
            max_plane_distance
        );

    donor_pixel = receiver_pixel;
    bool selected_pixel = false;

    if(pc.spatial_mode == SSC_RESTIR_SPATIAL_RESTIR)
    {
        selected_pixel = ssc_restir_native_neighbor(
            receiver_pixel,
            current_camera,
            receiver_domain,
            native_sampler,
            candidate_index,
            donor_pixel
        );
    }
    else if(pc.spatial_mode ==
        SSC_RESTIR_SPATIAL_BASELINE_LATTICE)
    {
        donor_pixel = ssc_restir_lattice_neighbor(
            receiver_pixel, candidate_index
        );
        selected_pixel = ssc_restir_in_bounds(donor_pixel) &&
            donor_pixel != receiver_pixel;
    }
    else
    {
        if(candidate_index < baseline_count)
        {
            donor_pixel = ssc_restir_lattice_neighbor(
                receiver_pixel, candidate_index
            );
            selected_pixel = ssc_restir_in_bounds(donor_pixel) &&
                donor_pixel != receiver_pixel;
        }
        else
        {
            selected_pixel = ssc_restir_adaptive_neighbor(
                receiver_pixel,
                native_sampler,
                candidate_index,
                donor_pixel
            );
        }
    }

    if(!selected_pixel || donor_pixel == receiver_pixel)
        return SSC_RESTIR_INVALID_ID;

    return ssc_restir_best_updated_slot(
        donor_pixel, current_camera, receiver_domain, hit, donor_domain
    );
}

struct spatial_contribution
{
    float canonical_mis;
    vec3 value;
    float target;
    float estimator_weight;
    restir_sample sample_path;
};

spatial_contribution evaluate_donor(
    uint seed, domain receiver_domain, reservoir receiver_reservoir,
    domain donor_domain, reservoir donor_reservoir, float total_confidence
){
    spatial_contribution result;
    restir_sample receiver_in_donor_sample =
        receiver_reservoir.output_sample;
    float receiver_to_donor_jacobian = 0.0f;
    vec3 receiver_in_donor_value = vec3(0.0f);
    vec4 receiver_in_donor_bsdf = vec4(0.0f);
    bool receiver_shifted = shift_map(
        seed,
        receiver_in_donor_sample,
        donor_domain,
        true,
        false,
        receiver_to_donor_jacobian,
        receiver_in_donor_value,
        receiver_in_donor_bsdf
    );
    if(!receiver_shifted ||
       !ssc_restir_finite(receiver_to_donor_jacobian))
        receiver_to_donor_jacobian = 0.0f;
    float receiver_in_donor_target = receiver_shifted ?
        ssc_restir_nonnegative_finite(target_function(
            receiver_in_donor_bsdf,
            ssc_restir_finite_or_zero(receiver_in_donor_value)
        )) : 0.0f;

    float canonical_mis = mis_canonical(
        ssc_restir_nonnegative_finite(
            receiver_reservoir.confidence
        ),
        ssc_restir_nonnegative_finite(donor_reservoir.confidence),
        total_confidence,
        ssc_restir_nonnegative_finite(
            receiver_reservoir.target_function_value
        ),
        receiver_in_donor_target,
        ssc_restir_nonnegative_finite(
            receiver_to_donor_jacobian
        )
    );
    result.canonical_mis = ssc_restir_nonnegative_finite(canonical_mis);

    restir_sample shifted_donor_sample =
        donor_reservoir.output_sample;
    float donor_to_receiver_jacobian = 0.0f;
    vec3 donor_in_receiver_value = vec3(0.0f);
    vec4 donor_in_receiver_bsdf = vec4(0.0f);
    bool donor_shifted = shift_map(
        seed,
        shifted_donor_sample,
        receiver_domain,
        true,
        true,
        donor_to_receiver_jacobian,
        donor_in_receiver_value,
        donor_in_receiver_bsdf
    );
    if(!donor_shifted ||
       !ssc_restir_finite(donor_to_receiver_jacobian))
        donor_to_receiver_jacobian = 0.0f;
    donor_in_receiver_value = ssc_restir_finite_or_zero(
        donor_in_receiver_value
    );
    float donor_in_receiver_target = donor_shifted ?
        ssc_restir_nonnegative_finite(target_function(
            donor_in_receiver_bsdf,
            donor_in_receiver_value
        )) : 0.0f;

    float donor_mis = mis_noncanonical(
        ssc_restir_nonnegative_finite(
            receiver_reservoir.confidence
        ),
        ssc_restir_nonnegative_finite(donor_reservoir.confidence),
        total_confidence,
        ssc_restir_nonnegative_finite(
            donor_reservoir.target_function_value
        ),
        donor_in_receiver_target,
        ssc_restir_nonnegative_finite(
            donor_to_receiver_jacobian
        )
    );
    float estimator_weight = ssc_restir_nonnegative_finite(
        donor_mis * donor_to_receiver_jacobian *
        donor_reservoir.ucw
    );
    result.value = donor_in_receiver_value;
    result.target = donor_in_receiver_target;
    result.estimator_weight = estimator_weight;
    result.sample_path = shifted_donor_sample;
    return result;
}

void merge_donor(
    inout uint seed, spatial_contribution donor, float confidence,
    inout float canonical_mis_sum, inout vec3 estimator, inout reservoir output_reservoir
){
    canonical_mis_sum += donor.canonical_mis;
    estimator += donor.value * donor.estimator_weight;
    if(ssc_restir_update_reservoir(
        generate_single_uniform_random(seed), output_reservoir, donor.target, donor.estimator_weight * donor.target, confidence
    ))
        output_reservoir.output_sample = donor.sample_path;
}

uint spatial_seed(ivec2 receiver_pixel, uint receiver_slot)
{
    uvec4 seed = uvec4(
        uvec2(receiver_pixel),
        receiver_slot ^ (pc.camera_index * 0x9E3779B9u),
        pc.sample_index + pc.rng_seed + 0xA511E9B3u
    );
    pcg4d(seed);

    return seed.x;
}

void finish_spatial(
    ivec2 receiver_pixel, uint receiver_slot, domain receiver_domain, reservoir receiver_reservoir,
    uint seed, float total_confidence, float canonical_mis_sum, vec3 estimator, reservoir output_reservoir
){
    ivec3 receiver_cache_coordinate = ivec3(receiver_pixel, int(receiver_slot));
    vec3 receiver_selected_value = imageLoad(
        ssc_input_radiance, receiver_cache_coordinate
    ).rgb;
    receiver_selected_value = ssc_restir_finite_or_zero(
        receiver_selected_value
    );

    if(total_confidence <= 0.0f)
    {
        ssc_restir_write_output_reservoir(
            receiver_pixel,
            receiver_slot,
            output_reservoir
        );
        imageStore(
            ssc_output_radiance,
            receiver_cache_coordinate,
            ssc_filtered_estimate(receiver_cache_coordinate, estimator, receiver_domain.mat)
        );
        return;
    }

    canonical_mis_sum = ssc_restir_nonnegative_finite(
        canonical_mis_sum
    );
    float receiver_estimator_weight = ssc_restir_nonnegative_finite(
        canonical_mis_sum * receiver_reservoir.ucw
    );
    estimator += receiver_selected_value * receiver_estimator_weight;
    if(ssc_restir_update_reservoir(
        generate_single_uniform_random(seed),
        output_reservoir,
        receiver_reservoir.target_function_value,
        receiver_estimator_weight *
            receiver_reservoir.target_function_value,
        receiver_reservoir.confidence
    ))
        output_reservoir.output_sample =
            receiver_reservoir.output_sample;

    if(output_reservoir.target_function_value > 0.0f)
        output_reservoir.ucw = ssc_restir_nonnegative_finite(
            output_reservoir.sum_weight /
            output_reservoir.target_function_value
        );
    else
        output_reservoir.ucw = 0.0f;
    ssc_restir_sanitize_reservoir(output_reservoir);

    estimator = ssc_restir_finite_or_zero(estimator);
    ssc_restir_write_output_reservoir(
        receiver_pixel,
        receiver_slot,
        output_reservoir
    );
    imageStore(
        ssc_output_radiance,
        receiver_cache_coordinate,
        ssc_filtered_estimate(receiver_cache_coordinate, estimator, receiver_domain.mat)
    );
}
