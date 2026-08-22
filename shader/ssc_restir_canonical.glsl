#ifndef SSC_RESTIR_CANONICAL_GLSL
#define SSC_RESTIR_CANONICAL_GLSL

// Slot-local adaptation of restir_canonical.comp. It deliberately omits all
// screen-G-buffer I/O; the primary domain is reconstructed from SSC FirstHit.

void ssc_restir_sample_path_nee_leaf(
    inout uint path_seed,
    inout uint ris_seed,
    restir_sample candidate,
    vec3 total_throughput,
    vec3 tail_throughput,
    float path_pdf,
    bool head_allows_reconnection,
    domain src,
    inout vec4 out_value,
    inout vec4 primary_bsdf,
    inout reservoir r
){
    ray_cone_apply_roughness(src.mat.roughness, src.rc);
    vec3 candidate_dir = vec3(0.0f);
    vec3 candidate_normal = vec3(0.0f);
    float candidate_dist = 0.0f;
    float nee_pdf = 0.0f;
    uvec4 random_bits = pcg1to4(path_seed);
    reconnection_vertex vertex;
    bool extremity = generate_nee_vertex(
        random_bits,
        src,
        vertex,
        candidate_normal,
        candidate_dir,
        candidate_dist,
        nee_pdf
    );

    if(candidate.head_length + candidate.tail_length == 0u &&
       ssc_restir_finite(candidate_dist) && candidate_dist > 0.0f)
        bias_ray(src.pos, candidate_dir, candidate_dist, src);

    if(vertex.instance_id == NULL_INSTANCE_ID ||
       !ssc_restir_finite(nee_pdf) || nee_pdf <= 0.0f)
    {
        r.confidence = min(
            r.confidence + 1.0f,
            min(pc.config.max_confidence, 32767.0f)
        );
        return;
    }

    random_bits.w += 7u;
    bsdf_lobes lobes = bsdf_lobes(0, 0, 0, 0);
    vec3 tangent_direction = candidate_dir * src.tbn;
    float bsdf_pdf = ggx_bsdf_pdf(
        tangent_direction, src.tview, src.mat, lobes
    );
    bsdf_pdf = ssc_restir_nonnegative_finite(bsdf_pdf);
    if(extremity)
        bsdf_pdf = 0.0f;

    vec3 throughput = get_bounce_throughput(
        candidate.head_length + candidate.tail_length,
        src,
        candidate_dir,
        lobes,
        primary_bsdf
    );
#ifdef USE_PRIMARY_SAMPLE_SPACE
    throughput /= nee_pdf;
#endif
    throughput *= test_visibility(
        random_bits.w,
        src.pos,
        candidate_dir,
        candidate_dist,
        src.flat_normal
    );

    total_throughput *= throughput;
    if(candidate.tail_length > 1u)
        tail_throughput *= throughput;

    if(candidate.vertex.instance_id == UNCONNECTED_PATH_ID &&
       allow_reconnection(
           candidate_dist, src.mat, false, head_allows_reconnection
       ))
    {
        candidate.vertex = vertex;
        candidate.base_path_jacobian_part =
            reconnection_shift_half_jacobian(
                candidate_dir, candidate_dist, candidate_normal
            );
#ifdef USE_PRIMARY_SAMPLE_SPACE
        candidate.base_path_jacobian_part *= nee_pdf;
#endif
        candidate.head_lobe = MATERIAL_LOBE_ALL;
    }

    if(candidate.vertex.instance_id != UNCONNECTED_PATH_ID &&
       candidate.tail_length == 1u)
    {
        candidate.vertex.incident_direction = candidate_dir;
#ifdef USE_PRIMARY_SAMPLE_SPACE
        candidate.base_path_jacobian_part *= nee_pdf;
#endif
        candidate.tail_lobe = MATERIAL_LOBE_ALL;
        candidate.tail_nee_pdf = nee_pdf;
    }

    candidate.vertex.radiance_estimate =
        tail_throughput * vertex.radiance_estimate;
    candidate.nee_terminal = true;

    vec3 value = total_throughput * vertex.radiance_estimate;
    value = ssc_restir_finite_or_zero(value);
    float target_value = ssc_restir_nonnegative_finite(
        target_function(primary_bsdf, value)
    );
    float denominator = float(CANONICAL_SAMPLES) *
        (bsdf_pdf + nee_pdf);
    float mis_weight = denominator > 0.0f ? nee_pdf / denominator : 0.0f;
#ifdef USE_PRIMARY_SAMPLE_SPACE
    float ucw = 1.0f;
#else
    float ucw = path_pdf > 0.0f ? 1.0f / (path_pdf * nee_pdf) : 0.0f;
#endif
    float resampling_weight = mis_weight * target_value * ucw;

    if(ssc_restir_update_reservoir(
        generate_single_uniform_random(ris_seed),
        r,
        target_value,
        resampling_weight,
        1.0f
    ))
    {
        r.output_sample = candidate;
        out_value = output_color_function(primary_bsdf, value);
    }
}

bool ssc_restir_sample_path_bsdf_bounce(
    inout uint path_seed,
    inout uint ris_seed,
    inout restir_sample candidate,
    inout vec3 total_throughput,
    inout vec3 tail_throughput,
    inout float path_pdf,
    inout bool head_allows_reconnection,
    inout float regularization,
    domain src,
    out domain dst,
    inout vec4 out_value,
    inout vec4 primary_bsdf,
    inout reservoir r
){
    uvec4 random_bits = pcg1to4(path_seed);
    vec4 random_value = vec4(random_bits) * INV_UINT32_MAX;
    vec3 tangent_direction = vec3(0.0f, 0.0f, 1.0f);
    uint sampled_lobe = 0u;
    bsdf_lobes lobes = bsdf_lobes(0, 0, 0, 0);
    float bsdf_pdf = 0.0f;
    float bsdf_mis_pdf = 0.0f;
    ggx_bsdf_sample_lobe(
        random_value,
        src.tview,
        src.mat,
        tangent_direction,
        lobes,
        bsdf_pdf,
        bsdf_mis_pdf,
        sampled_lobe
    );
    vec3 direction = src.tbn * tangent_direction;

    if(candidate.head_length + candidate.tail_length == 0u)
        bias_ray_origin(
            src.pos,
            sampled_lobe == MATERIAL_LOBE_TRANSMISSION,
            src
        );

    bsdf_pdf = ssc_restir_nonnegative_finite(bsdf_pdf);
    bsdf_mis_pdf = ssc_restir_nonnegative_finite(bsdf_mis_pdf);
    update_regularization(bsdf_pdf, regularization);
    ray_cone_apply_roughness(
        sampled_lobe == MATERIAL_LOBE_DIFFUSE ?
            1.0f : src.mat.roughness,
        src.rc
    );

    vec3 throughput = get_bounce_throughput(
        candidate.head_length + candidate.tail_length,
        src,
        direction,
        lobes,
        primary_bsdf
    );

    float nee_pdf = 0.0f;
    reconnection_vertex vertex;
    bool bounces = generate_bsdf_vertex(
        random_bits,
        direction,
        false,
        src,
        candidate.head_length + candidate.tail_length,
        regularization,
        dst,
        vertex,
        nee_pdf
    );
    nee_pdf = ssc_restir_nonnegative_finite(nee_pdf);

    // Delta/extremity paths have their BSDF PDF already represented by the
    // sampled contribution and cannot be generated by NEE.
    if(bsdf_pdf == 0.0f)
    {
        nee_pdf = 0.0f;
        bsdf_pdf = 1.0f;
    }
    path_pdf *= bsdf_pdf;

#ifdef USE_PRIMARY_SAMPLE_SPACE
    throughput /= bsdf_pdf;
#endif
    total_throughput *= throughput;
    if(candidate.tail_length > 1u)
        tail_throughput *= throughput;

    float segment_distance = distance(src.pos, dst.pos);
    if(candidate.vertex.instance_id == UNCONNECTED_PATH_ID &&
       ssc_restir_finite(segment_distance) &&
       allow_reconnection(
           segment_distance,
           dst.mat,
           bounces,
           head_allows_reconnection
       ))
    {
        candidate.vertex = vertex;
        candidate.base_path_jacobian_part =
            reconnection_shift_half_jacobian(
                normalize(dst.pos - src.pos),
                segment_distance,
                dst.flat_normal
            );
#ifdef USE_PRIMARY_SAMPLE_SPACE
        candidate.base_path_jacobian_part *= bsdf_pdf;
#endif
        candidate.head_lobe = sampled_lobe;
    }

    if(candidate.vertex.instance_id != UNCONNECTED_PATH_ID &&
       candidate.tail_length == 1u)
    {
        candidate.vertex.incident_direction = dst.view;
#ifdef USE_PRIMARY_SAMPLE_SPACE
        candidate.base_path_jacobian_part *= bsdf_pdf;
#endif
        candidate.tail_lobe = sampled_lobe;
        candidate.tail_nee_pdf = 0.0f;
    }

    candidate.vertex.radiance_estimate =
        tail_throughput * vertex.radiance_estimate;
    candidate.nee_terminal = false;

    vec3 value = ssc_restir_finite_or_zero(
        total_throughput * vertex.radiance_estimate
    );
    float target_value = ssc_restir_nonnegative_finite(
        target_function(primary_bsdf, value)
    );
    float denominator = float(CANONICAL_SAMPLES) *
        (bsdf_mis_pdf + nee_pdf);
    float mis_weight = denominator > 0.0f ?
        bsdf_mis_pdf / denominator : 0.0f;
#ifdef USE_PRIMARY_SAMPLE_SPACE
    float ucw = 1.0f;
#else
    float ucw = path_pdf > 0.0f ? 1.0f / path_pdf : 0.0f;
#endif
    float resampling_weight = mis_weight * target_value * ucw;

    if(ssc_restir_update_reservoir(
        generate_single_uniform_random(ris_seed),
        r,
        target_value,
        resampling_weight,
        1.0f
    ))
    {
        r.output_sample = candidate;
        out_value = output_color_function(primary_bsdf, value);
    }
    return bounces;
}

void ssc_restir_sample_path(
    inout uint path_seed,
    inout uint ris_seed,
    domain primary,
    inout vec4 out_value,
    inout reservoir r
){
    domain src = primary;
    restir_sample base_sample;
    init_restir_sample(base_sample, path_seed);

    vec3 total_throughput = vec3(1.0f);
    vec3 tail_throughput = vec3(1.0f);
    float path_pdf = 1.0f;
    bool head_allows_reconnection = allow_initial_reconnection(src.mat);
    vec4 primary_bsdf = vec4(1.0f);
    float regularization = 1.0f;

    for(int bounce = 0; bounce < max(MAX_BOUNCES, 1); ++bounce)
    {
#if defined(NEE_SAMPLE_POINT_LIGHTS) || \
    defined(NEE_SAMPLE_EMISSIVE_TRIANGLES) || \
    defined(NEE_SAMPLE_DIRECTIONAL_LIGHTS) || \
    defined(NEE_SAMPLE_ENVMAP)
        ssc_restir_sample_path_nee_leaf(
            path_seed,
            ris_seed,
            base_sample,
            total_throughput,
            tail_throughput,
            path_pdf,
            head_allows_reconnection,
            src,
            out_value,
            primary_bsdf,
            r
        );
#endif

        domain dst;
        if(!ssc_restir_sample_path_bsdf_bounce(
            path_seed,
            ris_seed,
            base_sample,
            total_throughput,
            tail_throughput,
            path_pdf,
            head_allows_reconnection,
            regularization,
            src,
            dst,
            out_value,
            primary_bsdf,
            r
        ))
            break;

        src = dst;
        if(base_sample.vertex.instance_id == UNCONNECTED_PATH_ID)
            base_sample.head_length++;
        else
        {
            base_sample.tail_length++;
            if(base_sample.tail_length == 1u)
                base_sample.tail_rng_seed = path_seed;
        }
    }
}

void ssc_restir_generate_canonical(
    inout uvec4 seed,
    domain primary,
    out reservoir r,
    out vec4 selected_value
){
    init_reservoir(r);
    selected_value = vec4(0.0f);

    if(RESTIR_DI)
    {
        bool reconnectible = allow_initial_reconnection(primary.mat);
        for(int i = 0; i < CANONICAL_SAMPLES; ++i)
        {
            restir_sample base_sample;
            init_restir_sample(base_sample, seed.x);
            vec3 total_throughput = vec3(1.0f);
            vec3 tail_throughput = vec3(1.0f);
            float path_pdf = 1.0f;
            bool local_reconnectible = reconnectible;
            domain dst;
            vec4 primary_bsdf = vec4(1.0f);
            float regularization = 1.0f;
            ssc_restir_sample_path_bsdf_bounce(
                seed.x,
                seed.y,
                base_sample,
                total_throughput,
                tail_throughput,
                path_pdf,
                local_reconnectible,
                regularization,
                primary,
                dst,
                selected_value,
                primary_bsdf,
                r
            );
        }

        for(int i = 0; i < CANONICAL_SAMPLES; ++i)
        {
            restir_sample base_sample;
            init_restir_sample(base_sample, seed.x);
            vec4 primary_bsdf = vec4(1.0f);
            bool local_reconnectible = reconnectible;
            ssc_restir_sample_path_nee_leaf(
                seed.x,
                seed.y,
                base_sample,
                vec3(1.0f),
                vec3(1.0f),
                1.0f,
                local_reconnectible,
                primary,
                selected_value,
                primary_bsdf,
                r
            );
        }
    }
    else
    {
        for(int i = 0; i < CANONICAL_SAMPLES; ++i)
            ssc_restir_sample_path(
                seed.x, seed.y, primary, selected_value, r
            );
    }

    r.confidence = min(
        float(CANONICAL_SAMPLES),
        min(pc.config.max_confidence, 32767.0f)
    );
    if(r.target_function_value > 0.0f)
        r.ucw = ssc_restir_nonnegative_finite(
            r.sum_weight / r.target_function_value
        );
    else
        r.ucw = 0.0f;
    selected_value.rgb = ssc_restir_finite_or_zero(selected_value.rgb);
    selected_value.a = 0.0f;
    ssc_restir_sanitize_reservoir(r);
}

#endif
