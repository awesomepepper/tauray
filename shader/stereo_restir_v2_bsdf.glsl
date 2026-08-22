#ifndef STEREO_RESTIR_V2_BSDF_GLSL
#define STEREO_RESTIR_V2_BSDF_GLSL

// Extended-path-space replay state. Shader globals are private to an
// invocation, so two pixels never share this state.
bool stereo_v2_force_lobe = false;
bool stereo_v2_accumulate_lobe_probability = false;
uint stereo_v2_replay_lobes = 0u;
uint stereo_v2_replay_lobe_index = 0u;
uint stereo_v2_replay_lobe_count = 0u;
float stereo_v2_target_lobe_probability = 1.0f;
float stereo_v2_last_lobe_probability = 1.0f;
bool stereo_v2_replay_valid = true;

void stereo_v2_begin_fixed_replay(
    uint packed_lobes,
    uint lobe_count,
    uint first_lobe,
    bool accumulate_probability
){
    stereo_v2_force_lobe = true;
    stereo_v2_accumulate_lobe_probability = accumulate_probability;
    stereo_v2_replay_lobes = packed_lobes;
    stereo_v2_replay_lobe_index = first_lobe;
    stereo_v2_replay_lobe_count = lobe_count;
    stereo_v2_target_lobe_probability = 1.0f;
    stereo_v2_replay_valid = true;
}

void stereo_v2_end_fixed_replay()
{
    stereo_v2_force_lobe = false;
    stereo_v2_accumulate_lobe_probability = false;
    // Callers capture the replay result before ending replay. Reset all
    // transient state here so a later legacy/ineligible shift in the same
    // invocation cannot inherit a failed fixed replay.
    stereo_v2_replay_lobes = 0u;
    stereo_v2_replay_lobe_index = 0u;
    stereo_v2_replay_lobe_count = 0u;
    stereo_v2_target_lobe_probability = 1.0f;
    stereo_v2_replay_valid = true;
}

bool stereo_v2_fixed_replay_consumed(uint expected_lobe_count)
{
    return stereo_v2_replay_valid &&
        stereo_v2_replay_lobe_index == expected_lobe_count;
}

float stereo_v2_lobe_probability(
    uint lobe,
    vec3 view_dir,
    sampled_material mat
){
    float max_albedo = max(mat.albedo.r, max(mat.albedo.g, mat.albedo.b));
    float specular_probability = mix(
        1.0f,
        fresnel_importance(view_dir.z, mat),
        (1.0f-mat.metallic) * max_albedo
    );
    float diffuse_cutoff = 1.0f - mat.transmittance;
    if(lobe == MATERIAL_LOBE_REFLECTION)
        return specular_probability;
    if(lobe == MATERIAL_LOBE_DIFFUSE)
        return (1.0f-specular_probability) * diffuse_cutoff;
    if(lobe == MATERIAL_LOBE_TRANSMISSION)
        return (1.0f-specular_probability) * (1.0f-diffuse_cutoff);
    return 0.0f;
}

// Stereo ReSTIR v2 deliberately starts with a conservative, symmetric
// surface support domain. Native rendering may still sample all events, but a
// fixed replay is only legal for opaque, sufficiently rough diffuse and
// reflection events.
bool stereo_v2_event_supported(
    uint lobe,
    sampled_material mat
){
    if(mat.transmittance > 0.0f || mat.roughness <= 0.05f)
        return false;
    if(lobe == MATERIAL_LOBE_DIFFUSE)
        return true;
    if(lobe == MATERIAL_LOBE_REFLECTION)
        return true;
    return false;
}

bool stereo_v2_nee_surface_supported(sampled_material mat)
{
    return mat.transmittance <= 0.0f && mat.roughness > 0.05f;
}

// v2 keeps the discrete lobe dimension separate from the conditional
// direction dimensions: u.z selects a lobe in canonical sampling, while u.xy
// samples the selected lobe. Fixed replay ignores u.z and reuses u.xy.
void stereo_v2_bsdf_sample_lobe_impl(
    vec4 uniform_random,
    vec3 view_dir,
    sampled_material mat,
    out vec3 out_dir,
    inout bsdf_lobes bsdf,
    bool eval_mis_pdf,
    out float pdf,
    out float mis_pdf,
    out uint lobe_index
){
    // GLSL `out` parameters are undefined on entry. Replay deliberately skips
    // the mixture PDF, but the common validity path still requires a defined
    // sentinel value.
    mis_pdf = 0.0f;
    if(!stereo_v2_force_lobe)
        stereo_v2_replay_valid = true;

    uint selected_lobe = MATERIAL_LOBE_ALL;
    if(stereo_v2_force_lobe)
    {
        if(stereo_v2_replay_lobe_index >= stereo_v2_replay_lobe_count ||
           stereo_v2_replay_lobe_index >= 16u)
        {
            out_dir = vec3(0);
            pdf = 0.0f;
            mis_pdf = 0.0f;
            lobe_index = MATERIAL_LOBE_ALL;
            stereo_v2_last_lobe_probability = 0.0f;
            stereo_v2_replay_valid = false;
            return;
        }
        selected_lobe = bitfieldExtract(
            stereo_v2_replay_lobes,
            int(stereo_v2_replay_lobe_index * 2u),
            2
        );
        stereo_v2_replay_lobe_index++;
    }
    else
    {
        float q_reflection = stereo_v2_lobe_probability(
            MATERIAL_LOBE_REFLECTION, view_dir, mat
        );
        float q_diffuse = stereo_v2_lobe_probability(
            MATERIAL_LOBE_DIFFUSE, view_dir, mat
        );
        float u_lobe = clamp(uniform_random.z, 0.0f, 0.99999994f);
        if(u_lobe < q_reflection)
            selected_lobe = MATERIAL_LOBE_REFLECTION;
        else if(u_lobe < q_reflection + q_diffuse)
            selected_lobe = MATERIAL_LOBE_DIFFUSE;
        else
            selected_lobe = MATERIAL_LOBE_TRANSMISSION;
    }

    float q_lobe = stereo_v2_lobe_probability(selected_lobe, view_dir, mat);
    stereo_v2_last_lobe_probability = q_lobe;
    if(stereo_v2_accumulate_lobe_probability)
        stereo_v2_target_lobe_probability *= q_lobe;

    if(stereo_v2_force_lobe && !stereo_v2_event_supported(selected_lobe, mat))
    {
        out_dir = vec3(0);
        pdf = 0.0f;
        mis_pdf = 0.0f;
        lobe_index = selected_lobe;
        stereo_v2_replay_valid = false;
        return;
    }

    // Transmission and true delta events remain valid Native samples but are
    // deliberately outside the first stereo-shift support domain.
    if(selected_lobe == MATERIAL_LOBE_TRANSMISSION || mat.roughness < 0.001f)
    {
        if(stereo_v2_force_lobe)
        {
            out_dir = vec3(0);
            pdf = 0.0f;
            mis_pdf = 0.0f;
            lobe_index = selected_lobe;
            stereo_v2_replay_valid = false;
            return;
        }
        if(eval_mis_pdf)
            ggx_bsdf_sample_lobe(
                uniform_random, view_dir, mat,
                out_dir, bsdf, pdf, mis_pdf, lobe_index
            );
        else
            ggx_bsdf_sample_replay_lobe(
                uniform_random, view_dir, mat,
                out_dir, bsdf, pdf, lobe_index
            );
        stereo_v2_last_lobe_probability = stereo_v2_lobe_probability(
            lobe_index, view_dir, mat
        );
        return;
    }

    if(q_lobe <= 0.0f || isnan(q_lobe) || isinf(q_lobe))
    {
        out_dir = vec3(0);
        pdf = 0.0f;
        mis_pdf = 0.0f;
        lobe_index = selected_lobe;
        stereo_v2_replay_valid = false;
        return;
    }

    if(selected_lobe == MATERIAL_LOBE_REFLECTION)
    {
        vec3 h = ggx_vndf_sample(
            view_dir, mat.roughness,
            uniform_random.x, uniform_random.y
        );
        out_dir = reflect(-view_dir, h);
    }
    else if(selected_lobe == MATERIAL_LOBE_DIFFUSE)
        out_dir = sample_cosine_hemisphere(uniform_random.xy);
    else
        out_dir = vec3(0);

    pdf = ggx_bsdf_lobe_pdf(
        selected_lobe, out_dir, view_dir, mat, bsdf
    );
    if(eval_mis_pdf)
    {
        bsdf_lobes all_lobes = bsdf_lobes(0,0,0,0);
        mis_pdf = ggx_bsdf_lobe_pdf(
            MATERIAL_LOBE_ALL, out_dir, view_dir, mat, all_lobes
        );
    }
    lobe_index = selected_lobe;

    bool finite_direction = !any(isnan(out_dir)) && !any(isinf(out_dir));
    bool finite_pdfs = !isnan(pdf) && !isinf(pdf) &&
        (!eval_mis_pdf || (!isnan(mis_pdf) && !isinf(mis_pdf)));
    if(!finite_direction || !finite_pdfs || pdf <= 0.0f || mis_pdf < 0.0f)
    {
        stereo_v2_replay_valid = false;
        if(stereo_v2_force_lobe)
        {
            out_dir = vec3(0);
            pdf = 0.0f;
            mis_pdf = 0.0f;
        }
    }
}

void stereo_v2_bsdf_sample_lobe(
    vec4 uniform_random,
    vec3 view_dir,
    sampled_material mat,
    out vec3 out_dir,
    inout bsdf_lobes bsdf,
    out float pdf,
    out float mis_pdf,
    out uint lobe_index
){
    stereo_v2_bsdf_sample_lobe_impl(
        uniform_random, view_dir, mat, out_dir, bsdf,
        true, pdf, mis_pdf, lobe_index
    );
}

void stereo_v2_bsdf_sample_replay_lobe(
    vec4 uniform_random,
    vec3 view_dir,
    sampled_material mat,
    out vec3 out_dir,
    inout bsdf_lobes bsdf,
    out float pdf,
    out uint lobe_index
){
    float unused_mis_pdf;
    stereo_v2_bsdf_sample_lobe_impl(
        uniform_random, view_dir, mat, out_dir, bsdf,
        false, pdf, unused_mis_pdf, lobe_index
    );
}

#endif
