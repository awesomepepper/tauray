#ifndef SSC_RADIANCE_HISTORY_GLSL
#define SSC_RADIANCE_HISTORY_GLSL

float ssc_material_min_alpha(float metallic, float transmittance, float roughness)
{
    if(metallic > 1e-3f || transmittance > 1e-3f || roughness < 0.999f)
        return mix(0.5f, 0.1f, clamp(roughness, 0.0f, 1.0f));
    return 0.0f;
}

bool ssc_valid_radiance(vec4 value)
{
    return value.a > 0.0f &&
        !any(isnan(value)) && !any(isinf(value));
}

vec4 ssc_temporal_filter(
    vec4 old_value,
    vec3 new_color,
    float material_min_alpha,
    float max_sample_history
)
{
    if(!ssc_valid_radiance(old_value) ||
       max_sample_history == 1.0f)
        return vec4(new_color, 1.0f);

    float history_min_alpha = max_sample_history > 0.0f ?
        1.0f / max_sample_history : 0.0f;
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

#endif
