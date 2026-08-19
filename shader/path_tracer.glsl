#ifndef PATH_TRACER_GLSL
#define PATH_TRACER_GLSL

#ifdef USE_SCREEN_MOTION_TARGET
#define CALC_PREV_VERTEX_POS
#endif

#include "rt.glsl"
#include "sampling.glsl"

#ifdef CALC_PREV_VERTEX_POS
#include "temporal_tables.glsl"
#endif

struct pt_vertex_data
{
    vec3 pos;
#ifdef CALC_PREV_VERTEX_POS
    vec3 prev_pos;
#endif
    vec3 hard_normal;
    vec3 smooth_normal;
    vec3 mapped_normal;
    int instance_id;
};

struct intersection_pdf
{
    float point_light_pdf;
    float directional_light_pdf;
    float tri_light_pdf;
    float envmap_pdf;
};

bool pt_finite(float value)
{
    return !isnan(value) && !isinf(value);
}

bool pt_finite(vec3 value)
{
    return !any(isnan(value)) && !any(isinf(value));
}

#include "ggx.glsl"

#include "rt_common_payload.glsl"

float shadow_ray(vec3 pos, float min_dist, vec3 dir, float max_dist)
{
    float dir_length2 = dot(dir, dir);
    if(!pt_finite(pos) || !pt_finite(dir) ||
       !pt_finite(dir_length2) || dir_length2 <= 1e-20f ||
       !pt_finite(min_dist) || min_dist < 0.0f ||
       !pt_finite(max_dist) || max_dist < 0.0f)
        return 0.0f;
    // There is no room for an independent blocker between the endpoint
    // offsets. More importantly, issuing such a ray would violate tMin <=
    // tMax and has undefined traversal behavior.
    if(max_dist <= min_dist)
        return 1.0f;

    shadow_visibility = 1.0f;
    traceRayEXT(
        tlas,
        gl_RayFlagsTerminateOnFirstHitEXT,
        0x02^0xFF, // Exclude lights from shadow rays
        1,
        0,
        1,
        pos,
        min_dist,
        dir,
        max_dist,
        1
    );
    return shadow_visibility;
}

float bsdf_mis_pdf(
    intersection_pdf nee_pdf,
    float bsdf_pdf
){
    if(!pt_finite(bsdf_pdf) || bsdf_pdf < 0.0f)
        return 1.0f / 0.0f;
    if(bsdf_pdf == 0.0f) return 1.0f;

    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);

    float directional_pdf = pt_finite(nee_pdf.directional_light_pdf) &&
        nee_pdf.directional_light_pdf > 0.0f ?
        nee_pdf.directional_light_pdf : 0.0f;
    float triangle_pdf = pt_finite(nee_pdf.tri_light_pdf) &&
        nee_pdf.tri_light_pdf > 0.0f ? nee_pdf.tri_light_pdf : 0.0f;
    float environment_pdf = pt_finite(nee_pdf.envmap_pdf) &&
        nee_pdf.envmap_pdf > 0.0f ? nee_pdf.envmap_pdf : 0.0f;
    float point_pdf = pt_finite(nee_pdf.point_light_pdf) &&
        nee_pdf.point_light_pdf > 0.0f ? nee_pdf.point_light_pdf : 0.0f;
    float avg_nee_pdf =
        directional_pdf * dir_prob / max(scene_metadata.directional_light_count, 1) +
        triangle_pdf * triangle_prob / max(scene_metadata.tri_light_count, 1) +
        environment_pdf * envmap_prob +
        point_pdf * point_prob / max(scene_metadata.point_light_count, 1);
    if(!pt_finite(avg_nee_pdf) || avg_nee_pdf < 0.0f)
        avg_nee_pdf = 0.0f;

#ifdef MIS_POWER_HEURISTIC
    float result = (avg_nee_pdf * avg_nee_pdf + bsdf_pdf * bsdf_pdf) /
        bsdf_pdf;
    return pt_finite(result) && result > 0.0f ? result : 1.0f / 0.0f;
#elif defined(MIS_BALANCE_HEURISTIC)
    float result = avg_nee_pdf + bsdf_pdf;
    return pt_finite(result) && result > 0.0f ? result : 1.0f / 0.0f;
#else
    return avg_nee_pdf > 0 ? 1.0f / 0.0f : bsdf_pdf;
#endif
}

float nee_mis_pdf(float nee_pdf, float bsdf_pdf)
{
    if(!pt_finite(nee_pdf)) return 1.0f / 0.0f;
    if(nee_pdf < 0.0f) return -nee_pdf;
    if(nee_pdf == 0.0f) return 1.0f / 0.0f;
    if(!pt_finite(bsdf_pdf) || bsdf_pdf < 0.0f) bsdf_pdf = 0.0f;

#ifdef MIS_POWER_HEURISTIC
    float result = (nee_pdf * nee_pdf + bsdf_pdf * bsdf_pdf) / nee_pdf;
    return pt_finite(result) && result > 0.0f ? result : 1.0f / 0.0f;
#elif defined(MIS_BALANCE_HEURISTIC)
    float result = nee_pdf + bsdf_pdf;
    return pt_finite(result) && result > 0.0f ? result : 1.0f / 0.0f;
#else
    return nee_pdf;
#endif
}

bool get_intersection_info(
    vec3 origin,
    vec3 view,
    out pt_vertex_data v,
    out intersection_pdf nee_pdf,
    out sampled_material mat,
    out vec3 light
){
    nee_pdf.point_light_pdf = 0;
    nee_pdf.directional_light_pdf = 0;
    nee_pdf.tri_light_pdf = 0;
    nee_pdf.envmap_pdf = 0;
    // Terminal point-light/background hits still become the first-hit
    // G-buffer record. Initialize every field they do not overwrite so the
    // material and normal attachments never receive undefined values.
    mat.albedo = vec4(0);
    mat.metallic = 0.0f;
    mat.roughness = 1.0f;
    mat.emission = vec3(0);
    mat.transmittance = 0.0f;
    mat.ior_in = 1.0f;
    mat.ior_out = 1.0f;
    mat.f0 = 0.0f;
    mat.flags = 0u;
    mat.shadow_terminator_mul = 1.0f;
    v.pos = vec3(0);
#ifdef CALC_PREV_VERTEX_POS
    v.prev_pos = vec3(0);
#endif
    v.hard_normal = vec3(0);
    v.smooth_normal = vec3(0);
    v.mapped_normal = vec3(0);
    v.instance_id = -1;
    light = vec3(0);

    if(payload.instance_id >= 0)
    {
        float pdf = 0.0f;
        vertex_data vd = get_interpolated_vertex(
            view, payload.barycentrics,
            payload.instance_id,
            payload.primitive_id
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
            , origin, pdf
#endif
        );
        mat = sample_material(payload.instance_id, vd);
        mat.albedo.a = 1.0; // Alpha blending was handled by the any-hit shader!
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
        nee_pdf.tri_light_pdf = pdf == 0.0f ? 0.0f : pdf;
        light = mat.emission;
        mat.emission = vec3(0);
#else
        light = vec3(0);
#endif
        v.pos = vd.pos;
#ifdef CALC_PREV_VERTEX_POS
        v.prev_pos = vd.prev_pos;
#endif
        v.hard_normal = vd.hard_normal;
        v.smooth_normal = vd.smooth_normal;
        v.mapped_normal = vd.mapped_normal;
        v.instance_id = vd.instance_id;
        return true;
    }
    else if(payload.primitive_id >= 0)
    {
        point_light pl = point_lights.lights[payload.primitive_id];
        float radius2 = pl.radius * pl.radius;
        vec3 color = vec3(0.0f);
        if(pt_finite(pl.radius) && pt_finite(radius2) && radius2 > 0.0f)
        {
            color = get_spotlight_intensity(pl, view) * pl.color /
                (radius2 * M_PI);
            if(!pt_finite(color)) color = vec3(0.0f);
        }
#ifdef NEE_SAMPLE_POINT_LIGHTS
        mat.emission = vec3(0);
        light = color;
        nee_pdf.point_light_pdf = sample_point_light_pdf(pl, origin);
#else
        light = vec3(0);
        mat.emission = color;
#endif

        v.pos = origin + payload.barycentrics.x * view;
#ifdef CALC_PREV_VERTEX_POS
        // Point lights are represented by geometric spheres, so their motion
        // has to participate in the same previous-position contract as mesh
        // hits. Preserve the local point on the sphere when its center or
        // radius changes. A newly added/replaced light deliberately falls back
        // to zero motion so temporal consumers can reject it via other guides.
        v.prev_pos = v.pos;
        uint current_light_id = uint(payload.primitive_id);
        if(current_light_id < point_light_backward_map.array.length())
        {
            uint previous_light_id =
                point_light_backward_map.array[current_light_id];
            if(previous_light_id != 0xFFFFFFFFu &&
               previous_light_id < prev_point_lights.lights.length())
            {
                point_light prev_pl =
                    prev_point_lights.lights[previous_light_id];
                if(pt_finite(prev_pl.pos) && pt_finite(prev_pl.radius) &&
                   prev_pl.radius > 0.0f && pl.radius > 0.0f)
                {
                    v.prev_pos = prev_pl.pos +
                        (v.pos - pl.pos) * (prev_pl.radius / pl.radius);
                }
            }
        }
#endif
        v.mapped_normal = rt_safe_normalize(v.pos - pl.pos, vec3(0.0f));
        v.instance_id = -1;
        mat.albedo = vec4(0,0,0,1);
        return false;
    }
    else
    {
        vec4 color = scene_metadata.environment_factor;
        if(scene_metadata.environment_proj >= 0)
        {
            vec2 uv = environment_world_direction_to_uv(view);
            color.rgb *= texture(environment_map_tex, uv).rgb;
        }

        mat.emission = vec3(0);
        light = vec3(0);
        for(uint i = 0; i < scene_metadata.directional_light_count; ++i)
        {
            directional_light dl = directional_lights.lights[i];
            float directional_pdf;
            vec3 directional_color =
                evaluate_directional_light(dl, view, directional_pdf);
#ifdef NEE_SAMPLE_DIRECTIONAL_LIGHTS
            light += directional_color;
            nee_pdf.directional_light_pdf += directional_pdf;
#else
            mat.emission += directional_color;
#endif
        }
        v.instance_id = -1;
        v.pos = vec3(0.0f);
        #ifdef CALC_PREV_VERTEX_POS
        v.prev_pos = v.pos;
        #endif
        v.mapped_normal = vec3(0.0f);
        mat.albedo = vec4(0);

#ifdef NEE_SAMPLE_ENVMAP
        light += color.rgb;
        nee_pdf.envmap_pdf = scene_metadata.environment_proj >= 0 ? sample_environment_map_pdf(view) : 0.0f;
#else
        mat.emission += color.rgb;
#endif
        return false;
    }
}

vec3 sample_explicit_light(uvec4 rand_uint, vec3 pos, out vec3 out_dir, out float out_length, out float pdf)
{
    out_dir = vec3(0.0f, 0.0f, 1.0f);
    out_length = 0.0f;
    pdf = 0.0f;
    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);

    vec4 u = vec4(rand_uint) * INV_UINT32_MAX;

    if(false) {}
#ifdef NEE_SAMPLE_POINT_LIGHTS
    else if((u.w -= point_prob) < 0)
    { // Sample point light
        const int light_count = int(scene_metadata.point_light_count);
        if(light_count <= 0)
        {
            pdf = 1.0f;
            return vec3(0.0f);
        }
        int light_index = 0;
        float weight = 0;
        random_sample_point_light(pos, u.z, light_count, weight, light_index);

        point_light pl = point_lights.lights[light_index];
        vec3 color;
        sample_point_light(pl, u.xy, pos, out_dir, out_length, color, pdf);
        pdf *= point_prob / weight;
        return color;
    }
#endif
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
    else if((u.w -= triangle_prob) < 0)
    { // Sample triangle light
        const int light_count = int(scene_metadata.tri_light_count);
        if(light_count <= 0)
        {
            pdf = 1.0f;
            return vec3(0.0f);
        }
        int light_index = clamp(int(u.z*light_count), 0, light_count-1);
        tri_light tl = tri_lights.lights[light_index];
        vec3 A = tl.pos[0]-pos;
        vec3 B = tl.pos[1]-pos;
        vec3 C = tl.pos[2]-pos;

        vec3 color = r9g9b9e5_to_rgb(tl.emission_factor);

        float tri_pdf = 0.0f;
        vec3 edge_ab = B-A;
        vec3 edge_ac = C-A;
        float area2 = length(cross(edge_ab, edge_ac));
        float edge_scale2 = max(dot(edge_ab, edge_ab), dot(edge_ac, edge_ac));
        bool valid_triangle =
            pt_finite(A) && pt_finite(B) && pt_finite(C) &&
            pt_finite(area2) && pt_finite(edge_scale2) &&
            area2 > max(1e-12f, edge_scale2 * 1e-7f);

        vec3 bary = vec3(0.0f);
        if(valid_triangle)
        {
            out_dir = sample_triangle_light(u.xy, A, B, C, tri_pdf);
            out_length = ray_plane_intersection_dist(out_dir, A, B, C);
            bary = get_barycentric_coords(out_dir*out_length, A, B, C);
            valid_triangle =
                pt_finite(tri_pdf) && tri_pdf > 0.0f &&
                pt_finite(out_dir) && pt_finite(out_length) &&
                // The shadow ray offsets both endpoints by min_ray_dist.
                out_length > 2.0f * control.min_ray_dist &&
                pt_finite(bary) &&
                all(greaterThanEqual(bary, vec3(-1e-4f))) &&
                all(lessThanEqual(bary, vec3(1.0001f))) &&
                pt_finite(color);
        }
        if(!valid_triangle)
        { // Same triangle, trying to intersect itself... Or zero-area degenerate triangle.
            pdf = 1.0f;
            out_dir = vec3(0);
            out_length = 0.0f;
            return vec3(0);
        }

        if(tl.emission_tex_id >= 0)
        { // Textured emissive triangle, so read texture.
            vec2 uv =
                bary.x * unpackHalf2x16(tl.uv[0]) +
                bary.y * unpackHalf2x16(tl.uv[1]) +
                bary.z * unpackHalf2x16(tl.uv[2]);
            color *= texture(textures[nonuniformEXT(tl.emission_tex_id)], uv).rgb;
            if(any(isnan(uv)) || any(isinf(uv)) || !pt_finite(color))
            {
                pdf = 1.0f;
                out_dir = vec3(0.0f);
                out_length = 0.0f;
                return vec3(0.0f);
            }
        }

        // Prevent shadow ray from intersecting with the target triangle
        out_length -= control.min_ray_dist;

        pdf = triangle_prob * tri_pdf / light_count;
        return color;
    }
#endif
#ifdef NEE_SAMPLE_ENVMAP
    else if((u.w -= envmap_prob) < 0)
    { // Sample envmap
        vec3 color = sample_environment_map(rand_uint.xyz, out_dir, out_length, pdf);
        pdf *= envmap_prob;
        return color;
    }
#endif
#ifdef NEE_SAMPLE_DIRECTIONAL_LIGHTS
    else if((u.w -= dir_prob) < 0)
    { // Sample directional light
        const int light_count = int(scene_metadata.directional_light_count);
        if(light_count <= 0)
        {
            pdf = 1.0f;
            return vec3(0.0f);
        }
        int light_index = clamp(int(u.z*light_count), 0, light_count-1);

        directional_light dl = directional_lights.lights[light_index];
        out_length = RAY_MAX_DIST;
        vec3 color;
        sample_directional_light(dl, u.xy, out_dir, color, pdf);
        pdf *= dir_prob / light_count;
        return color;
    }
#endif
    // Defensive fallback for malformed/empty light distributions.
    return vec3(0);
}

void correct_lobes_for_normal_map(vec3 sample_dir, vec3 geometric_normal, inout bsdf_lobes lobes)
{
    if(dot(geometric_normal, sample_dir) < 0)
    {
        lobes.diffuse = 0;
        lobes.dielectric_reflection = 0;
        lobes.metallic_reflection = 0;
    }
    else lobes.transmission = 0;
}

vec3 next_event_estimation(
    uvec4 rand_uint,
    mat3 tbn, vec3 shading_view, sampled_material mat,
    pt_vertex_data v,
    inout bsdf_lobes lobes
){
#if defined(NEE_SAMPLE_POINT_LIGHTS) || defined(NEE_SAMPLE_DIRECTIONAL_LIGHTS) || defined(NEE_SAMPLE_EMISSIVE_TRIANGLES) || defined(NEE_SAMPLE_ENVMAP)
    if(false
#ifdef NEE_SAMPLE_POINT_LIGHTS
        || scene_metadata.point_light_count > 0
#endif
#ifdef NEE_SAMPLE_DIRECTIONAL_LIGHTS
        || scene_metadata.directional_light_count > 0
#endif
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
        || scene_metadata.tri_light_count > 0
#endif
#ifdef NEE_SAMPLE_ENVMAP
        || scene_metadata.environment_proj >= 0
#endif
    ){
        vec3 out_dir;
        float out_length = 0.0f;
        float light_pdf;
        // Sample lights
        vec3 contrib = sample_explicit_light(rand_uint, v.pos, out_dir, out_length, light_pdf);

        float out_dir_length2 = dot(out_dir, out_dir);
        if(!pt_finite(contrib) || !pt_finite(out_dir) ||
           !pt_finite(out_dir_length2) || out_dir_length2 <= 1e-20f ||
           !pt_finite(out_length) || !pt_finite(light_pdf))
        {
            lobes = bsdf_lobes(0,0,0,0);
            return vec3(0);
        }

        vec3 shading_light = out_dir * tbn;
        lobes = bsdf_lobes(0,0,0,0);
        float bsdf_pdf = material_bsdf_pdf(shading_light, shading_view, mat, lobes);

        correct_lobes_for_normal_map(out_dir, v.hard_normal, lobes);

        // Even a dim light still needs a visibility test.  Skipping the ray
        // below an arbitrary contribution threshold leaks light through
        // occluders and introduces a systematic bias.
        if(any(greaterThan(contrib, vec3(0.0f))))
            contrib *= shadow_ray(v.pos, control.min_ray_dist, out_dir, out_length);

        float mis_pdf = nee_mis_pdf(light_pdf, bsdf_pdf);
        contrib = pt_finite(mis_pdf) && mis_pdf > 0.0f ?
            contrib / mis_pdf : vec3(0.0f);
        return pt_finite(contrib) ? contrib : vec3(0.0f);
    }
#endif
    return vec3(0);
}

// Estimate direct E/pi at the camera-visible surface with a unit Lambertian
// response. The BSDF value multiplied by cosine and its sampling PDF are both
// cos(theta)/pi, so this target is independent of the actual first material.
vec3 next_event_estimation_lambertian(
    uvec4 rand_uint,
    mat3 tbn,
    pt_vertex_data v,
    out bsdf_lobes lobes
){
    lobes = bsdf_lobes(0, 0, 0, 0);
#if defined(NEE_SAMPLE_POINT_LIGHTS) || defined(NEE_SAMPLE_DIRECTIONAL_LIGHTS) || defined(NEE_SAMPLE_EMISSIVE_TRIANGLES) || defined(NEE_SAMPLE_ENVMAP)
    if(false
#ifdef NEE_SAMPLE_POINT_LIGHTS
        || scene_metadata.point_light_count > 0
#endif
#ifdef NEE_SAMPLE_DIRECTIONAL_LIGHTS
        || scene_metadata.directional_light_count > 0
#endif
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
        || scene_metadata.tri_light_count > 0
#endif
#ifdef NEE_SAMPLE_ENVMAP
        || scene_metadata.environment_proj >= 0
#endif
    ){
        vec3 out_dir;
        float out_length = 0.0f;
        float light_pdf;
        vec3 contribution = sample_explicit_light(
            rand_uint, v.pos, out_dir, out_length, light_pdf
        );
        float out_dir_length2 = dot(out_dir, out_dir);
        if(!pt_finite(contribution) || !pt_finite(out_dir) ||
           !pt_finite(out_dir_length2) || out_dir_length2 <= 1e-20f ||
           !pt_finite(out_length) || !pt_finite(light_pdf))
            return vec3(0.0f);
        vec3 tangent_light = out_dir * tbn;
        float cosine = max(tangent_light.z, 0.0f);
        float bsdf_pdf = cosine / M_PI;
        if(dot(out_dir, v.hard_normal) <= 0.0f)
            bsdf_pdf = 0.0f;
        lobes.diffuse = bsdf_pdf;
        if(any(greaterThan(contribution, vec3(0.0f))))
        {
            contribution *= shadow_ray(
                v.pos, control.min_ray_dist, out_dir, out_length
            );
        }
        float mis_pdf = nee_mis_pdf(light_pdf, bsdf_pdf);
        contribution = pt_finite(mis_pdf) && mis_pdf > 0.0f ?
            contribution / mis_pdf : vec3(0.0f);
        return pt_finite(contribution) ? contribution : vec3(0.0f);
    }
#endif
    return vec3(0.0f);
}

// This is used to remove invalid ray directions, which are caused by normal
// mapping.
float ray_visibility(vec3 view, pt_vertex_data v)
{
    vec3 h = v.mapped_normal + v.smooth_normal;
    float h2 = dot(h, h);
    if(!pt_finite(h) || !pt_finite(h2) || h2 <= 1e-20f)
        return 0.0f;
    float vh = dot(view, h);
    float nm = dot(v.mapped_normal, v.smooth_normal);
    if(!pt_finite(vh) || !pt_finite(nm))
        return 0.0f;
    return step((1-nm) * h2, 2.0f * vh * vh);
}

vec3 clamp_contribution(vec3 contrib)
{
    if(!pt_finite(contrib))
        return vec3(0.0f);
    if(control.indirect_clamping > 0.0f)
    {
        float m = rgb_to_luminance(contrib);
        if(m > control.indirect_clamping)
            contrib *= control.indirect_clamping / m;
    }
    return contrib;
}

void evaluate_ray(
    inout local_sampler lsampler,
    vec3 pos,
    vec3 view,
    bool strict_irradiance,
    out vec4 diffuse,
    out vec4 reflection,
    out vec3 diffuse_only,
    out pt_vertex_data first_hit_vertex,
    out sampled_material first_hit_material
){
    vec3 attenuation = vec3(1);

    diffuse = vec4(0,0,0,0);
    reflection = vec4(0,0,0,0);
    diffuse_only = vec3(0.0f);

    float regularization = 1.0f;
    float bsdf_pdf = 0.0f;
    bsdf_lobes primary_lobes = strict_irradiance ?
        bsdf_lobes(0,0,0,0) : bsdf_lobes(0,0,0,1);
    payload.random_seed = pcg4d(lsampler.rs.seed).x;
    for(uint bounce = 0; bounce < MAX_BOUNCES; ++bounce)
    {
        traceRayEXT(
            tlas,
            gl_RayFlagsNoneEXT,
#ifdef HIDE_LIGHTS
            bounce == 0 ? 0xFF^0x02 : 0xFF,
#else
            0xFF,
#endif
            0,
            0,
            0,
            pos,
            bounce == 0 ? 0.0f : control.min_ray_dist,
            view,
            RAY_MAX_DIST,
            0
        );

        pt_vertex_data v;
        sampled_material mat;
        intersection_pdf nee_pdf;
        vec3 light;
        bool surface_hit = get_intersection_info(
            pos, view, v, nee_pdf, mat, light
        );
        bool terminal = !surface_hit || bounce == MAX_BOUNCES-1;

        // Irradiance is defined only at a camera-visible surface. A camera ray
        // that reaches the environment or a light primitive has no first-hit
        // surface and is represented as an invalid zero sample.
        if(strict_irradiance && bounce == 0 && !surface_hit)
        {
            first_hit_vertex = v;
            first_hit_material = mat;
            first_hit_material.albedo = vec4(0.0f);
            first_hit_material.emission = vec3(0.0f);
            break;
        }

        // Get rid of the attenuation by multiplying with bsdf_pdf, and use
        // mis_pdf instead.
        float mis_pdf = bsdf_mis_pdf(nee_pdf, bsdf_pdf);
        float mis_weight = 1.0f;
        if(bsdf_pdf != 0)
        {
            attenuation /= bsdf_pdf;
            mis_weight = bsdf_pdf / mis_pdf;
        }

        light = strict_irradiance && bounce == 0 ?
            vec3(0.0f) : attenuation * mis_weight * (mat.emission + light);
#ifndef INDIRECT_CLAMP_FIRST_BOUNCE
        if(bounce != 0)
#endif
        {
            light = clamp_contribution(light);
        }
        if(bounce == 0)
        {
            first_hit_vertex = v;
            first_hit_material = mat;
            first_hit_material.emission = strict_irradiance ?
                vec3(0.0f) : light;
        }
        else
        {
            // A light hit by the camera ray is the first-hit emission term.
            // It is reconstructed separately in path_tracer.rgen and must not
            // also enter the demodulated reflection AOV. Light reached after a
            // BSDF bounce still belongs to the first-hit material lobe split.
            add_demodulated_color_split(
                primary_lobes,
                light,
                diffuse.rgb,
                reflection.rgb,
                diffuse_only
            );
        }

#ifdef PATH_SPACE_REGULARIZATION
        // Regularization strategy inspired by "Optimised Path Space Regularisation", 2021 Weier et al.
        // I'm using the BSDF PDF instead of roughness, which seems to be more
        // effective at reducing fireflies.
        if(bsdf_pdf != 0.0f)
            regularization *= max(1 - control.regularization_gamma / pow(bsdf_pdf, 0.25f), 0.0f);
        mat.roughness = 1.0f - ((1.0f - mat.roughness) * regularization);
#endif

        mat3 tbn = create_tangent_space(v.mapped_normal);
        vec3 shading_view = view_to_tangent_space(view, tbn);

        if(!terminal)
        {
            // Do NEE ray
            bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
            vec3 radiance;
            if(strict_irradiance && bounce == 0)
            {
                radiance = attenuation * next_event_estimation_lambertian(
                    generate_ray_sample_uint(lsampler, bounce*2),
                    tbn,
                    v,
                    lobes
                );
            }
            else
            {
                radiance = attenuation * next_event_estimation(
                    generate_ray_sample_uint(lsampler, bounce*2),
                    tbn,
                    shading_view,
                    mat,
                    v,
                    lobes
                );
            }
            if(bounce != 0)
            {
                radiance *= modulate_bsdf(mat, lobes);
                radiance = clamp_contribution(radiance);
            }
            else
            {
                primary_lobes = lobes;
#ifdef INDIRECT_CLAMP_FIRST_BOUNCE
                radiance = clamp_contribution(radiance);
#endif
            }
            add_demodulated_color_split(
                primary_lobes,
                radiance,
                diffuse.rgb,
                reflection.rgb,
                diffuse_only
            );
            if(bounce == 1)
            {
                float segment_length = length(v.pos - pos);
                diffuse.a = reflection.a = segment_length > 1e-20f ?
                    1.0f / segment_length : 0.0f;
            }
        }

        if(terminal) break;

        // Lastly, figure out the next ray and assign proper attenuation for it.
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        vec4 ray_sample = generate_ray_sample(lsampler, bounce*2+1);
        if(strict_irradiance && bounce == 0)
        {
            vec3 tangent_direction = sample_cosine_hemisphere(ray_sample.xy);
            bsdf_pdf = pdf_cosine_hemisphere(tangent_direction);
            lobes.diffuse = bsdf_pdf;
            view = tbn * tangent_direction;
        }
        else
        {
            material_bsdf_sample(
                ray_sample, shading_view, mat, view, lobes, bsdf_pdf
            );
            view = tbn * view;
        }
        correct_lobes_for_normal_map(v.hard_normal, view, lobes);

        float direction_length2 = dot(view, view);
        vec3 sampled_throughput = modulate_bsdf(mat, lobes);
        if(!pt_finite(view) || !pt_finite(direction_length2) ||
           direction_length2 <= 1e-20f || !pt_finite(bsdf_pdf) ||
           bsdf_pdf < 0.0f || !pt_finite(sampled_throughput) ||
           max(sampled_throughput.x,
               max(sampled_throughput.y, sampled_throughput.z)) <= 0.0f)
        {
            break;
        }

        float visibility = ray_visibility(view, v);
        if(!pt_finite(visibility) || visibility <= 0.0f)
        {
            if(bounce == 0)
                primary_lobes = bsdf_lobes(0,0,0,0);
            break;
        }
        pos = v.pos;
#ifdef USE_RUSSIAN_ROULETTE
        // This condition is fairly arbitrary again.
        float qi = min(1.0f, 1.0f / control.russian_roulette_delta);
        // `ray_sample.w` is already the diffuse azimuth dimension in the
        // material sampler. Reusing it here makes survival conditional on the
        // sampled direction and biases anisotropically lit diffuse paths.
        float roulette_sample = generate_uniform_random(lsampler.rs).x;
        if(roulette_sample > qi) break;
        else visibility /= qi;
#endif
        // ray_visibility rejects directions made invalid by normal mapping and
        // is part of the path throughput, including the primary demodulated lobe.
        if(bounce != 0)
        {
            attenuation *= sampled_throughput * visibility;
        }
        else
        {
            lobes.transmission *= visibility;
            lobes.diffuse *= visibility;
            lobes.dielectric_reflection *= visibility;
            lobes.metallic_reflection *= visibility;
            primary_lobes = lobes;
        }
        if(!pt_finite(attenuation) ||
           max(attenuation.x, max(attenuation.y, attenuation.z)) <= 0.0f)
            break;
    }
}

#endif

#ifdef DISTRIBUTION_DATA_BINDING
void get_world_camera_ray(inout local_sampler lsampler, out vec3 origin, out vec3 dir)
{
    vec2 cam_offset = vec2(0.0);
    if(control.antialiasing == 1)
    {
#if defined(USE_POINT_FILTER)
        cam_offset = vec2(0.0);
#elif defined(USE_BOX_FILTER)
        cam_offset = generate_film_sample(lsampler) * 2.0f - 1.0f;
#elif defined(USE_BLACKMAN_HARRIS_FILTER)
        cam_offset = sample_blackman_harris_concentric_disk(
            generate_film_sample(lsampler).xy
        ) * 2.0f;
#else
#error "Unknown filter type"
#endif
        cam_offset *= 2.0f * control.film_radius;
    }

    const camera_data cam = get_camera();
    get_screen_camera_ray(
        cam, cam_offset,
#ifdef USE_DEPTH_OF_FIELD
        generate_film_sample(lsampler),
#else
        vec2(0.5f),
#endif
        origin, dir
    );
}

void write_all_outputs(
    vec3 color,
    vec4 diffuse,
    vec4 reflection,
    vec4 irradiance,
    vec4 diffuse_only,
    float alpha,
    pt_vertex_data first_hit_vertex,
    sampled_material first_hit_material
){
    // Write all outputs
    ivec3 p = ivec3(get_write_pixel_pos(get_camera()));
#if DISTRIBUTION_STRATEGY != 0
    if(p != ivec3(-1))
#endif
    {
        uint prev_samples = distribution.samples_accumulated + control.previous_samples;

        if(prev_samples == 0)
        { // Only write gbuffer for the first sample.
            ivec3 p = ivec3(get_write_pixel_pos(get_camera()));
            write_gbuffer_albedo(first_hit_material.albedo, p);
            write_gbuffer_material(first_hit_material, p);
            write_gbuffer_normal(first_hit_vertex.mapped_normal, p);
            write_gbuffer_pos(first_hit_vertex.pos, p);
            float linear_depth = 0.0f;
            if(dot(first_hit_vertex.mapped_normal,
                   first_hit_vertex.mapped_normal) > 0.25f)
            {
                linear_depth = get_camera_projection(
                    get_camera(), first_hit_vertex.pos
                ).z;
            }
            write_gbuffer_linear_depth(
                linear_depth,
                first_hit_vertex.mapped_normal,
                p
            );
            #ifdef CALC_PREV_VERTEX_POS
            write_gbuffer_screen_motion(
                get_camera_projection(get_prev_camera(), first_hit_vertex.prev_pos),
                p
            );
            #endif
            write_gbuffer_instance_id(first_hit_vertex.instance_id, p);
        }

        accumulate_gbuffer_color(vec4(color, alpha), p, control.samples, prev_samples);
        accumulate_gbuffer_diffuse(diffuse, p, control.samples, prev_samples);
        accumulate_gbuffer_reflection(reflection, p, control.samples, prev_samples);
        accumulate_gbuffer_irradiance(
            irradiance, p, control.samples, prev_samples
        );
        accumulate_gbuffer_diffuse_only(
            diffuse_only, p, control.samples, prev_samples
        );
    }
}

#endif
