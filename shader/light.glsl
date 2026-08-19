#ifndef LIGHT_GLSL
#define LIGHT_GLSL
#include "material.glsl"
#include "color.glsl"
#include "camera.glsl"

struct directional_light
{
    vec3 color;
    int shadow_map_index;
    vec3 dir;
    float dir_cutoff;
};

struct point_light
{
    vec3 color;
    vec3 dir;
    vec3 pos;
    float radius;
    float dir_cutoff;
    float dir_falloff;
    float cutoff_radius;
    float spot_radius;
    int shadow_map_index;
    int padding;
};

struct tri_light
{
    vec3 pos[3];
    uint emission_factor; // R9G9B9E5
    uint instance_id;
    uint primitive_id;
    uint uv[3];
    int emission_tex_id;
};

void random_sample_point_light(vec3 world_pos, float u, int item_count, out float selected_weight, out int selected_index)
{
    selected_index = clamp(int(u * item_count), 0, item_count-1);
    selected_weight = max(item_count, 1);
}

float get_spotlight_intensity(point_light l, vec3 dir)
{
    if(isnan(l.dir_falloff) || isinf(l.dir_falloff))
        return 0.0f;
    if(l.dir_falloff > 0)
    {
        float dir_length2 = dot(dir, dir);
        float axis_length2 = dot(l.dir, l.dir);
        if(any(isnan(dir)) || any(isinf(dir)) ||
           any(isnan(l.dir)) || any(isinf(l.dir)) ||
           isnan(dir_length2) || isinf(dir_length2) ||
           isnan(axis_length2) || isinf(axis_length2) ||
           dir_length2 <= 1e-20f || axis_length2 <= 1e-20f ||
           isnan(l.dir_cutoff) || isinf(l.dir_cutoff) ||
           isnan(l.dir_falloff) || isinf(l.dir_falloff))
            return 0.0f;

        float alignment = clamp(
            dot(dir, -l.dir) *
                inversesqrt(dir_length2) * inversesqrt(axis_length2),
            -1.0f, 1.0f
        );
        float cutoff = clamp(l.dir_cutoff, -1.0f, 1.0f);
        if(alignment < cutoff)
            return 0.0f;

        float cone_width = 1.0f - cutoff;
        if(cone_width <= 1e-7f)
            return alignment >= 1.0f - 1e-6f ? 1.0f : 0.0f;

        float edge_fraction = clamp(
            (1.0f - alignment) / cone_width, 0.0f, 1.0f
        );
        return clamp(
            1.0f - pow(edge_fraction, l.dir_falloff), 0.0f, 1.0f
        );
    }
    else return 1.0f;
}

void get_point_light_info(
    point_light l,
    vec3 pos,
    out vec3 dir,
    out float dist,
    out vec3 color
){
    dir = l.pos - pos;
    float dist2 = dot(dir, dir);
    if(isnan(dist2) || isinf(dist2) || dist2 <= 1e-20f)
    {
        dir = vec3(0.0f, 0.0f, 1.0f);
        dist = 0.0f;
        color = vec3(0.0f);
        return;
    }
    dist = sqrt(dist2);
    dir /= dist;

    color = get_spotlight_intensity(l, dir) * l.color/dist2;
    if(any(isnan(color)) || any(isinf(color)))
        color = vec3(0.0f);
}

void sample_point_light(
    point_light pl,
    vec2 u,
    vec3 pos,
    out vec3 out_dir,
    out float out_length,
    out vec3 color,
    out float pdf
){
    vec3 dir = pos - pl.pos;
    float dist2 = dot(dir, dir);
    if(isnan(dist2) || isinf(dist2) || dist2 <= 1e-20f ||
       isnan(pl.radius) || isinf(pl.radius) || pl.radius < 0.0f)
    {
        out_dir = vec3(0.0f, 0.0f, 1.0f);
        out_length = 0.0f;
        color = vec3(0.0f);
        pdf = 1.0f;
        return;
    }
    float radius2 = pl.radius * pl.radius;
    if(isnan(radius2) || isinf(radius2))
    {
        out_dir = vec3(0.0f, 0.0f, 1.0f);
        out_length = 0.0f;
        color = vec3(0.0f);
        pdf = 1.0f;
        return;
    }

    vec3 center_direction = -dir * inversesqrt(dist2);
    vec3 unscaled_color =
        get_spotlight_intensity(pl, center_direction) * pl.color;
    if(any(isnan(unscaled_color)) || any(isinf(unscaled_color)))
        unscaled_color = vec3(0.0f);
    if(radius2 <= 0.0f)
    {
        // Positive radii below the representable squared range have the same
        // numerically stable limiting form as a delta point light.
        out_dir = center_direction;
        out_length = sqrt(dist2);
        color = unscaled_color;
        pdf = -dist2;
        return;
    }

    bool outside = radius2 < dist2;
    float radius_ratio = outside ? radius2 / dist2 : 1.0f;
    float cone_root = sqrt(max(1.0f - radius_ratio, 0.0f));
    // 1-sqrt(1-x) loses every significant bit for small apparent lights.
    // x/(1+sqrt(1-x)) is algebraically identical and keeps a finite PDF.
    float one_minus_cutoff = outside ?
        radius_ratio / (1.0f + cone_root) : 2.0f;
    float dir_cutoff = outside ? 1.0f - one_minus_cutoff : -1.0f;
    out_dir = sample_cone(u, center_direction, dir_cutoff);

    float b = dot(dir, out_dir);
    float intersection_root = sqrt(max(
        b * b - dist2 + radius2, 0.0f
    ));
    // Outside the sphere the first root is the visible surface. Inside it,
    // that root lies behind the shading point and the positive exit root is
    // the sampled emitter point.
    out_length = outside ?
        -b - intersection_root : -b + intersection_root;

    float inverse_area = 1.0f / (radius2 * M_PI);
    float surface_pdf = 1.0f / (2.0f * M_PI * one_minus_cutoff);
    color = unscaled_color * inverse_area;

    if(one_minus_cutoff <= 0.0f ||
       isnan(inverse_area) || isinf(inverse_area) ||
       isnan(surface_pdf) || isinf(surface_pdf) ||
       any(isnan(color)) || any(isinf(color)))
    {
        // At float precision this emitter is indistinguishable from its
        // delta-light limit. The negative value encodes that delta PDF.
        out_dir = center_direction;
        out_length = sqrt(dist2);
        color = unscaled_color;
        pdf = -dist2;
    }
    else
    {
        pdf = surface_pdf;
    }
}

float sample_point_light_pdf(point_light pl, vec3 pos)
{
    vec3 dir = pos - pl.pos;
    float dist2 = dot(dir, dir);
    if(isnan(dist2) || isinf(dist2) || dist2 <= 1e-20f ||
       isnan(pl.radius) || isinf(pl.radius) || pl.radius < 0.0f)
        return 0.0f;
    if(pl.radius == 0.0f) return 0.0f;

    float radius2 = pl.radius * pl.radius;
    if(isnan(radius2) || isinf(radius2) || radius2 <= 0.0f)
        return 0.0f;
    float inverse_area = 1.0f / (radius2 * M_PI);
    vec3 center_direction = -dir * inversesqrt(dist2);
    vec3 surface_color =
        get_spotlight_intensity(pl, center_direction) * pl.color * inverse_area;
    if(isnan(inverse_area) || isinf(inverse_area) ||
       any(isnan(surface_color)) || any(isinf(surface_color)))
        return 0.0f;
    if(radius2 >= dist2)
        return 1.0f / (4.0f * M_PI);

    float radius_ratio = radius2 / dist2;
    float root = sqrt(max(1.0f - radius_ratio, 0.0f));
    float one_minus_cutoff = radius_ratio / (1.0f + root);
    if(one_minus_cutoff <= 0.0f)
        return 0.0f;
    float result = 1.0f / (2.0f * M_PI * one_minus_cutoff);
    return isnan(result) || isinf(result) ? 0.0f : result;
}

void sample_directional_light(
    directional_light dl,
    vec2 u,
    out vec3 out_dir,
    out vec3 color,
    out float pdf
){
    float dir_length2 = dot(dl.dir, dl.dir);
    if(any(isnan(dl.dir)) || any(isinf(dl.dir)) ||
       isnan(dir_length2) || isinf(dir_length2) ||
       dir_length2 <= 1e-20f ||
       isnan(dl.dir_cutoff) || isinf(dl.dir_cutoff))
    {
        out_dir = vec3(0.0f);
        color = vec3(0.0f);
        pdf = 1.0f;
        return;
    }
    float cutoff = clamp(dl.dir_cutoff, -1.0f, 1.0f);
    out_dir = sample_cone(u, -dl.dir, cutoff);
    pdf = cutoff >= 1.0f ?
        -1.0f : 1.0f / (2.0f * M_PI * (1.0f - cutoff));
    color = pdf > 0 ? dl.color * pdf : dl.color;
    if(any(isnan(color)) || any(isinf(color)))
        color = vec3(0.0f);
}

float sample_directional_light_pdf(directional_light dl)
{
    float dir_length2 = dot(dl.dir, dl.dir);
    if(any(isnan(dl.dir)) || any(isinf(dl.dir)) ||
       isnan(dir_length2) || isinf(dir_length2) ||
       dir_length2 <= 1e-20f ||
       isnan(dl.dir_cutoff) || isinf(dl.dir_cutoff))
        return 0.0f;
    float cutoff = clamp(dl.dir_cutoff, -1.0f, 1.0f);
    return cutoff >= 1.0f ?
        0.0f : 1.0f / (2.0f * M_PI * (1.0f - cutoff));
}

vec3 evaluate_directional_light(
    directional_light dl, vec3 direction, out float pdf
){
    pdf = 0.0f;
    float direction_length2 = dot(direction, direction);
    float axis_length2 = dot(dl.dir, dl.dir);
    if(any(isnan(direction)) || any(isinf(direction)) ||
       any(isnan(dl.dir)) || any(isinf(dl.dir)) ||
       isnan(direction_length2) || isinf(direction_length2) ||
       direction_length2 <= 1e-20f ||
       isnan(axis_length2) || isinf(axis_length2) ||
       axis_length2 <= 1e-20f ||
       isnan(dl.dir_cutoff) || isinf(dl.dir_cutoff))
        return vec3(0.0f);

    float cutoff = clamp(dl.dir_cutoff, -1.0f, 1.0f);
    if(cutoff >= 1.0f)
        return vec3(0.0f);
    float alignment = dot(direction, -dl.dir) *
        inversesqrt(direction_length2 * axis_length2);
    if(alignment < cutoff)
        return vec3(0.0f);

    pdf = 1.0f / (2.0f * M_PI * (1.0f - cutoff));
    vec3 result = dl.color * pdf;
    if(isnan(pdf) || isinf(pdf) ||
       any(isnan(result)) || any(isinf(result)))
    {
        pdf = 0.0f;
        return vec3(0.0f);
    }
    return result;
}

vec3 evaluate_delta_directional_light(
    directional_light dl, vec3 direction
){
    float direction_length2 = dot(direction, direction);
    float axis_length2 = dot(dl.dir, dl.dir);
    if(any(isnan(direction)) || any(isinf(direction)) ||
       any(isnan(dl.dir)) || any(isinf(dl.dir)) ||
       isnan(direction_length2) || isinf(direction_length2) ||
       direction_length2 <= 1e-20f ||
       isnan(axis_length2) || isinf(axis_length2) ||
       axis_length2 <= 1e-20f ||
       isnan(dl.dir_cutoff) || isinf(dl.dir_cutoff) ||
       dl.dir_cutoff < 1.0f ||
       any(isnan(dl.color)) || any(isinf(dl.color)))
        return vec3(0.0f);

    float alignment = dot(direction, -dl.dir) *
        inversesqrt(direction_length2 * axis_length2);
    return alignment >= 1.0f - 1e-6f ? dl.color : vec3(0.0f);
}

float triangle_light_solid_angle(vec3 A, vec3 B, vec3 C)
{
    float a2 = dot(A, A);
    float b2 = dot(B, B);
    float c2 = dot(C, C);
    if(any(isnan(A)) || any(isinf(A)) ||
       any(isnan(B)) || any(isinf(B)) ||
       any(isnan(C)) || any(isinf(C)) ||
       isnan(a2) || isinf(a2) || a2 <= 1e-20f ||
       isnan(b2) || isinf(b2) || b2 <= 1e-20f ||
       isnan(c2) || isinf(c2) || c2 <= 1e-20f)
        return 0.0f;
    return spherical_triangle_solid_angle(
        A * inversesqrt(a2), B * inversesqrt(b2), C * inversesqrt(c2)
    );
}

vec3 sample_triangle_area_direction(
    vec2 u, vec3 A, vec3 B, vec3 C, out float pdf
){
    vec3 P = sample_triangle_area(u, A, B, C);
    pdf = triangle_area_pdf(P, A, B, C);
    float length2_P = dot(P, P);
    if(pdf <= 0.0f || isnan(pdf) || isinf(pdf) ||
       any(isnan(P)) || any(isinf(P)) ||
       isnan(length2_P) || isinf(length2_P) || length2_P <= 1e-20f)
    {
        pdf = 0.0f;
        return vec3(0.0f);
    }
    return P * inversesqrt(length2_P);
}

#if defined(TRI_LIGHT_SAMPLE_AREA)
float sample_triangle_light_pdf(vec3 P, vec3 A, vec3 B, vec3 C)
{
    return triangle_area_pdf(P, A, B, C);
}

vec3 sample_triangle_light(vec2 u, vec3 A, vec3 B, vec3 C, out float pdf)
{
    return sample_triangle_area_direction(u, A, B, C, pdf);
}
#elif defined(TRI_LIGHT_SAMPLE_SOLID_ANGLE)
float sample_triangle_light_pdf(vec3 P, vec3 A, vec3 B, vec3 C)
{
    float solid_angle = triangle_light_solid_angle(A, B, C);
    return solid_angle > 1e-6f ?
        1.0f / solid_angle : triangle_area_pdf(P, A, B, C);
}

vec3 sample_triangle_light(vec2 u, vec3 A, vec3 B, vec3 C, out float pdf)
{
    float solid_angle = triangle_light_solid_angle(A, B, C);
    return solid_angle > 1e-6f ?
        sample_spherical_triangle(u, A, B, C, pdf) :
        sample_triangle_area_direction(u, A, B, C, pdf);
}
#else
float sample_triangle_light_pdf(vec3 P, vec3 A, vec3 B, vec3 C)
{
    float solid_angle = triangle_light_solid_angle(A, B, C);
    return solid_angle > 1e-6f ?
        1.0f / solid_angle : triangle_area_pdf(P, A, B, C);
}

vec3 sample_triangle_light(vec2 u, vec3 A, vec3 B, vec3 C, out float pdf)
{
    float solid_angle = triangle_light_solid_angle(A, B, C);
    if(solid_angle > 1e-6f)
    {
        // Let's just hope that the optimizer spots us calculating the same solid
        // angle twice (that happens inside sample_spherical_triangle)
        return sample_spherical_triangle(u, A, B, C, pdf);
    }
    else
        return sample_triangle_area_direction(u, A, B, C, pdf);
}
#endif

#endif
