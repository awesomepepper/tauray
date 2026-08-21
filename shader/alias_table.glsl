#ifndef ALIAS_TABLE_GLSL
#define ALIAS_TABLE_GLSL

#include "math.glsl"

// Based on CC0 code from https://gist.github.com/juliusikkala/6c8c186f0150fe877a55cee4d266b1b0
struct alias_table_entry
{
    uint alias_id;
    uint probability;
    float pdf;
    float alias_pdf;
};

float latlong_texel_solid_angle(ivec2 p, ivec2 size)
{
    float y0 = float(p.y) / size.y;
    float y1 = float(p.y+1) / size.y;
    return 2.0f * M_PI * (cos(M_PI * y0) - cos(M_PI * y1)) / float(size.x);
}

int latlong_direction_to_pixel_id(vec3 dir, ivec2 size)
{
    vec2 uv = vec2(
        atan(dir.z, dir.x) * 0.5f,
        asin(clamp(-dir.y, -1.0f, 1.0f))
    ) / M_PI + 0.5f;
    ivec2 p = ivec2(floor(uv * vec2(size)));
    p.x = (p.x % size.x + size.x) % size.x;
    p.y = clamp(p.y, 0, size.y - 1);
    return p.x + p.y * size.x;
}

vec3 uv_to_latlong_direction(vec2 uv)
{
    uv = (uv - 0.5f) * M_PI;
    vec3 dir = vec3(cos(2.0f * uv.x), -sin(uv.y), sin(2.0f * uv.x));
    // The pole samples are reachable when the integer RNG residual is zero.
    // Protect the square root from a tiny negative value caused by sin()
    // rounding at +/- pi/2.
    dir.xz *= sqrt(max(0.0f, 1.0f - dir.y * dir.y));
    return dir;
}

// Equal-area square/sphere mapping derived from pbrt-v4
// (https://github.com/mmp/pbrt-v4), Copyright Matt Pharr, Wenzel Jakob and
// Greg Humphreys, licensed under Apache-2.0.
vec3 equal_area_square_to_sphere(vec2 p)
{
    float u = 2.0 * p.x - 1.0;
    float v = 2.0 * p.y - 1.0;
    float up = abs(u), vp = abs(v);
    float signed_distance = 1.0 - (up + vp);
    float d = abs(signed_distance);
    float r = 1.0 - d;
    float phi = (r == 0.0 ? 1.0 : (vp-up)/r + 1.0) * M_PI * 0.25;
    float z = sign(signed_distance) * (1.0-r*r);
    float cos_phi = sign(u) * cos(phi);
    float sin_phi = sign(v) * sin(phi);
    float xy = r * sqrt(max(0.0, 2.0-r*r));
    return vec3(cos_phi*xy, sin_phi*xy, z);
}

vec2 equal_area_sphere_to_square(vec3 d)
{
    d = normalize(d);
    float x=abs(d.x), y=abs(d.y), z=abs(d.z);
    float r=sqrt(max(0.0,1.0-z));
    float a=max(x,y), b=min(x,y);
    float phi=a==0.0 ? 0.0 : atan(b,a)*(2.0/M_PI);
    if(x<y) phi=1.0-phi;
    float v=phi*r, u=r-v;
    if(d.z<0.0)
    {
        float tmp=u; u=v; v=tmp;
        u=1.0-u; v=1.0-v;
    }
    u = d.x < 0.0 ? -u : u;
    v = d.y < 0.0 ? -v : v;
    return 0.5*vec2(u+1.0,v+1.0);
}

vec3 environment_uv_to_local_direction(vec2 uv, int projection)
{
    return projection == 1 ? equal_area_square_to_sphere(uv) : uv_to_latlong_direction(uv);
}

vec2 environment_local_direction_to_uv(vec3 dir, int projection)
{
    if(projection == 1) return equal_area_sphere_to_square(dir);
    return vec2(
        atan(dir.z, dir.x) * 0.5f,
        asin(clamp(-dir.y, -1.0f, 1.0f))
    ) / M_PI + 0.5f;
}

#endif
