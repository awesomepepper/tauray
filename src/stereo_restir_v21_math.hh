#ifndef TAURAY_STEREO_RESTIR_V21_MATH_HH
#define TAURAY_STEREO_RESTIR_V21_MATH_HH

#include "math.hh"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace tr::stereo_reuse
{

// CPU mirror of the matrix projection convention used by the stereo reuse
// shaders. Pixel coordinates use Tauray's top-left origin, while NDC uses a
// bottom-left origin and Vulkan's [0, 1] depth range.
struct projected_point
{
    vec2 pixel = vec2(0);
    float depth = 0;
    float clip_w = 0;
};

inline projected_point project_world(
    const mat4& view_proj,
    vec3 world_position,
    uvec2 extent
){
    vec4 clip = view_proj * vec4(world_position, 1);
    vec3 ndc = vec3(clip) / clip.w;
    vec2 uv = vec2(ndc) * 0.5f + 0.5f;
    return {
        vec2(uv.x, 1.0f - uv.y) * vec2(extent),
        ndc.z,
        clip.w
    };
}

inline vec3 unproject_depth(
    const mat4& view_inverse,
    const mat4& projection_inverse,
    vec2 pixel,
    float depth,
    uvec2 extent
){
    vec2 uv = pixel / vec2(extent);
    vec2 ndc_xy = vec2(uv.x, 1.0f - uv.y) * 2.0f - 1.0f;
    vec4 view_h = projection_inverse * vec4(ndc_xy, depth, 1);
    vec3 view_position = vec3(view_h) / view_h.w;
    return vec3(view_inverse * vec4(view_position, 1));
}

// camera-grid recentering is an off-axis projection only. Infinity is an
// explicit parallel-camera mode and therefore has no static pan.
inline float off_axis_pan(float eye_offset, float tan_half_fov, float distance)
{
    if(std::isinf(distance)) return 0.0f;
    return -eye_offset / (tan_half_fov * distance);
}

inline std::array<ivec2, 4> correspondence_candidates(vec2 source_pixel)
{
    ivec2 base = ivec2(floor(source_pixel - vec2(0.5f)));
    return {
        base + ivec2(0, 0),
        base + ivec2(1, 0),
        base + ivec2(0, 1),
        base + ivec2(1, 1)
    };
}

inline bool in_bounds(ivec2 pixel, uvec2 extent)
{
    return pixel.x >= 0 && pixel.y >= 0 &&
        pixel.x < int(extent.x) && pixel.y < int(extent.y);
}

struct surface_point
{
    uvec2 key = uvec2(0xFFFFFFFFu);
    vec3 world_position = vec3(0);
    vec3 geometric_normal = vec3(0, 0, 1);
    float roughness = 1;
};

inline float correspondence_error(
    const surface_point& target,
    const surface_point& source,
    float target_pixel_footprint
){
    if(any(notEqual(target.key, source.key)))
        return std::numeric_limits<float>::infinity();

    auto finite_vec3 = [](vec3 value){
        return std::isfinite(value.x) && std::isfinite(value.y) &&
            std::isfinite(value.z);
    };
    float target_normal_length = length(target.geometric_normal);
    float source_normal_length = length(source.geometric_normal);
    if(!finite_vec3(target.world_position) ||
       !finite_vec3(source.world_position) ||
       !finite_vec3(target.geometric_normal) ||
       !finite_vec3(source.geometric_normal) ||
       !std::isfinite(target.roughness) ||
       !std::isfinite(source.roughness) ||
       !std::isfinite(target_pixel_footprint) ||
       !std::isfinite(target_normal_length) ||
       !std::isfinite(source_normal_length) ||
       target_normal_length <= 1e-8f || source_normal_length <= 1e-8f)
    {
        return std::numeric_limits<float>::infinity();
    }

    float normal_dot = dot(
        target.geometric_normal / target_normal_length,
        source.geometric_normal / source_normal_length
    );
    if(normal_dot < 0.95f ||
       std::abs(target.roughness - source.roughness) > 0.10f)
        return std::numeric_limits<float>::infinity();

    float footprint = std::max(target_pixel_footprint, 1e-8f);
    float world_error = distance(target.world_position, source.world_position);
    if(world_error > 1.5f * footprint)
        return std::numeric_limits<float>::infinity();

    float error = world_error / footprint + (1.0f - normal_dot);
    return std::isfinite(error) ? error :
        std::numeric_limits<float>::infinity();
}

// Fetch returns std::optional<surface_point>. Strict comparison intentionally
// preserves the fixed 2x2 order when scores tie.
template<typename Fetch>
std::optional<ivec2> select_correspondence(
    vec2 source_pixel,
    uvec2 extent,
    const surface_point& target,
    float target_pixel_footprint,
    Fetch&& fetch
){
    std::optional<ivec2> best;
    float best_error = std::numeric_limits<float>::infinity();
    for(ivec2 candidate: correspondence_candidates(source_pixel))
    {
        if(!in_bounds(candidate, extent)) continue;
        std::optional<surface_point> source = fetch(candidate);
        if(!source) continue;
        float error = correspondence_error(
            target, *source, target_pixel_footprint
        );
        if(error < best_error)
        {
            best = candidate;
            best_error = error;
        }
    }
    return best;
}

inline float effective_source_confidence(
    float target_confidence,
    float source_confidence
){
    return std::min(source_confidence, target_confidence);
}

}

#endif
