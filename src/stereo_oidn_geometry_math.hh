#ifndef TAURAY_STEREO_OIDN_GEOMETRY_MATH_HH
#define TAURAY_STEREO_OIDN_GEOMETRY_MATH_HH

#include "stereo_restir_v21_math.hh"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tr::stereo_oidn_geometry
{

// Reference contract for future offline preprocessing and GPU stereo adapters.
// Pixel coordinates follow the renderer convention: integer texel centers are
// at n + 0.5, normalized grids use align_corners=false, and Vulkan depth is in
// [0, 1]. Projection itself stays delegated to the Stereo ReSTIR v2.1 math so
// the two pipelines cannot silently adopt different camera conventions.
using projected_point = stereo_reuse::projected_point;

inline projected_point project_world(
    const mat4& view_projection,
    vec3 world_position,
    uvec2 extent
){
    return stereo_reuse::project_world(
        view_projection, world_position, extent
    );
}

inline vec3 unproject_depth(
    const mat4& inverse_view,
    const mat4& inverse_projection,
    vec2 pixel,
    float depth,
    uvec2 extent
){
    return stereo_reuse::unproject_depth(
        inverse_view, inverse_projection, pixel, depth, extent
    );
}

inline vec2 pixel_to_normalized_grid(vec2 pixel, uvec2 extent)
{
    if(extent.x == 0 || extent.y == 0)
        throw std::invalid_argument("Stereo OIDN grid extent must be positive");
    return pixel * (2.0f / vec2(extent)) - 1.0f;
}

inline vec2 normalized_grid_to_pixel(vec2 grid, uvec2 extent)
{
    if(extent.x == 0 || extent.y == 0)
        throw std::invalid_argument("Stereo OIDN grid extent must be positive");
    return (grid + 1.0f) * (0.5f * vec2(extent));
}

inline uvec2 pyramid_extent(uvec2 full_extent, uint32_t divisor)
{
    if(divisor == 0)
        throw std::invalid_argument("Stereo OIDN pyramid divisor must be positive");
    return uvec2(
        full_extent.x / divisor + uint32_t(full_extent.x % divisor != 0),
        full_extent.y / divisor + uint32_t(full_extent.y % divisor != 0)
    );
}

struct surface_sample
{
    uvec2 key = uvec2(0xFFFFFFFFu);
    vec3 world_position = vec3(0.0f);
    vec3 flat_normal = vec3(0.0f, 0.0f, 1.0f);
    float roughness = 1.0f;
    bool valid = true;
};

struct surface_thresholds
{
    float normal_dot = 0.95f;
    float roughness_delta = 0.10f;
    float footprint_scale = 1.5f;
};

inline bool finite(vec3 value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
        std::isfinite(value.z);
}

inline bool same_surface(
    const surface_sample& target,
    const surface_sample& source,
    float target_pixel_footprint,
    const surface_thresholds& thresholds = {}
){
    if(!target.valid || !source.valid ||
       any(notEqual(target.key, source.key)) ||
       !finite(target.world_position) || !finite(source.world_position) ||
       !finite(target.flat_normal) || !finite(source.flat_normal) ||
       !std::isfinite(target.roughness) ||
       !std::isfinite(source.roughness) ||
       !std::isfinite(target_pixel_footprint) ||
       target_pixel_footprint <= 1.0e-10f)
        return false;

    const float target_normal_length = length(target.flat_normal);
    const float source_normal_length = length(source.flat_normal);
    if(!std::isfinite(target_normal_length) ||
       !std::isfinite(source_normal_length) ||
       target_normal_length <= 1.0e-8f ||
       source_normal_length <= 1.0e-8f)
        return false;

    const float normal_dot = dot(
        target.flat_normal / target_normal_length,
        source.flat_normal / source_normal_length
    );
    const float roughness_delta =
        std::abs(target.roughness - source.roughness);
    const float world_delta =
        distance(target.world_position, source.world_position);
    const float world_limit = std::max(
        thresholds.footprint_scale * target_pixel_footprint, 1.0e-8f
    );
    return std::isfinite(normal_dot) && std::isfinite(world_delta) &&
        normal_dot >= thresholds.normal_dot &&
        roughness_delta <= thresholds.roughness_delta &&
        world_delta <= world_limit;
}

struct validated_tap
{
    ivec2 pixel = ivec2(0);
    float raw_weight = 0.0f;
    float weight = 0.0f;
    bool in_bounds = false;
    bool surface_valid = false;
};

struct validated_footprint
{
    std::array<validated_tap, 4> taps{};
    float coverage = 0.0f;
    bool any_valid = false;
    bool all_taps_valid = false;
};

// Validate each bilinear tap independently, discard rejected taps, then
// renormalize only the accepted weights. Validate receives the integer source
// texel and is never called for an out-of-bounds tap.
template<typename Validate>
validated_footprint make_validated_footprint(
    vec2 source_pixel,
    uvec2 extent,
    Validate&& validate
){
    validated_footprint result;
    if(extent.x == 0 || extent.y == 0 ||
       !std::isfinite(source_pixel.x) || !std::isfinite(source_pixel.y) ||
       source_pixel.x < -0.5f || source_pixel.y < -0.5f ||
       source_pixel.x > float(extent.x) + 0.5f ||
       source_pixel.y > float(extent.y) + 0.5f)
        return result;

    const ivec2 base = ivec2(floor(source_pixel - vec2(0.5f)));
    const vec2 fraction = source_pixel - (vec2(base) + 0.5f);
    const std::array<ivec2, 4> offsets = {
        ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1)
    };
    const std::array<float, 4> raw_weights = {
        (1.0f - fraction.x) * (1.0f - fraction.y),
        fraction.x * (1.0f - fraction.y),
        (1.0f - fraction.x) * fraction.y,
        fraction.x * fraction.y
    };

    result.all_taps_valid = true;
    for(size_t i = 0; i < result.taps.size(); ++i)
    {
        validated_tap& tap = result.taps[i];
        tap.pixel = base + offsets[i];
        tap.raw_weight = raw_weights[i];
        tap.in_bounds = stereo_reuse::in_bounds(tap.pixel, extent);
        tap.surface_valid = tap.in_bounds && validate(tap.pixel);
        result.all_taps_valid = result.all_taps_valid && tap.surface_valid;
        if(tap.surface_valid)
            result.coverage += tap.raw_weight;
    }

    constexpr float MIN_COVERAGE = 1.0e-12f;
    result.any_valid = std::isfinite(result.coverage) &&
        result.coverage > MIN_COVERAGE;
    if(result.any_valid)
    {
        for(validated_tap& tap: result.taps)
            tap.weight = tap.surface_valid ?
                tap.raw_weight / result.coverage : 0.0f;
    }
    else
    {
        result.coverage = 0.0f;
        result.all_taps_valid = false;
    }
    return result;
}

template<typename T>
struct depth_candidate
{
    T value{};
    float depth = std::numeric_limits<float>::infinity();
    float weight = 0.0f;
    bool valid = false;
};

template<typename T>
struct depth_winner
{
    T value{};
    float depth = std::numeric_limits<float>::infinity();
    float weight_sum = 0.0f;
    uint32_t contributor_count = 0;
    bool valid = false;
};

// Hard centered-space z winner used by a future eye-to-center splat. Strictly
// nearer candidates occlude farther ones; candidates within depth_epsilon of
// the minimum are averaged by their already-masked bilinear weights.
template<typename T, size_t N>
depth_winner<T> resolve_center_depth(
    const std::array<depth_candidate<T>, N>& candidates,
    float depth_epsilon = 1.0e-6f
){
    depth_winner<T> result;
    if(!std::isfinite(depth_epsilon) || depth_epsilon < 0.0f)
        return result;

    for(const depth_candidate<T>& candidate: candidates)
    {
        if(candidate.valid && std::isfinite(candidate.depth) &&
           candidate.depth >= 0.0f && std::isfinite(candidate.weight) &&
           candidate.weight > 0.0f)
            result.depth = std::min(result.depth, candidate.depth);
    }
    if(!std::isfinite(result.depth)) return result;

    T numerator{};
    bool have_numerator = false;
    for(const depth_candidate<T>& candidate: candidates)
    {
        if(!candidate.valid || !std::isfinite(candidate.depth) ||
           candidate.depth < 0.0f || !std::isfinite(candidate.weight) ||
           candidate.weight <= 0.0f ||
           candidate.depth > result.depth + depth_epsilon)
            continue;
        if(have_numerator)
            numerator += candidate.value * candidate.weight;
        else
        {
            numerator = candidate.value * candidate.weight;
            have_numerator = true;
        }
        result.weight_sum += candidate.weight;
        ++result.contributor_count;
    }
    if(result.weight_sum <= 0.0f) return result;
    result.value = numerator / result.weight_sum;
    result.valid = true;
    return result;
}

}

#endif
