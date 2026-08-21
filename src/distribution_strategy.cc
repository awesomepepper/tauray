#include "distribution_strategy.hh"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tr
{

uvec2 get_distribution_target_size(const distribution_params& params)
{
    if(params.primary) return params.size;
    else
    {
        switch(params.strategy)
        {
        case DISTRIBUTION_SHUFFLED_STRIPS:
            return uvec2(
                params.size.x,
                max(
                    params.count / params.size.x +
                        unsigned(params.count % params.size.x != 0),
                    1u
                )
            );
        default:
            {
                uvec2 size = get_distribution_render_size(params);
                // Vulkan images and copy regions cannot have a zero extent.
                // Empty device partitions still get one unused backing row;
                // their ray dispatch is skipped and stitching ignores it.
                size.y = max(size.y, 1u);
                return size;
            }
        }
    }
}

uvec2 get_distribution_target_max_size(const distribution_params& params)
{
    switch(params.strategy)
    {
    // Add a case for each dynamically resizable distribution strategy!
    case DISTRIBUTION_SHUFFLED_STRIPS:
        return uvec2(params.size.x, params.size.y);
    default:
        return get_distribution_target_size(params);
    }
}

uvec2 get_distribution_render_size(const distribution_params& params)
{
    switch(params.strategy)
    {
    case DISTRIBUTION_DUPLICATE:
        return params.size;
    case DISTRIBUTION_SCANLINE:
        if(params.count == 0)
            throw std::invalid_argument(
                "Scanline distribution requires at least one device."
            );
        if(params.index >= params.size.y)
            return uvec2(params.size.x, 0);
        {
            unsigned remaining = params.size.y - params.index;
            return uvec2(
                params.size.x,
                remaining / params.count +
                    unsigned(remaining % params.count != 0)
            );
        }
    case DISTRIBUTION_SHUFFLED_STRIPS:
        return uvec2(params.count, 1);
    }
    assert(false);
    return uvec2(0);
}

uvec2 get_ray_count(const distribution_params& params)
{
    switch(params.strategy)
    {
    default:
        return get_distribution_render_size(params);
    case DISTRIBUTION_SHUFFLED_STRIPS:
        return uvec2(params.count, 1);
    }
}

unsigned calculate_shuffled_strips_b(uvec2 size)
{
    uint64_t n = uint64_t(size.x) * uint64_t(size.y);
    unsigned b = 31;
    while((n >> b) < 128 && b > 0)
        b--;
    return b;
}

//distribution.count = device perf coefficient * number of regions * region size
//distribution.index = index of the first pixel to permute before rendering it
size_t get_region_size(size_t image_size, unsigned int b) //1 dimension size of a region (which is a strip)
{
    if(b >= std::numeric_limits<size_t>::digits)
        throw std::overflow_error("Shuffled-strips region count is too large.");
    size_t n_regions = size_t{1} << b;
    return image_size / n_regions + size_t(image_size % n_regions != 0);
}

unsigned calculate_shuffled_strips_pixels_per_device(uvec2 size, double max_ratio)
{
    unsigned b = calculate_shuffled_strips_b(size);
    size_t image_size = size_t(size.x) * size_t(size.y);
    size_t region_count = size_t{1} << b;
    double pixels = std::ceil(
        max_ratio * double(get_region_size(image_size, b)) *
        double(region_count)
    );
    if(!std::isfinite(pixels) || pixels < 0.0 ||
       pixels > std::numeric_limits<unsigned>::max())
    {
        throw std::overflow_error(
            "Shuffled-strips pixel count does not fit in distribution data."
        );
    }
    return unsigned(pixels);
}

distribution_params get_device_distribution_params(
    uvec2 full_image_size,
    distribution_strategy strategy,
    double workload_offset,
    double workload_size,
    unsigned device_index,
    unsigned device_count,
    bool primary
){
    if(full_image_size.x == 0 || full_image_size.y == 0)
        throw std::invalid_argument(
            "Rendering distribution requires a non-empty image."
        );
    if(device_count == 0 || device_index >= device_count)
        throw std::invalid_argument("Invalid rendering distribution device index.");

    distribution_params d;
    d.strategy = strategy;

    switch(strategy)
    {
    case DISTRIBUTION_DUPLICATE:
    case DISTRIBUTION_SCANLINE:
        d.size = full_image_size;
        d.index = device_index;
        d.count = device_count;
        d.primary = primary;
        break;
    case DISTRIBUTION_SHUFFLED_STRIPS:
        {
            if(!std::isfinite(workload_offset) ||
               !std::isfinite(workload_size) ||
               workload_offset < 0.0 || workload_offset > 1.0 ||
               workload_size < 0.0 ||
               workload_size > 1.0 - workload_offset + 1e-12)
            {
                throw std::invalid_argument(
                    "Shuffled-strips workload interval must lie in [0, 1]."
                );
            }
            double workload_end = min(workload_offset + workload_size, 1.0);
            unsigned pixel_count_before = calculate_shuffled_strips_pixels_per_device(
                full_image_size,
                workload_offset
            );
            unsigned pixel_count_after = calculate_shuffled_strips_pixels_per_device(
                full_image_size,
                workload_end
            );
            unsigned pixel_count = pixel_count_after - pixel_count_before;

            d.size = full_image_size;
            d.index = pixel_count_before;
            d.count = pixel_count;
            d.primary = primary;
        }
        break;
    }
    return d;
}

}
