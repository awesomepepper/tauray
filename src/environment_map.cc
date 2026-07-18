#include "environment_map.hh"
#include "compute_pipeline.hh"
#include "placeholders.hh"
#include "descriptor_set.hh"
#include "misc.hh"
#include "sampler.hh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace tr
{

environment_map::environment_map(
    device_mask dev, const std::string& path, projection proj, vec3 factor
): texture(dev, path), factor(factor), proj(proj)
{
    generate_alias_table();
}

void environment_map::set_factor(vec3 factor)
{
    this->factor = factor;
}

vec3 environment_map::get_factor() const
{
    return factor;
}

environment_map::projection environment_map::get_projection() const
{
    return proj;
}

vk::Buffer environment_map::get_alias_table(size_t device_index) const
{
    return alias_table_buffers[device_index];
}

// Based on CC0 code from https://gist.github.com/juliusikkala/6c8c186f0150fe877a55cee4d266b1b0
void environment_map::generate_alias_table()
{
    alias_table.clear();
    device& dev = *get_mask().begin();
    shader_source src("shader/alias_table_importance.comp");
    push_descriptor_set desc(dev);
    desc.add(src);
    compute_pipeline importance_pipeline(dev);
    importance_pipeline.init(src, {&desc});
    sampler envmap_sampler(dev);
    ivec2 size = texture::get_size();
    unsigned pixel_count = size.x * size.y;
    size_t bytes = sizeof(float) * pixel_count;
    vkm<vk::Buffer> readback_buffer = create_download_buffer(dev, bytes);

    vk::CommandBuffer cb = begin_command_buffer(dev);
    importance_pipeline.bind(cb);
    desc.set_texture("environment", *this, dev.ctx->get_placeholders().default_sampler);
    desc.set_buffer(dev.id, "importances", {{*readback_buffer, 0, VK_WHOLE_SIZE}});
    importance_pipeline.push_descriptors(cb, desc, 0);
    cb.dispatch((size.x+15u)/16u, (size.y+15u)/16u, 1);
    end_command_buffer(dev, cb);

    float* importance = nullptr;
    vmaMapMemory(dev.allocator, readback_buffer.get_allocation(), (void**)&importance);

    double sum_importance = 0;
    for(unsigned i = 0; i < pixel_count; ++i)
    {
        if(std::isfinite(importance[i]) && importance[i] > 0.0f)
            sum_importance += importance[i];
        else
            importance[i] = 0.0f;
    }

    average_luminance = sum_importance;
    std::vector<float> normalized_importance(pixel_count, 1.0f);
    if(std::isfinite(sum_importance) && sum_importance > 0.0)
    {
        double normalization = double(pixel_count) / sum_importance;
        for(unsigned i = 0; i < pixel_count; ++i)
            normalized_importance[i] = float(importance[i] * normalization);
    }

    vmaUnmapMemory(dev.allocator, readback_buffer.get_allocation());

    // Build a Vose alias table. The old sweeping implementation could run
    // past the light-item cursor for high-dynamic-range maps, corrupting the
    // table (or terminating the process) on large environment maps.
    alias_table.resize(pixel_count);
    std::vector<float> alias_weights = normalized_importance;
    std::vector<unsigned> light_items;
    std::vector<unsigned> heavy_items;
    light_items.reserve(pixel_count);
    heavy_items.reserve(pixel_count);

    constexpr uint32_t full_probability =
        std::numeric_limits<uint32_t>::max();
    auto encode_probability = [](float probability)
    {
        double p = std::clamp<double>(probability, 0.0, 1.0);
        return uint32_t(p * std::numeric_limits<uint32_t>::max());
    };

    for(unsigned i = 0; i < pixel_count; ++i)
    {
        alias_table[i] = {i, full_probability, 1.0f, 1.0f};
        if(alias_weights[i] < 1.0f)
            light_items.push_back(i);
        else
            heavy_items.push_back(i);
    }

    while(!light_items.empty() && !heavy_items.empty())
    {
        unsigned light = light_items.back();
        light_items.pop_back();
        unsigned heavy = heavy_items.back();
        heavy_items.pop_back();

        alias_table[light].probability =
            encode_probability(alias_weights[light]);
        alias_table[light].alias_id = heavy;

        alias_weights[heavy] += alias_weights[light] - 1.0f;
        if(alias_weights[heavy] < 1.0f)
            light_items.push_back(heavy);
        else
            heavy_items.push_back(heavy);
    }

    for(unsigned i: light_items)
        alias_table[i] = {i, full_probability, 1.0f, 1.0f};
    for(unsigned i: heavy_items)
        alias_table[i] = {i, full_probability, 1.0f, 1.0f};

    std::vector<float> sin_theta(size.y);
    for(int i = 0; i < size.y; ++i)
        sin_theta[i] = sin((i+0.5f) / float(size.y) * M_PI);
    // Write pdfs.
    for(unsigned i = 0; i < pixel_count; ++i)
    {
        unsigned j = alias_table[i].alias_id;
        alias_table[i].pdf = normalized_importance[i] /
            (2.0f * M_PI * M_PI * sin_theta[i/size.x]);
        alias_table[i].alias_pdf = normalized_importance[j] /
            (2.0f * M_PI * M_PI * sin_theta[j/size.x]);
    }

    alias_table_buffers.init(
        get_mask(),
        [&](device& dev){
            return create_buffer(
                dev,
                vk::BufferCreateInfo{
                    {},
                    sizeof(alias_table_entry) * pixel_count,
                    vk::BufferUsageFlagBits::eStorageBuffer
                },
                VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
                alias_table.data()
            );
        }
    );
}

}
