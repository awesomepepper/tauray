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

vec3 equal_area_square_to_sphere(vec2 p)
{
    float u=2*p.x-1,v=2*p.y-1;
    float up=abs(u),vp=abs(v);
    float signed_distance=1-(up+vp);
    float r=1-abs(signed_distance);
    float phi=(r==0?1:(vp-up)/r+1)*float(M_PI)*0.25f;
    float z=std::copysign(1-r*r,signed_distance);
    float cos_phi=std::copysign(cos(phi),u);
    float sin_phi=std::copysign(sin(phi),v);
    float xy=r*sqrt(max(0.0f,2-r*r));
    return vec3(cos_phi*xy,sin_phi*xy,z);
}

vec2 equal_area_sphere_to_square(vec3 d)
{
    d=normalize(d);
    float x=abs(d.x),y=abs(d.y),z=abs(d.z);
    float r=sqrt(max(0.0f,1-z));
    float a=max(x,y),b=min(x,y);
    float phi=a==0?0:atan2(b,a)*(2.0f/float(M_PI));
    if(x<y) phi=1-phi;
    float v=phi*r,u=r-v;
    if(d.z<0) { std::swap(u,v);u=1-u;v=1-v; }
    u=std::copysign(u,d.x);v=std::copysign(v,d.y);
    return 0.5f*vec2(u+1,v+1);
}

namespace
{
vec4 constant_environment_pixel(1.0f);
}

environment_map::environment_map(
    device_mask dev, const std::string& path, projection proj, vec3 factor
): texture(dev, path), factor(factor), proj(proj)
{
    generate_alias_table();
}

environment_map::environment_map(device_mask dev, vec3 factor, projection proj)
: texture(
    dev, uvec2(1), 1, vk::Format::eR32G32B32A32Sfloat,
    sizeof(constant_environment_pixel), &constant_environment_pixel,
    vk::ImageTiling::eOptimal, vk::ImageUsageFlagBits::eSampled,
    vk::ImageLayout::eShaderReadOnlyOptimal
  ), factor(factor), proj(proj)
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
    importance_pipeline.push_constants(cb, int32_t(proj));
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
        // The shader uses an exclusive integer threshold (`random < value`).
        // Scale by the full 2^32 outcome count, not UINT_MAX, otherwise every
        // non-zero primary bucket loses one representable RNG outcome.
        constexpr double outcome_count = 4294967296.0;
        return uint32_t(std::min(
            p * outcome_count,
            double(std::numeric_limits<uint32_t>::max())
        ));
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

    // Write pdfs.
    for(unsigned i = 0; i < pixel_count; ++i)
    {
        unsigned j = alias_table[i].alias_id;
        if(proj == EQUAL_AREA)
        {
            alias_table[i].pdf = normalized_importance[i] / (4.0f * float(M_PI));
            alias_table[i].alias_pdf = normalized_importance[j] / (4.0f * float(M_PI));
        }
        else
        {
            auto texel_solid_angle = [&](unsigned id)
            {
                double y0 = double(id / size.x) / double(size.y);
                double y1 = double(id / size.x + 1) / double(size.y);
                return 2.0 * M_PI *
                    (std::cos(M_PI * y0) - std::cos(M_PI * y1)) /
                    double(size.x);
            };
            double solid_angle_i = texel_solid_angle(i);
            double solid_angle_j = texel_solid_angle(j);
            alias_table[i].pdf = float(
                double(normalized_importance[i]) /
                (double(pixel_count) * solid_angle_i)
            );
            alias_table[i].alias_pdf = float(
                double(normalized_importance[j]) /
                (double(pixel_count) * solid_angle_j)
            );
        }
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
