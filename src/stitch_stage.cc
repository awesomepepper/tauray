#include "stitch_stage.hh"
#include "misc.hh"
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
using namespace tr;

namespace scanline
{
    shader_source load_source() { return {"shader/stitch_scanline.comp"}; }

    struct push_constant_buffer
    {
        puvec2 size;
        int device_count;
        int primary_index;
        int subimage_count;
        int subimage_index;
        float blend_ratio;
    };
}

namespace shuffled_strips
{
    shader_source load_source() { return {"shader/stitch_shuffled_strips.comp"}; }

    struct push_constant_buffer
    {
        puvec2 size;
        int start_p_offset;
        int count;
        unsigned int input_img_id;
        unsigned int output_img_id;
        unsigned int shuffled_strips_b;
        float blend_ratio;
    };
}

shader_source load_source(distribution_strategy s)
{
    switch(s)
    {
    case distribution_strategy::DISTRIBUTION_DUPLICATE:
        return scanline::load_source();
        break;
    case distribution_strategy::DISTRIBUTION_SCANLINE:
        return scanline::load_source();
        break;
    case distribution_strategy::DISTRIBUTION_SHUFFLED_STRIPS:
        return shuffled_strips::load_source();
        break;
    default:
        return scanline::load_source();
        break;
    }
}

}

namespace tr
{

stitch_stage::stitch_stage(
    device& dev,
    uvec2 size,
    const std::vector<gbuffer_target>& images,
    const std::vector<distribution_params>& params,
    const options& opt
):  single_device_stage(dev),
    io_set(dev),
    comp(dev),
    opt(opt),
    size(size),
    blend_ratio(1),
    images(images),
    params(params),
    stitch_timer(dev, "stitch (" + std::to_string(opt.active_viewport_count) + " viewports)")
{
    if(images.size() < 2 || params.size() != images.size())
    {
        throw std::invalid_argument(
            "Stitching requires matching image and distribution lists for "
            "at least two devices."
        );
    }
    if(!dev.feats.shaderStorageImageReadWithoutFormat ||
       !dev.feats.shaderStorageImageWriteWithoutFormat)
    {
        throw std::runtime_error(
            "Mixed-format G-buffer stitching requires storage-image reads "
            "and writes without format support."
        );
    }
    size_t primary_count = 0;
    for(const distribution_params& param: params)
        primary_count += param.primary ? 1u : 0u;
    if(primary_count != 1)
        throw std::invalid_argument(
            "Stitching requires exactly one primary device."
        );

    for(size_t entry = 0; entry < MAX_GBUFFER_ENTRIES; ++entry)
    {
        const render_target& reference = images.front()[entry];
        for(size_t image = 1; image < images.size(); ++image)
        {
            const render_target& candidate = images[image][entry];
            if(bool(reference) != bool(candidate) ||
               (reference && reference.format != candidate.format))
            {
                throw std::invalid_argument(
                    "All stitched G-buffers must contain the same entries "
                    "with matching formats."
                );
            }
        }
        if(reference &&
           !get_storage_image_format_qualifier(reference.format))
        {
            throw std::invalid_argument(
                "Stitching encountered an unsupported G-buffer format."
            );
        }
    }

#define TR_GBUFFER_ENTRY(name, ...) \
    if(images.front().name) \
    { \
        constexpr std::string_view entry_name = #name; \
        blendable_entries.push_back( \
            entry_name == "color" || entry_name == "diffuse" || \
            entry_name == "reflection" || entry_name == "irradiance" || \
            entry_name == "diffuse_only" || entry_name == "emission" \
        ); \
    }
    TR_GBUFFER_ENTRIES
#undef TR_GBUFFER_ENTRY

    // Bind descriptors
    std::vector<vk::DescriptorImageInfo> input_images;
    std::vector<vk::DescriptorImageInfo> output_images;

    for(size_t j = 0; j < images.size(); ++j)
    {
        auto* target_vec = params[j].primary ?
            &output_images : &input_images;

        images[j].visit([&](const render_target& img){
            target_vec->push_back({{}, img.view, vk::ImageLayout::eGeneral});
        });
    }

    io_set.add("input_images", {
        0, vk::DescriptorType::eStorageImage,
        (uint32_t)(images[0].entry_count()*(images.size()-1)),
        vk::ShaderStageFlagBits::eAll, nullptr}
    );
    io_set.add("output_images", {
        1, vk::DescriptorType::eStorageImage,
        (uint32_t)(images[0].entry_count()),
        vk::ShaderStageFlagBits::eAll, nullptr}
    );
    comp.init(load_source(opt.strategy), {&io_set});

    io_set.reset(dev.id, 1);
    io_set.set_image(dev.id, 0, "input_images", std::move(input_images));
    io_set.set_image(dev.id, 0, "output_images", std::move(output_images));
    record_commands();
}

void stitch_stage::set_blend_ratio(float blend_ratio)
{
    this->blend_ratio = blend_ratio;
}

void stitch_stage::set_distribution_params(
    const std::vector<distribution_params>& params
){
    this->params = params;
}

void stitch_stage::refresh_params()
{
    record_commands();
}

void stitch_stage::record_commands()
{
    clear_commands();
    uint32_t primary_index = 0;
    while(!params[primary_index].primary)
        primary_index++;

    for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
    {
        // Record command buffer
        vk::CommandBuffer cb = begin_compute();
        stitch_timer.begin(cb, dev->id, i);

        comp.bind(cb);
        comp.set_descriptors(cb, io_set, 0, 0);

        int subimage_index = 0;
        switch(opt.strategy)
        {
        case distribution_strategy::DISTRIBUTION_SHUFFLED_STRIPS:
            {
                shuffled_strips::push_constant_buffer control;
                control.size = size;
                control.input_img_id = 0;
                control.output_img_id = 0;
                control.shuffled_strips_b = calculate_shuffled_strips_b(size);
                control.blend_ratio = blend_ratio;

                for(size_t img_idx = 0; img_idx < images.size(); ++img_idx)
                {
                    control.output_img_id = 0;
                    control.start_p_offset = params[img_idx].index;
                    control.count = params[img_idx].count;

                    if(img_idx != primary_index)
                    {
                        images[img_idx].visit([&](const render_target&){
                            control.blend_ratio =
                                blendable_entries[control.output_img_id] ?
                                blend_ratio : 1.0f;
                            comp.push_constants(cb, control);
                            unsigned int wg = (control.count+255)/256;
                            cb.dispatch(wg, 1, opt.active_viewport_count);
                            control.input_img_id++;
                            control.output_img_id++;
                        });
                    }
                }
            }
            break;
        default :
            images[0].visit([&](const render_target&){
                scanline::push_constant_buffer control;
                control.size = size;
                control.device_count = images.size();
                control.primary_index = primary_index;
                control.subimage_count = images[0].entry_count();
                control.subimage_index = subimage_index++;
                control.blend_ratio =
                    blendable_entries[control.subimage_index] ?
                    blend_ratio : 1.0f;

                comp.push_constants(cb, control);

                uint32_t max_subimage_height = uint32_t(
                    (size_t(size.y) + images.size() - 1) / images.size()
                );
                uvec2 wg =
                    (uvec2(size.x, max_subimage_height) + 15u) / 16u;
                cb.dispatch(wg.x, wg.y, (images.size()-1)*opt.active_viewport_count );
            });
            break;
        }

        stitch_timer.end(cb, dev->id, i);
        end_compute(cb, i);
    }
}

}
