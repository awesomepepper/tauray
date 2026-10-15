#include "gbuffer_copy_stage.hh"
#include "misc.hh"

namespace tr
{

gbuffer_copy_stage::gbuffer_copy_stage(
    device& dev,
    gbuffer_target& in,
    gbuffer_target& out,
    int force_input_layer,
    int force_output_layer
): single_device_stage(dev), copy_timer(dev, "copy gbuffer")
{
    // All attachments are independent. Batch their transitions so cache
    // dependencies are established once before and once after the copies.
    std::vector<vk::ImageMemoryBarrier> before, after;
    vk::PipelineStageFlags before_src{}, before_dst{}, after_src{}, after_dst{};
    auto add_transition = [&](render_target& target, vk::ImageLayout src,
        vk::ImageLayout dst, int layer, auto& barriers, auto& src_stages,
        auto& dst_stages)
    {
        if(src == dst) return;
        vk::ImageMemoryBarrier barrier{
            {}, {}, src, dst, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            target.image, {deduce_aspect_mask(target.format), 0, 1,
                layer >= 0 ? uint32_t(layer) : target.base_layer,
                layer >= 0 ? 1u : target.layer_count}
        };
        vk::PipelineStageFlags src_stage, dst_stage;
        deduce_layout_access_stage(src, barrier.srcAccessMask, src_stage);
        deduce_layout_access_stage(dst, barrier.dstAccessMask, dst_stage);
        src_stages |= src_stage;
        dst_stages |= dst_stage;
        barriers.push_back(barrier);
    };
    in.visit([&](render_target& target){
        add_transition(target, target.layout, vk::ImageLayout::eTransferSrcOptimal,
            force_input_layer, before, before_src, before_dst);
        add_transition(target, vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::eGeneral,
            force_input_layer, after, after_src, after_dst);
    });
    out.visit([&](render_target& target){
        add_transition(target, vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
            force_output_layer, before, before_src, before_dst);
        add_transition(target, vk::ImageLayout::eTransferDstOptimal, vk::ImageLayout::eGeneral,
            force_output_layer, after, after_src, after_dst);
    });
    for(size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
    {
        vk::CommandBuffer cb = begin_compute();
        copy_timer.begin(cb, dev.id, i);

        if(!before.empty())
            cb.pipelineBarrier(before_src, before_dst, {}, {}, {}, before);

        for(size_t j = 0; j < MAX_GBUFFER_ENTRIES; ++j)
        {
            if(!out[j] || !in[j]) continue;
            uvec3 size = uvec3(in[j].size, 1);
            cb.copyImage(
                in[j].image,
                vk::ImageLayout::eTransferSrcOptimal,
                out[j].image,
                vk::ImageLayout::eTransferDstOptimal,
                vk::ImageCopy(
                    force_input_layer >= 0 ? vk::ImageSubresourceLayers(
                        deduce_aspect_mask(in[j].format),
                        0, force_input_layer, 1
                    ) : in[j].get_layers(),
                    {0,0,0},
                    force_output_layer >= 0 ? vk::ImageSubresourceLayers(
                        deduce_aspect_mask(out[j].format),
                        0, force_output_layer, 1
                    ) : out[j].get_layers(),
                    {0,0,0},
                    {size.x, size.y, size.z}
                )
            );
        }

        if(!after.empty())
            cb.pipelineBarrier(after_src, after_dst, {}, {}, {}, after);

        copy_timer.end(cb, dev.id, i);
        end_compute(cb, i);
    }
    in.visit([&](render_target& target){
        target.layout = vk::ImageLayout::eGeneral;
    });
    out.visit([&](render_target& target){
        target.layout = vk::ImageLayout::eGeneral;
    });
}

}
