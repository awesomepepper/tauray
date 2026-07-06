#include "ssc_renderer.hh"

namespace tr
{

ssc_renderer::ssc_renderer(context& ctx, const options& opt)
: ctx(&ctx), opt(opt), per_view(ctx.get_display_count())
{
    device& display_device = ctx.get_display_device();

    scene_update.emplace(device_mask(display_device), this->opt.scene_options);

    gbuffer_spec gs;
    gs.color_present = true;
    gs.color_format = vk::Format::eR32G32B32A32Sfloat;
    gs.color_usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eSampled;

    current_gbuffer.reset(display_device, ctx.get_size(), uint32_t(ctx.get_display_count()));
    current_gbuffer.add(gs, vk::ImageLayout::eGeneral);

    for(size_t i = 0; i < ctx.get_display_count(); ++i)
    {
        gbuffer_target target = current_gbuffer.get_layer_target(display_device.id, uint32_t(i));
        ssc_stage::options view_opt = this->opt.ssc_options;
        view_opt.camera_index = int(i);
        per_view[i].ssc.emplace(display_device, *scene_update, target.color, view_opt);
    }

    gbuffer_target array_target = current_gbuffer.get_array_target(display_device.id);
    render_target tonemap_input = array_target.color;
    tonemap_input.layout = vk::ImageLayout::eGeneral;
    std::vector<render_target> display = ctx.get_array_render_target();
    this->opt.tonemap_options.transition_output_layout = true;
    tonemap.emplace(display_device, tonemap_input, display, this->opt.tonemap_options);
}

void ssc_renderer::set_scene(scene* s)
{
    scene_update->set_scene(s);
}

void ssc_renderer::render()
{
    dependencies display_deps(ctx->begin_frame());

    dependencies deps = scene_update->run(display_deps);

    for(auto& pv: per_view)
        deps = pv.ssc->run(deps);

    deps = tonemap->run(deps);
    ctx->end_frame(deps);
}

void ssc_renderer::reset_accumulation(bool reset_sample_counter)
{
    for(auto& pv: per_view)
        pv.ssc->reset_accumulation(reset_sample_counter);
}

}
