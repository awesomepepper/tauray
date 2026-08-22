#include "ssc_renderer.hh"
#include "log.hh"
#include <stdexcept>
#include <string>

namespace tr
{

ssc_renderer::ssc_renderer(context& ctx, const options& opt)
: ctx(&ctx), opt(opt), per_view(ctx.get_display_count())
{
    const size_t device_count = ctx.get_devices().size();
    const size_t view_count = ctx.get_display_count();
    const char* renderer_name = this->opt.restir_v1 ?
        "SSC-ReSTIR" : "SSC";
    if(device_count != 1)
    {
        throw std::runtime_error(
            std::string("The ") + renderer_name +
            " renderer requires exactly one selected GPU; got " +
            std::to_string(device_count) + "."
        );
    }
    if(this->opt.restir_v1 && view_count != 1u)
    {
        throw std::runtime_error(
            "The SSC-ReSTIR renderer requires exactly one output view; got " +
            std::to_string(view_count) + "."
        );
    }
    if(!this->opt.restir_v1 && (view_count < 1 || view_count > 2))
    {
        throw std::runtime_error(
            "The SSC renderer supports one or two views; got " +
            std::to_string(view_count) +
            ". Looking Glass and other displays with more than two views "
            "are not supported."
        );
    }
    if(this->opt.restir_v1 &&
       this->opt.ssc_options.projection != camera::PERSPECTIVE)
    {
        throw std::runtime_error(
            "The SSC-ReSTIR renderer requires perspective projection."
        );
    }

    const bool stereo_enabled =
        !this->opt.restir_v1 &&
        this->opt.stereo == stereo_mode::AUTO && view_count == 2;
    if(this->opt.ssc_options.reprojection ==
       ssc_stage::reprojection_mode::SINGLE_PASS)
    {
        if(this->opt.restir_v1)
        {
            TR_WARN(
                "ssc-restir.reprojection-mode=single-pass is an "
                "experimental, non-deterministic performance mode; use "
                "two-pass for correctness and reproducible results."
            );
        }
        else
        {
            TR_WARN(
                "ssc.reprojection-mode=single-pass is an experimental, "
                "non-deterministic performance mode; use two-pass for "
                "correctness and reproducible results."
            );
        }
    }

    device& display_device = ctx.get_display_device();
    scene_update.emplace(device_mask(display_device), this->opt.scene_options);
    this->opt.post_process.active_viewport_count =
        uint32_t(view_count);
    post_processing.emplace(
        display_device,
        *scene_update,
        ctx.get_size(),
        this->opt.post_process
    );

    gbuffer_spec gs;
    gs.color_present = true;
    gs.color_format = vk::Format::eR32G32B32A32Sfloat;
    // SSC resolves the surface represented by the nearest stable hit into
    // Tauray's normal feature-buffer contract. This keeps the standard
    // temporal/SVGF consumers usable without mutating the native cache.
    gs.diffuse_present = true;
    gs.reflection_present = true;
    gs.albedo_present = true;
    gs.material_present = true;
    gs.normal_present = true;
    gs.pos_present = true;
    gs.screen_motion_present = true;
    gs.instance_id_present = true;
    gs.linear_depth_present = true;
    gs.emission_present = true;
    // A color-format depth image is used because SSC writes it from compute.
    // It still carries Tauray's projected depth semantic and is sampleable by
    // TAA's optional edge-dilation path.
    gs.depth_present = true;
    gs.depth_format = vk::Format::eR32Sfloat;
    post_processing->set_gbuffer_spec(gs);

    const vk::ImageUsageFlags feature_usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eSampled;
    gs.set_all_usage(feature_usage);

    native_gbuffer.reset(
        display_device,
        ctx.get_size(),
        uint32_t(view_count)
    );
    native_gbuffer.add(gs, vk::ImageLayout::eGeneral);

    for(size_t i = 0; i < view_count; ++i)
    {
        gbuffer_target target = native_gbuffer.get_layer_target(
            display_device.id,
            uint32_t(i)
        );
        ssc_stage::options view_opt = this->opt.ssc_options;
        view_opt.camera_index = int(i);
        view_opt.view_count = uint32_t(view_count);
        per_view[i].ssc.emplace(
            display_device,
            *scene_update,
            target,
            view_opt
        );
    }

    gbuffer_texture* color_source = &native_gbuffer;
    if(stereo_enabled)
    {
        fused_gbuffer.emplace();
        fused_gbuffer->reset(
            display_device,
            ctx.get_size(),
            uint32_t(view_count)
        );
        gbuffer_spec fused_spec;
        fused_spec.color_present = true;
        fused_spec.color_format = vk::Format::eR32G32B32A32Sfloat;
        fused_spec.color_usage = feature_usage;
        fused_gbuffer->add(fused_spec, vk::ImageLayout::eGeneral);

        gbuffer_target left = fused_gbuffer->get_layer_target(
            display_device.id,
            0
        );
        gbuffer_target right = fused_gbuffer->get_layer_target(
            display_device.id,
            1
        );

        ssc_stereo_stage::options stereo_opt;
        stereo_opt.sharpness = this->opt.stereo_sharpness;
        stereo_opt.depth_epsilon = this->opt.ssc_options.edge_epsilon;
        stereo_opt.debug_stats = this->opt.ssc_options.debug_stats;
        stereo = std::make_unique<ssc_stereo_stage>(
            display_device,
            *scene_update,
            *per_view[0].ssc,
            *per_view[1].ssc,
            left.color,
            right.color,
            stereo_opt
        );
        color_source = &*fused_gbuffer;
    }

    // Stereo fusion writes color to a separate immutable-output texture;
    // surface features continue to come from the native per-eye resolve.
    gbuffer_target display_target = native_gbuffer.get_array_target(
        display_device.id
    );
    display_target.color =
        color_source->get_array_target(display_device.id).color;
    display_target.set_layout(vk::ImageLayout::eGeneral);
    post_processing->set_display(display_target);
}

ssc_renderer::~ssc_renderer()
{
    ctx->sync();
}

void ssc_renderer::validate_camera_configuration(scene& s) const
{
    const std::vector<entity> cameras = get_sorted_cameras(s);
    if(opt.restir_v1 && cameras.size() != 1u)
    {
        throw std::runtime_error(
            "The SSC-ReSTIR renderer requires exactly one enabled camera; "
            "got " + std::to_string(cameras.size()) + "."
        );
    }
    if(cameras.size() != per_view.size())
    {
        throw std::runtime_error(
            "The SSC renderer requires exactly one enabled camera per "
            "output view; got " + std::to_string(cameras.size()) +
            " enabled cameras for " + std::to_string(per_view.size()) +
            " views."
        );
    }
    for(entity camera_id: cameras)
    {
        const camera::projection_type projection =
            s.get<camera>(camera_id)->get_projection_type();
        if(opt.restir_v1 && projection != camera::PERSPECTIVE)
        {
            throw std::runtime_error(
                "The SSC-ReSTIR renderer requires a perspective camera."
            );
        }
        if(!opt.restir_v1 && projection == camera::ORTHOGRAPHIC)
        {
            throw std::runtime_error(
                "The SSC renderer does not support orthographic cameras. "
                "Stable-hit validation currently requires a shared camera "
                "origin; use perspective or equirectangular projection."
            );
        }
        if(projection != opt.ssc_options.projection)
        {
            throw std::runtime_error(
                "The SSC camera projection type changed after renderer "
                "creation; recreate the renderer before continuing."
            );
        }
    }
}

void ssc_renderer::set_scene(scene* s)
{
    validate_camera_configuration(*s);
    scene_update->set_scene(s);
    scene_changes_initialized = false;
    for(auto& pv: per_view)
    {
        pv.ssc->invalidate_history(
            ssc_stage::history_reset_reason::HARD
        );
    }
}

void ssc_renderer::render()
{
    validate_camera_configuration(*scene_update->get_scene());
    dependencies display_deps(ctx->begin_frame());
    dependencies deps = scene_update->run(last_frame_deps);
    last_frame_deps.clear();
    deps.concat(post_processing->get_gbuffer_write_dependencies());

    const scene_stage::change_counters current_changes =
        scene_update->get_change_counters();
    if(scene_changes_initialized)
    {
        const bool geometry_changed =
            current_changes.geometry != scene_changes.geometry;
        const bool camera_changed =
            current_changes.camera != scene_changes.camera;
        const bool radiance_changed =
            current_changes.material != scene_changes.material ||
            current_changes.light != scene_changes.light ||
            current_changes.envmap != scene_changes.envmap;
        // V1 does not yet bind the previous TLAS/vertex state required for a
        // true temporal ReSTIR shift on moving geometry. Invalidate only the
        // proposal state: cached correspondence/radiance and the frozen
        // shading-update formula remain intact.
        const bool geometry_motion =
            opt.restir_v1 &&
            scene_update->has_geometry_motion_this_frame();

        if(geometry_changed || camera_changed)
        {
            if(opt.ssc_options.debug_stats)
            {
                TR_LOG(
                    "SSC_INVALIDATE reason=",
                    camera_changed ? "camera" : "geometry",
                    " mode=hard"
                );
            }
            for(auto& pv: per_view)
            {
                pv.ssc->invalidate_history(
                    ssc_stage::history_reset_reason::HARD
                );
            }
        }
        else if(radiance_changed)
        {
            if(opt.ssc_options.debug_stats)
            {
                TR_LOG(
                    "SSC_INVALIDATE reason=",
                    "shading",
                    " mode=radiance-only"
                );
            }
            for(auto& pv: per_view)
            {
                pv.ssc->invalidate_history(
                    ssc_stage::history_reset_reason::RADIANCE_ONLY
                );
            }
        }
        else if(geometry_motion)
        {
            if(opt.ssc_options.debug_stats)
            {
                TR_LOG(
                    "SSC_INVALIDATE reason=geometry-motion ",
                    "mode=reservoir-only"
                );
            }
            for(auto& pv: per_view)
            {
                pv.ssc->invalidate_history(
                    ssc_stage::history_reset_reason::RESERVOIR_ONLY
                );
            }
        }
    }
    else
    {
        // set_scene() already requested a hard reset. Capture the counters
        // produced by the first real upload without treating that upload as a
        // second discontinuity.
        scene_changes_initialized = true;
    }
    scene_changes = current_changes;

    for(auto& pv: per_view)
        deps = pv.ssc->run(deps);

    if(stereo)
        deps = stereo->run(deps);

    display_deps.concat(deps);
    display_deps = post_processing->render(display_deps);

    // Cache parity and the native/fused outputs are shared across frames.
    // Waiting for tonemap as well as SSC/stereo prevents the next frame from
    // overwriting an image while the previous frame is still sampling it.
    last_frame_deps.concat(display_deps);
    ctx->end_frame(display_deps);
}

void ssc_renderer::reset_accumulation(bool reset_sample_counter)
{
    for(auto& pv: per_view)
    {
        // SSC owns persistent temporal state. The stage deliberately treats
        // renderer-level accumulation resets as a no-op, including requests
        // to reset the sample counter; explicit history invalidation is
        // handled separately by set_scene().
        pv.ssc->reset_accumulation(reset_sample_counter);
    }
}

}
