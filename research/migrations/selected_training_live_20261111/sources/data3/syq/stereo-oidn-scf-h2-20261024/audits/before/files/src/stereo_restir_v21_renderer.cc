#include "stereo_restir_v21_renderer.hh"

#include "camera.hh"
#include "log.hh"
#include "scene.hh"

#include <cmath>
#include <cstdlib>
#include <chrono>

namespace tr
{

stereo_restir_v21_renderer::stereo_restir_v21_renderer(
    context& ctx,
    const options& opt
):  ctx(&ctx), render_device(nullptr), opt(opt)
{
    if(ctx.get_display_count() != 2)
        throw std::runtime_error("Stereo ReSTIR PT v2.1 requires exactly two views");
    if(ctx.get_devices().size() != 1)
        throw std::runtime_error("Stereo ReSTIR PT v2.1 currently requires one GPU");

    render_device = &ctx.get_devices().front();
    if(render_device->id != ctx.get_display_device().id)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 requires rendering on the display GPU"
        );
    }
    if(this->opt.restir_options.accumulate ||
       this->opt.restir_options.demodulated_output ||
       this->opt.restir_options.shade_all_explicit_lights)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 does not support accumulation, SVGF, "
            "or raster-hybrid rendering"
        );
    }

    this->opt.restir_options.shift_map = restir_stage::HYBRID_SHIFT;
    this->opt.restir_options.max_bounces =
        max(this->opt.restir_options.max_bounces, 1u);
    this->opt.restir_options.demodulated_output = false;
    this->opt.restir_options.accumulate = false;
    this->opt.restir_options.shade_all_explicit_lights = false;
    this->opt.restir_options.shade_fake_indirect = false;

    if(!this->opt.restir_options.assume_unchanged_acceleration_structures)
        this->opt.scene_options.track_prev_tlas = true;
    if(ctx.has_validation() && this->opt.scene_options.track_prev_tlas)
    {
        TR_WARN(
            "Vulkan validation layers cannot safely copy the previous TLAS; "
            "Stereo ReSTIR PT v2.1 will assume unchanged acceleration structures."
        );
        this->opt.scene_options.track_prev_tlas = false;
        this->opt.restir_options.assume_unchanged_acceleration_structures = true;
    }

    gbuffer_spec current_spec;
    current_spec.color_present = true;
    current_spec.emission_present = true;
    current_spec.depth_present = true;
    current_spec.albedo_present = true;
    current_spec.material_present = true;
    current_spec.normal_present = true;
    current_spec.screen_motion_present = true;
    current_spec.flat_normal_present = true;
    current_spec.curvature_present = true;
    current_spec.temporal_gradient_present = true;
    current_spec.confidence_present = true;
    current_spec.surface_key_present = true;

    vk::ImageUsageFlags image_usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eSampled |
        vk::ImageUsageFlagBits::eColorAttachment;
    current_spec.set_all_usage(image_usage);
    current_spec.depth_usage =
        vk::ImageUsageFlagBits::eDepthStencilAttachment |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eSampled;

    gbuffer_spec previous_spec = current_spec;
    previous_spec.surface_key_present = false;

    current_gbuffer.reset(*render_device, ctx.get_size(), 2);
    current_gbuffer.add(current_spec, vk::ImageLayout::eGeneral);
    previous_gbuffer.reset(*render_device, ctx.get_size(), 2);
    previous_gbuffer.add(previous_spec, vk::ImageLayout::eGeneral);

    scene_update.emplace(device_mask(*render_device), this->opt.scene_options);

    bool has_taa = this->opt.taa_options.has_value();
    if(has_taa)
    {
        taa_input_target.emplace(
            *render_device, ctx.get_size(), 2,
            vk::Format::eR16G16B16A16Sfloat,
            0, nullptr, vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage |
                vk::ImageUsageFlagBits::eTransferSrc |
                vk::ImageUsageFlagBits::eSampled,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    }
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        gbuffer_target current =
            current_gbuffer.get_layer_target(render_device->id, eye);
        gbuffer_target previous =
            previous_gbuffer.get_layer_target(render_device->id, eye);
        view_buffers[eye] = current;

        per_view[eye].envmap.emplace(
            *render_device, *scene_update, current.color, eye
        );

        raster_stage::options raster_opt;
        raster_opt.clear_color = false;
        raster_opt.clear_depth = true;
        raster_opt.sample_shading = false;
        raster_opt.filter = this->opt.sm_filter;
        raster_opt.use_probe_visibility = false;
        raster_opt.sh_order = 0;
        raster_opt.estimate_indirect = false;
        // COLOR is intentionally detached while surface_key occupies one MRT;
        // location zero is therefore not an alpha color output.
        raster_opt.force_alpha_to_coverage = false;
        raster_opt.base_camera_index = eye;
        raster_opt.output_layout = vk::ImageLayout::eGeneral;
        raster_opt.estimate_direct = false;

        render_target color = current.color;
        render_target temporal_gradient = current.temporal_gradient;
        render_target confidence = current.confidence;
        current.color = {};
        current.temporal_gradient = {};
        current.confidence = {};
        per_view[eye].gbuffer_rasterizer.emplace(
            *render_device, *scene_update, current, raster_opt
        );
        current.color = color;
        current.temporal_gradient = temporal_gradient;
        current.confidence = confidence;

        restir_stage::options native_opt = this->opt.restir_options;
        native_opt.camera_index = eye;
        native_opt.timer_prefix = eye == 0 ?
            "restir native left" : "restir native right";
        native_opt.expect_taa_jitter = has_taa;
        per_view[eye].restir.emplace(
            *render_device, *scene_update, current, previous, native_opt
        );
    }

    if(this->opt.stereo_reuse || !this->opt.stats_output.empty() ||
       !this->opt.status_output.empty())
    {
        stereo_restir_v21_stage::options stereo_opt;
        stereo_opt.native = this->opt.restir_options;
        stereo_opt.stereo_reuse = this->opt.stereo_reuse;
        // Presence of this environment variable is a regression-test hook.
        // It is intentionally not part of the renderer configuration surface:
        // production behavior always uses the documented L<-R, R<-L order.
        const char* reverse_fusion_order =
            std::getenv("TAURAY_STEREO_V21_REVERSE_FUSION_ORDER");
        stereo_opt.reverse_fusion_order = reverse_fusion_order &&
            reverse_fusion_order[0] != '\0' && reverse_fusion_order[0] != '0';
        stereo_opt.stats_output = this->opt.stats_output;
        stereo_opt.status_output = this->opt.status_output;
        stereo_opt.global_seed = this->opt.global_seed;
        stereo_opt.recentering_distance = this->opt.recentering_distance;
        stereo.emplace(
            *render_device, *scene_update,
            view_buffers[0], view_buffers[1],
            *per_view[0].restir, *per_view[1].restir,
            stereo_opt
        );
    }

    std::vector<render_target> display = ctx.get_array_render_target();
    gbuffer_target current_array =
        current_gbuffer.get_array_target(render_device->id);
    if(const char* path = std::getenv("TAURAY_SCF_SOCKET"))
    {
        if(has_taa || this->opt.wskp_options)
            throw std::runtime_error("SCF benchmark excludes TAA/other denoisers");
        scf_live.emplace(*render_device, current_array, path);
    }
    if(const char* path = std::getenv("TAURAY_FRAME_TIMING"))
    {
        frame_timing.open(path, std::ios::out | std::ios::app);
        if(!frame_timing) throw std::runtime_error("Cannot open frame timing");
    }
    // Capture is deliberately independent of stereo_reuse. With reuse off,
    // this records the two immutable native-eye results at the same pipeline
    // boundary used by stereo experiments.
    if(this->opt.capture_options)
    {
        capture.emplace(
            *render_device, current_array, *this->opt.capture_options
        );
    }
    if(this->opt.wskp_options)
    {
        gbuffer_target previous_array =
            previous_gbuffer.get_array_target(render_device->id);
        wskp_stage::options wskp_opt = *this->opt.wskp_options;
        wskp_opt.screen_space_geometry = true;
        wskp_opt.screen_space_depth = true;
        wskp_opt.radiance_albedo_input = true;
        wskp.emplace(
            *render_device, current_array, previous_array, wskp_opt
        );
    }
    if(has_taa)
    {
        render_target taa_target =
            taa_input_target->get_array_render_target(render_device->id);
        tonemap_stage::options tonemap_opt = this->opt.tonemap_options;
        // This is an internal tonemap -> TAA hand-off, not a display target.
        // One two-layer dispatch owns the destination layout and leaves it in
        // General for the shared TAA stage's sampled-input transition.
        tonemap_opt.transition_output_layout = false;
        tonemap_opt.output_image_layout = vk::ImageLayout::eGeneral;
        tonemap.emplace(
            *render_device, current_array.color, taa_target, tonemap_opt
        );
    }
    else
    {
        // A single two-layer tonemap dispatch must own the display transition.
        // Two per-eye stages would each transition the full array from
        // Undefined, making the first eye's output undefined after the second.
        tonemap_stage::options tonemap_opt = this->opt.tonemap_options;
        tonemap_opt.transition_output_layout = true;
        tonemap.emplace(
            *render_device, current_array.color, display, tonemap_opt
        );
    }

    for(unsigned eye = 0; eye < 2; ++eye)
    {
        gbuffer_target copy_current =
            current_gbuffer.get_array_target(render_device->id);
        gbuffer_target copy_previous =
            previous_gbuffer.get_array_target(render_device->id);
        copy_current.color = {};
        copy_current.screen_motion = {};
        copy_current.temporal_gradient = {};
        copy_current.confidence = {};
        copy_current.emission = {};
        copy_current.surface_key = {};
        copy_previous.color = {};
        copy_previous.screen_motion = {};
        copy_previous.temporal_gradient = {};
        copy_previous.confidence = {};
        copy_previous.emission = {};
        per_view[eye].copy.emplace(
            *render_device, copy_current, copy_previous, eye, eye
        );
    }

    if(has_taa)
    {
        // One two-layer TAA dispatch owns the display image transition.
        render_target taa_target =
            taa_input_target->get_array_render_target(render_device->id);
        taa_stage::options taa_opt = *this->opt.taa_options;
        taa_opt.gamma = 2.2f;
        taa_opt.base_camera_index = 0;
        taa_opt.active_viewport_count = 2;
        taa_opt.output_layer = 0;
        taa.emplace(
            *render_device, *scene_update, taa_target,
            current_array.screen_motion,
            current_array.depth,
            display, taa_opt
        );
    }
}

stereo_restir_v21_renderer::~stereo_restir_v21_renderer()
{
    if(stereo &&
       (!opt.stats_output.empty() || !opt.status_output.empty()))
    {
        // Keep the stage and its mapped readback allocations alive while the
        // final in-flight frame slots complete and are serialized.
        ctx->sync();
        ctx->get_timing().wait_all_frames(false);
        stereo->flush_statistics();
    }
}

void stereo_restir_v21_renderer::validate_stereo_scene(scene& s) const
{
    std::vector<entity> cameras = get_sorted_cameras(s);
    if(cameras.size() != 2)
        throw std::runtime_error("Stereo ReSTIR PT v2.1 requires two enabled cameras");

    camera* eye_camera[2] = {};
    transformable* eye_transform[2] = {};
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        camera_metadata* metadata = s.get<camera_metadata>(cameras[eye]);
        eye_camera[eye] = s.get<camera>(cameras[eye]);
        eye_transform[eye] = s.get<transformable>(cameras[eye]);
        if(!metadata || !eye_camera[eye] || !eye_transform[eye] ||
           metadata->index != int(eye) || metadata->actively_rendered)
        {
            throw std::runtime_error(
                "Stereo ReSTIR PT v2.1 requires stable camera metadata indices 0/1"
            );
        }
        if(eye_camera[eye]->get_projection_type() != camera::PERSPECTIVE)
            throw std::runtime_error("Stereo ReSTIR PT v2.1 requires perspective cameras");
        if(length(eye_transform[eye]->get_global_scaling() - vec3(1)) > 1e-4f)
            throw std::runtime_error("Stereo ReSTIR PT v2.1 requires unit camera scale");
    }

    vec3 baseline_world =
        eye_transform[1]->get_global_position() -
        eye_transform[0]->get_global_position();
    if(!std::isfinite(baseline_world.x) ||
       !std::isfinite(baseline_world.y) ||
       !std::isfinite(baseline_world.z) ||
       length(baseline_world) <= 1e-7f)
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 requires two distinct finite eye poses"
        );

    for(unsigned eye = 0; eye < 2; ++eye)
    {
        const mat4 projection = eye_camera[eye]->get_projection_matrix();
        const mat4 view = inverse(eye_transform[eye]->get_global_transform());
        for(int column = 0; column < 4; ++column)
        for(int row = 0; row < 4; ++row)
        {
            if(!std::isfinite(projection[column][row]) ||
               !std::isfinite(view[column][row]))
                throw std::runtime_error(
                    "Stereo ReSTIR PT v2.1 requires finite camera matrices"
                );
        }
        if(abs(determinant(projection)) <= 1e-8f ||
           abs(determinant(view)) <= 1e-8f)
            throw std::runtime_error(
                "Stereo ReSTIR PT v2.1 requires invertible camera matrices"
            );
    }
}

void stereo_restir_v21_renderer::set_scene(scene* s)
{
    if(!s)
        throw std::runtime_error("Stereo ReSTIR PT v2.1 received a null scene");
    validate_stereo_scene(*s);
    scene_update->set_scene(s);
    if(capture)
        capture->set_scene(s);
    if(scf_live)
        scf_live->set_scene(s);
}

void stereo_restir_v21_renderer::render()
{
    // Opt-in latency mode, one completed stereo frame at a time. File IO and
    // loading are outside the timer; rendering, CUDA bridge, tonemap and final
    // device completion are inside. This is not pipelined throughput.
    if(frame_timing.is_open()) ctx->sync();
    const auto start = std::chrono::steady_clock::now();
    dependencies deps(ctx->begin_frame());
    deps = scene_update->run(deps);

    // Both eyes reach immutable native completion before either cross-eye pass.
    for(auto& eye: per_view)
        deps = eye.envmap->run(deps);
    for(auto& eye: per_view)
        deps = eye.gbuffer_rasterizer->run(deps);
    for(auto& eye: per_view)
        deps = eye.restir->run(deps);

    if(stereo)
        deps = stereo->run(deps);

    if(capture)
        deps = capture->run(deps);
    if(scf_live)
        deps = scf_live->run(deps);
    if(wskp)
        deps = wskp->run(deps);
    deps = tonemap->run(deps);
    if(taa)
        deps = taa->run(deps);
    for(auto& eye: per_view)
        deps = eye.copy->run(deps);

    ctx->end_frame(deps);
    if(frame_timing.is_open())
    {
        ctx->sync();
        const double ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        frame_timing << "{\"frame\":" << timing_frame++
            << ",\"completed_frame_ms\":" << ms << "}\n";
        frame_timing.flush();
    }
}

void stereo_restir_v21_renderer::reset_accumulation(bool reset_sample_counter)
{
    if(!reset_sample_counter)
        return;
    for(auto& eye: per_view)
        eye.restir->reset_accumulation();
}

}
