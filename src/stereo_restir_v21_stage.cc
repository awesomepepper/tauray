#include "stereo_restir_v21_stage.hh"

#include "camera.hh"
#include "json.hpp"
#include "log.hh"
#include "misc.hh"
#include "rt_common.hh"
#include "scene_stage.hh"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace
{
using namespace tr;

const uvec2 DISPATCH_SIZE(16, 16);

struct restir_config
{
    gpu_shadow_mapping_parameters sm_params;
    puvec2 display_size;
    float min_ray_dist;
    float max_ray_dist;
    float reconnection_scale;
    float max_confidence;
    float min_spatial_radius;
    float max_spatial_radius;
};

struct correspondence_push_constants
{
    puvec2 display_size;
    uint32_t target_camera_index;
    uint32_t source_camera_index;
};

struct fusion_push_constants
{
    restir_config config;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t source_camera_index;
    uint32_t target_eye;
    uint32_t hash_only;
    uint32_t global_seed;
};

struct fallback_verification_push_constants
{
    puvec2 display_size;
    uint32_t target_eye;
    uint32_t snapshot;
};

restir_config make_restir_config(
    const restir_stage::options& opt,
    const gbuffer_target& output,
    scene_stage& scene_data
){
    restir_config config{};
    config.sm_params = create_shadow_mapping_parameters(opt.sm_filter, scene_data);
    config.display_size = output.get_size();
    config.min_ray_dist = opt.min_ray_dist;
    config.max_ray_dist = opt.max_ray_dist;
    config.reconnection_scale =
        opt.reconnection_scale * opt.max_spatial_search_radius /
        float(output.get_size().x);
    config.max_confidence = opt.max_confidence;
    config.min_spatial_radius =
        opt.min_spatial_search_radius / float(output.get_size().x);
    config.max_spatial_radius =
        opt.max_spatial_search_radius / float(output.get_size().x);
    return config;
}

void image_barrier(
    vk::CommandBuffer cmd,
    const texture& tex,
    device_id device,
    vk::AccessFlags before,
    vk::AccessFlags after
){
    vk::ImageMemoryBarrier barrier{
        before,
        after,
        vk::ImageLayout::eGeneral,
        vk::ImageLayout::eGeneral,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        tex.get_image(device),
        {
            vk::ImageAspectFlagBits::eColor,
            0, VK_REMAINING_MIP_LEVELS,
            0, VK_REMAINING_ARRAY_LAYERS
        }
    };
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        {}, {}, {}, barrier
    );
}

void image_layout_barrier(
    vk::CommandBuffer cmd,
    const render_target& image,
    vk::ImageLayout old_layout,
    vk::ImageLayout new_layout,
    vk::AccessFlags before,
    vk::AccessFlags after,
    vk::PipelineStageFlags source_stage,
    vk::PipelineStageFlags destination_stage
){
    vk::ImageMemoryBarrier barrier{
        before,
        after,
        old_layout,
        new_layout,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        image.image,
        image.get_range()
    };
    cmd.pipelineBarrier(
        source_stage, destination_stage, {}, {}, {}, barrier
    );
}

void image_barrier(
    vk::CommandBuffer cmd,
    const render_target& image,
    vk::AccessFlags before,
    vk::AccessFlags after,
    vk::PipelineStageFlags source_stage,
    vk::PipelineStageFlags destination_stage
){
    vk::ImageMemoryBarrier barrier{
        before,
        after,
        vk::ImageLayout::eGeneral,
        vk::ImageLayout::eGeneral,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        image.image,
        image.get_range()
    };
    cmd.pipelineBarrier(
        source_stage, destination_stage, {}, {}, {}, barrier
    );
}

void buffer_barrier(
    vk::CommandBuffer cmd,
    vk::Buffer buffer,
    vk::AccessFlags before,
    vk::AccessFlags after,
    vk::PipelineStageFlags source_stage,
    vk::PipelineStageFlags destination_stage
){
    vk::BufferMemoryBarrier barrier{
        before,
        after,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        buffer,
        0,
        VK_WHOLE_SIZE
    };
    cmd.pipelineBarrier(
        source_stage, destination_stage, {}, {}, barrier, {}
    );
}

std::string format_hash(const uint32_t* words)
{
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for(unsigned i = 0; i < 4; ++i)
        stream << std::setw(8) << words[i];
    return stream.str();
}

}

namespace tr
{

stereo_restir_v21_stage::stereo_restir_v21_stage(
    device& dev,
    scene_stage& scene_data,
    const gbuffer_target& left,
    const gbuffer_target& right,
    const restir_stage& left_native,
    const restir_stage& right_native,
    const options& opt
):  single_device_stage(dev),
    scene_data(&scene_data),
    views{left, right},
    native{&left_native, &right_native},
    opt(opt),
    correspondence_pipeline(dev),
    correspondence_set(dev),
    fusion_pipeline(dev),
    fusion_set(dev),
    confidence_commit_pipeline(dev),
    confidence_commit_set(dev),
    fallback_verification_pipeline(dev),
    fallback_verification_set(dev),
    nearest_sampler(
        dev,
        vk::Filter::eNearest,
        vk::Filter::eNearest,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0, true, false, false, 0
    ),
    stage_timer(dev, "stereo restir v2.1"),
    correspondence_timer{
        timer(dev, "stereo restir v2.1 correspondence L<-R"),
        timer(dev, "stereo restir v2.1 correspondence R<-L")
    },
    fusion_timer{
        timer(dev, "stereo restir v2.1 fusion L<-R"),
        timer(dev, "stereo restir v2.1 fusion R<-L")
    }
{
    if(opt.native.shift_map != restir_stage::HYBRID_SHIFT)
        throw std::runtime_error("Stereo ReSTIR PT v2.1 requires native hybrid shift mapping");
    if(opt.native.demodulated_output || opt.native.accumulate ||
       opt.native.shade_all_explicit_lights)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 does not support demodulated output, "
            "accumulation, or raster-hybrid direct lighting"
        );
    }

    for(unsigned eye = 0; eye < 2; ++eye)
    {
        const gbuffer_target& v = views[eye];
        if(!v.color || !v.depth || !v.normal || !v.flat_normal ||
           !v.albedo || !v.curvature || !v.material || !v.emission ||
           !v.surface_key)
        {
            throw std::runtime_error("Incomplete Stereo ReSTIR PT v2.1 G-buffer");
        }
    }
    if(views[0].get_size() != views[1].get_size())
        throw std::runtime_error("Stereo ReSTIR PT v2.1 requires equal eye resolutions");

    uvec2 size = views[0].get_size();
    statistics_pixel_count = size_t(size.x) * size_t(size.y);
    if(!opt.status_output.empty() && !opt.stereo_reuse)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 status output requires stereo reuse"
        );
    }
    if(!opt.stats_output.empty())
    {
        statistics_output.open(
            opt.stats_output,
            std::ios::out | std::ios::trunc
        );
        if(!statistics_output)
        {
            throw std::runtime_error(
                "Unable to open Stereo ReSTIR PT v2.1 statistics output: " +
                opt.stats_output
            );
        }
    }

    if(!opt.status_output.empty())
    {
        std::error_code error;
        std::filesystem::create_directories(opt.status_output, error);
        if(error || !std::filesystem::is_directory(opt.status_output))
        {
            throw std::runtime_error(
                "Unable to create Stereo ReSTIR PT v2.1 status directory: " +
                opt.status_output
            );
        }
    }

    if(statistics_output.is_open() || !opt.status_output.empty())
    {
        const size_t counters_size =
            2u * STAT_COUNTERS_PER_EYE * sizeof(uint32_t);
        const size_t per_pixel_size =
            2u * statistics_pixel_count * sizeof(uint32_t);
        for(statistics_slot& slot: statistics)
        {
            slot.status = create_download_buffer(dev, per_pixel_size);
            if(statistics_output.is_open())
            {
                slot.counters = create_download_buffer(dev, counters_size);
                slot.depth = create_download_buffer(dev, per_pixel_size);
            }
        }
    }

    vk::ImageUsageFlags storage_usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferSrc;
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        correspondence[eye].emplace(
            dev, size, 1, vk::Format::eR32G32Sint,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        status[eye].emplace(
            dev, size, 1, vk::Format::eR32Uint,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );

        fused[eye].ris_data.emplace(
            dev, size, 1, vk::Format::eR32G32B32A32Uint,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        fused[eye].reconnection_data.emplace(
            dev, size, 1, vk::Format::eR32G32B32A32Uint,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        fused[eye].reconnection_radiance.emplace(
            dev, size, 1, vk::Format::eR32G32B32A32Sfloat,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        fused[eye].rng_seeds.emplace(
            dev, size, 1, vk::Format::eR32G32B32A32Uint,
            0, nullptr, vk::ImageTiling::eOptimal,
            storage_usage, vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        if(statistics_output.is_open() && opt.stereo_reuse)
        {
            native_color_snapshot[eye].emplace(
                dev, size, 1, vk::Format::eR16G16B16A16Sfloat,
                0, nullptr, vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
        }
    }

    std::map<std::string, std::string> correspondence_defines;
    scene_data.get_defines(correspondence_defines);
    if(statistics_output.is_open())
        correspondence_defines["ENABLE_STEREO_V21_STATS"];
    shader_source correspondence_shader = {
        "shader/stereo_restir_v21_correspondence.comp",
        correspondence_defines
    };
    correspondence_set.add(correspondence_shader);
    correspondence_pipeline.init(
        correspondence_shader,
        {&correspondence_set, &scene_data.get_descriptors()}
    );

    std::map<std::string, std::string> fusion_defines;
    scene_data.get_defines(fusion_defines);
    if(statistics_output.is_open())
        fusion_defines["ENABLE_STEREO_V21_STATS"];
    fusion_defines["MAX_BOUNCES"] = std::to_string(opt.native.max_bounces);
    fusion_defines["VISIBILITY_RAY_MASK"] = std::to_string(0xFF ^ 0x02);
    fusion_defines["RAY_MASK"] = std::to_string(0xFF);
    fusion_defines["USE_FLAT_NORMAL"];
    fusion_defines["USE_HYBRID_SHIFT"];
    if(!opt.native.opaque_only)
        fusion_defines["STOCHASTIC_ALPHA_BLENDING"];
    if(opt.native.regularization_gamma > 0)
    {
        fusion_defines["PATH_SPACE_REGULARIZATION"] =
            std::to_string(opt.native.regularization_gamma);
    }
    add_defines(opt.native.sampling_weights, fusion_defines);

    shader_source fusion_shader = {
        "shader/stereo_restir_v21_fusion.comp",
        fusion_defines
    };
    fusion_set.add(fusion_shader);
    fusion_pipeline.init(
        fusion_shader,
        {
            &fusion_set,
            &scene_data.get_descriptors(),
            &scene_data.get_raster_descriptors()
        }
    );

    shader_source confidence_commit_shader = {
        "shader/stereo_restir_v21_confidence.comp"
    };
    confidence_commit_set.add(confidence_commit_shader);
    confidence_commit_pipeline.init(
        confidence_commit_shader,
        {&confidence_commit_set}
    );

    if(statistics_output.is_open() && opt.stereo_reuse)
    {
        shader_source verification_shader = {
            "shader/stereo_restir_v21_verify.comp"
        };
        fallback_verification_set.add(verification_shader);
        fallback_verification_pipeline.init(
            verification_shader,
            {&fallback_verification_set}
        );
    }
}

stereo_restir_v21_stage::fused_reservoir_view
stereo_restir_v21_stage::get_fused_reservoir_view(unsigned eye) const noexcept
{
    if(eye >= 2)
        return {};
    return {
        fused[eye].ris_data ? &*fused[eye].ris_data : nullptr,
        fused[eye].reconnection_data ? &*fused[eye].reconnection_data : nullptr,
        fused[eye].reconnection_radiance ? &*fused[eye].reconnection_radiance : nullptr,
        fused[eye].rng_seeds ? &*fused[eye].rng_seeds : nullptr,
        correspondence[eye] ? &*correspondence[eye] : nullptr,
        status[eye] ? &*status[eye] : nullptr,
        views[eye].get_size()
    };
}

void stereo_restir_v21_stage::bind_correspondence_resources(
    push_descriptor_set& set,
    const gbuffer_target& target,
    const gbuffer_target& source,
    unsigned target_eye
){
    auto sampled = [&](const char* name, const render_target& image){
        set.set_image(
            dev->id, name,
            {{nearest_sampler.get_sampler(dev->id), image.view,
              vk::ImageLayout::eGeneral}}
        );
    };
    sampled("target_depth_tex", target.depth);
    sampled("target_flat_normal_tex", target.flat_normal);
    sampled("target_material_tex", target.material);
    sampled("target_surface_key_tex", target.surface_key);
    sampled("source_depth_tex", source.depth);
    sampled("source_flat_normal_tex", source.flat_normal);
    sampled("source_material_tex", source.material);
    sampled("source_surface_key_tex", source.surface_key);
    set.set_image("out_correspondence", *correspondence[target_eye]);
    set.set_image("out_status", *status[target_eye]);
}

void stereo_restir_v21_stage::bind_fusion_resources(
    push_descriptor_set& set,
    const gbuffer_target& target,
    const gbuffer_target& source,
    const restir_stage& target_native,
    const restir_stage& source_native,
    unsigned target_eye
){
    auto sampled = [&](const char* name, const render_target& image){
        set.set_image(
            dev->id, name,
            {{nearest_sampler.get_sampler(dev->id), image.view,
              vk::ImageLayout::eGeneral}}
        );
    };

    sampled("depth_or_position_tex", target.depth);
    sampled("normal_tex", target.normal);
    sampled("flat_normal_tex", target.flat_normal);
    sampled("albedo_tex", target.albedo);
    sampled("curvature_tex", target.curvature);
    sampled("material_tex", target.material);
    sampled("target_emission_tex", target.emission);
    sampled("target_surface_key_tex", target.surface_key);

    sampled("source_depth_tex", source.depth);
    sampled("source_normal_tex", source.normal);
    sampled("source_flat_normal_tex", source.flat_normal);
    sampled("source_albedo_tex", source.albedo);
    sampled("source_curvature_tex", source.curvature);
    sampled("source_material_tex", source.material);

    auto target_view = target_native.get_native_reservoir_view();
    auto source_view = source_native.get_native_reservoir_view();
    if(!target_view.ris_data || !target_view.reconnection_data ||
       !target_view.reconnection_radiance || !target_view.rng_seeds ||
       !source_view.ris_data || !source_view.reconnection_data ||
       !source_view.reconnection_radiance || !source_view.rng_seeds)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 requires complete native hybrid reservoirs"
        );
    }

    set.set_image("in_reservoir_ris_data_tex", *target_view.ris_data);
    set.set_image("in_reservoir_reconnection_data_tex", *target_view.reconnection_data);
    set.set_image(
        "in_reservoir_reconnection_radiance_tex",
        *target_view.reconnection_radiance
    );
    set.set_image("in_reservoir_rng_seeds_tex", *target_view.rng_seeds);

    set.set_image("source_reservoir_ris_data_tex", *source_view.ris_data);
    set.set_image(
        "source_reservoir_reconnection_data_tex",
        *source_view.reconnection_data
    );
    set.set_image(
        "source_reservoir_reconnection_radiance_tex",
        *source_view.reconnection_radiance
    );
    set.set_image("source_reservoir_rng_seeds_tex", *source_view.rng_seeds);

    set.set_image("out_reservoir_ris_data_tex", *fused[target_eye].ris_data);
    set.set_image(
        "out_reservoir_reconnection_data_tex",
        *fused[target_eye].reconnection_data
    );
    set.set_image(
        "out_reservoir_reconnection_radiance_tex",
        *fused[target_eye].reconnection_radiance
    );
    set.set_image("out_reservoir_rng_seeds_tex", *fused[target_eye].rng_seeds);

    set.set_image("correspondence_tex", *correspondence[target_eye]);
    set.set_image("reverse_correspondence_tex", *correspondence[1-target_eye]);
    set.set_image("status_tex", *status[target_eye]);
    set.set_image(
        dev->id, "out_color",
        {{{}, target.color.view, vk::ImageLayout::eGeneral}}
    );
    const texture* native_sample_color =
        target_native.get_native_sample_color();
    if(!native_sample_color)
        throw std::runtime_error("Missing native selected-sample contribution");
    set.set_image("target_native_contribution_tex", *native_sample_color);
}

void stereo_restir_v21_stage::dispatch_correspondence(
    vk::CommandBuffer cmd,
    uint32_t frame_index,
    unsigned target_eye
){
    unsigned source_eye = 1-target_eye;
    correspondence_timer[target_eye].begin(cmd, dev->id, frame_index);
    bind_correspondence_resources(
        correspondence_set, views[target_eye], views[source_eye], target_eye
    );
    if(statistics_output.is_open())
    {
        correspondence_set.set_buffer(
            dev->id, "stereo_statistics",
            {{*statistics[frame_index].counters, 0, VK_WHOLE_SIZE}}
        );
    }
    correspondence_pipeline.bind(cmd);
    correspondence_pipeline.push_descriptors(cmd, correspondence_set, 0);
    correspondence_pipeline.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );

    correspondence_push_constants pc{};
    pc.display_size = views[target_eye].get_size();
    pc.target_camera_index = target_eye;
    pc.source_camera_index = source_eye;
    correspondence_pipeline.push_constants(cmd, pc);
    uvec2 groups = (views[target_eye].get_size() + DISPATCH_SIZE - 1u) /
        DISPATCH_SIZE;
    cmd.dispatch(groups.x, groups.y, 1);
    correspondence_timer[target_eye].end(cmd, dev->id, frame_index);
}

void stereo_restir_v21_stage::dispatch_fusion(
    vk::CommandBuffer cmd,
    uint32_t frame_index,
    unsigned target_eye,
    bool hash_only
){
    unsigned source_eye = 1-target_eye;
    fusion_timer[target_eye].begin(cmd, dev->id, frame_index);
    bind_fusion_resources(
        fusion_set,
        views[target_eye], views[source_eye],
        *native[target_eye], *native[source_eye], target_eye
    );
    if(statistics_output.is_open())
    {
        fusion_set.set_buffer(
            dev->id, "stereo_statistics",
            {{*statistics[frame_index].counters, 0, VK_WHOLE_SIZE}}
        );
    }
    fusion_pipeline.bind(cmd);
    fusion_pipeline.push_descriptors(cmd, fusion_set, 0);
    fusion_pipeline.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    fusion_pipeline.set_descriptors(
        cmd, scene_data->get_raster_descriptors(), 0, 2
    );

    fusion_push_constants pc{};
    pc.config = make_restir_config(opt.native, views[target_eye], *scene_data);
    pc.sample_index = uint32_t(dev->ctx->get_frame_counter());
    pc.camera_index = target_eye;
    pc.source_camera_index = source_eye;
    pc.target_eye = target_eye;
    pc.hash_only = hash_only ? 1u : 0u;
    pc.global_seed = opt.global_seed;
    fusion_pipeline.push_constants(cmd, pc);

    uvec2 groups = (views[target_eye].get_size() + DISPATCH_SIZE - 1u) /
        DISPATCH_SIZE;
    cmd.dispatch(groups.x, groups.y, 1);
    fusion_timer[target_eye].end(cmd, dev->id, frame_index);
}

void stereo_restir_v21_stage::dispatch_confidence_commit(
    vk::CommandBuffer cmd,
    unsigned target_eye
){
    confidence_commit_set.set_image(
        dev->id, "color_tex",
        {{{}, views[target_eye].color.view, vk::ImageLayout::eGeneral}}
    );
    confidence_commit_set.set_image("status_tex", *status[target_eye]);
    confidence_commit_set.set_image(
        dev->id, "confidence_tex",
        {{{}, views[target_eye].confidence.view, vk::ImageLayout::eGeneral}}
    );

    confidence_commit_pipeline.bind(cmd);
    confidence_commit_pipeline.push_descriptors(
        cmd, confidence_commit_set, 0
    );
    uvec2 groups = (views[target_eye].get_size() + DISPATCH_SIZE - 1u) /
        DISPATCH_SIZE;
    cmd.dispatch(groups.x, groups.y, 1);
}

void stereo_restir_v21_stage::dispatch_fallback_verification(
    vk::CommandBuffer cmd,
    uint32_t frame_index,
    unsigned target_eye,
    bool snapshot
){
    (void)frame_index;
    if(!statistics_output.is_open() || !opt.stereo_reuse ||
       !native_color_snapshot[target_eye])
        return;

    auto native_view = native[target_eye]->get_native_reservoir_view();
    if(!native_view.ris_data || !native_view.reconnection_data ||
       !native_view.reconnection_radiance || !native_view.rng_seeds)
    {
        throw std::runtime_error(
            "Stereo ReSTIR PT v2.1 fallback verification requires native reservoirs"
        );
    }

    fallback_verification_set.set_image(
        dev->id, "native_color_tex",
        {{{}, views[target_eye].color.view, vk::ImageLayout::eGeneral}}
    );
    fallback_verification_set.set_image(
        "native_color_snapshot_tex", *native_color_snapshot[target_eye]
    );
    fallback_verification_set.set_image("status_tex", *status[target_eye]);
    fallback_verification_set.set_image(
        "native_ris_data_tex", *native_view.ris_data
    );
    fallback_verification_set.set_image(
        "native_reconnection_data_tex", *native_view.reconnection_data
    );
    fallback_verification_set.set_image(
        "native_reconnection_radiance_tex",
        *native_view.reconnection_radiance
    );
    fallback_verification_set.set_image(
        "native_rng_seeds_tex", *native_view.rng_seeds
    );
    fallback_verification_set.set_image(
        "fused_ris_data_tex", *fused[target_eye].ris_data
    );
    fallback_verification_set.set_image(
        "fused_reconnection_data_tex", *fused[target_eye].reconnection_data
    );
    fallback_verification_set.set_image(
        "fused_reconnection_radiance_tex",
        *fused[target_eye].reconnection_radiance
    );
    fallback_verification_set.set_image(
        "fused_rng_seeds_tex", *fused[target_eye].rng_seeds
    );
    fallback_verification_set.set_buffer(
        dev->id, "stereo_statistics",
        {{*statistics[frame_index].counters, 0, VK_WHOLE_SIZE}}
    );

    fallback_verification_pipeline.bind(cmd);
    fallback_verification_pipeline.push_descriptors(
        cmd, fallback_verification_set, 0
    );
    fallback_verification_push_constants pc{};
    pc.display_size = views[target_eye].get_size();
    pc.target_eye = target_eye;
    pc.snapshot = snapshot ? 1u : 0u;
    fallback_verification_pipeline.push_constants(cmd, pc);
    uvec2 groups = (views[target_eye].get_size() + DISPATCH_SIZE - 1u) /
        DISPATCH_SIZE;
    cmd.dispatch(groups.x, groups.y, 1);
}

void stereo_restir_v21_stage::prepare_statistics(
    vk::CommandBuffer cmd,
    uint32_t frame_index
){
    if(!statistics_output.is_open() && opt.status_output.empty())
        return;

    // begin_frame() has already waited for this frame slot's fence, so its
    // previous readback can be consumed without stalling the GPU.
    consume_statistics(frame_index);

    statistics_slot& slot = statistics[frame_index];
    if(statistics_output.is_open())
    {
        cmd.fillBuffer(*slot.counters, 0, VK_WHOLE_SIZE, 0u);
        buffer_barrier(
            cmd, *slot.counters,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eComputeShader
        );
    }

    slot.frame_number = dev->ctx->get_frame_counter() - 1u;
    if(statistics_output.is_open())
    {
        scene* current_scene = scene_data->get_scene();
        if(current_scene)
        {
            std::vector<entity> cameras = get_sorted_cameras(*current_scene);
            for(unsigned eye = 0; eye < 2 && eye < cameras.size(); ++eye)
            {
                const camera* cam = current_scene->get<camera>(cameras[eye]);
                if(cam)
                {
                    slot.projection_inverse[eye] =
                        inverse(cam->get_projection_matrix());
                }
            }
        }
    }
    slot.pending = true;
}

void stereo_restir_v21_stage::record_statistics_readback(
    vk::CommandBuffer cmd,
    uint32_t frame_index
){
    if(!statistics_output.is_open() && opt.status_output.empty())
        return;

    statistics_slot& slot = statistics[frame_index];

    if(statistics_output.is_open())
    {
        buffer_barrier(
            cmd, *slot.counters,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eHostRead,
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eHost
        );
    }

    if(!opt.stereo_reuse)
        return;

    const vk::DeviceSize eye_bytes =
        statistics_pixel_count * sizeof(uint32_t);
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        render_target status_target =
            status[eye]->get_array_render_target(dev->id);
        image_layout_barrier(
            cmd, status_target,
            vk::ImageLayout::eGeneral,
            vk::ImageLayout::eTransferSrcOptimal,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eTransfer
        );
        cmd.copyImageToBuffer(
            status_target.image,
            vk::ImageLayout::eTransferSrcOptimal,
            *slot.status,
            vk::BufferImageCopy{
                eye_bytes * eye, 0, 0,
                status_target.get_layers(),
                {0, 0, 0},
                {status_target.size.x, status_target.size.y, 1}
            }
        );

        if(statistics_output.is_open())
        {
            image_layout_barrier(
                cmd, views[eye].depth,
                vk::ImageLayout::eGeneral,
                vk::ImageLayout::eTransferSrcOptimal,
                vk::AccessFlagBits::eShaderRead,
                vk::AccessFlagBits::eTransferRead,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eTransfer
            );
            cmd.copyImageToBuffer(
                views[eye].depth.image,
                vk::ImageLayout::eTransferSrcOptimal,
                *slot.depth,
                vk::BufferImageCopy{
                    eye_bytes * eye, 0, 0,
                    views[eye].depth.get_layers(),
                    {0, 0, 0},
                    {views[eye].depth.size.x, views[eye].depth.size.y, 1}
                }
            );
        }

        image_layout_barrier(
            cmd, status_target,
            vk::ImageLayout::eTransferSrcOptimal,
            vk::ImageLayout::eGeneral,
            vk::AccessFlagBits::eTransferRead,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eComputeShader
        );
        if(statistics_output.is_open())
        {
            image_layout_barrier(
                cmd, views[eye].depth,
                vk::ImageLayout::eTransferSrcOptimal,
                vk::ImageLayout::eGeneral,
                vk::AccessFlagBits::eTransferRead,
                vk::AccessFlagBits::eShaderRead,
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eAllCommands
            );
        }
    }

    buffer_barrier(
        cmd, *slot.status,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eHostRead,
        vk::PipelineStageFlagBits::eTransfer,
        vk::PipelineStageFlagBits::eHost
    );
    if(statistics_output.is_open())
    {
        buffer_barrier(
            cmd, *slot.depth,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead,
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost
        );
    }
}

void stereo_restir_v21_stage::consume_statistics(uint32_t frame_index)
{
    statistics_slot& slot = statistics[frame_index];
    if((!statistics_output.is_open() && opt.status_output.empty()) ||
       !slot.pending)
        return;

    std::array<uint32_t, 2u * STAT_COUNTERS_PER_EYE> counters{};
    if(statistics_output.is_open())
    {
        void* counter_memory = nullptr;
        vmaMapMemory(
            dev->allocator, slot.counters.get_allocation(), &counter_memory
        );
        vmaInvalidateAllocation(
            dev->allocator, slot.counters.get_allocation(), 0, VK_WHOLE_SIZE
        );
        memcpy(counters.data(), counter_memory, sizeof(counters));
        vmaUnmapMemory(dev->allocator, slot.counters.get_allocation());
    }

    struct depth_bins
    {
        uint64_t nearer = 0;
        uint64_t zero_disparity = 0;
        uint64_t farther = 0;
        uint64_t invalid = 0;
    } bins[2];

    if(opt.stereo_reuse)
    {
        void* status_memory = nullptr;
        void* depth_memory = nullptr;
        vmaMapMemory(
            dev->allocator, slot.status.get_allocation(), &status_memory
        );
        vmaInvalidateAllocation(
            dev->allocator, slot.status.get_allocation(), 0, VK_WHOLE_SIZE
        );

        const uint32_t* pixel_status =
            static_cast<const uint32_t*>(status_memory);
        if(!opt.status_output.empty())
        {
            const char* eye_names[2] = {"left", "right"};
            for(unsigned eye = 0; eye < 2; ++eye)
            {
                std::ostringstream filename;
                filename << "status_" << eye_names[eye] << '_'
                         << std::setfill('0') << std::setw(6)
                         << slot.frame_number << ".u32";
                std::filesystem::path path =
                    std::filesystem::path(opt.status_output) / filename.str();
                std::ofstream output(path, std::ios::out | std::ios::binary);
                if(!output)
                {
                    vmaUnmapMemory(
                        dev->allocator, slot.status.get_allocation()
                    );
                    throw std::runtime_error(
                        "Unable to write Stereo ReSTIR PT v2.1 status mask: " +
                        path.string()
                    );
                }
                const uint32_t* pixels =
                    pixel_status + eye * statistics_pixel_count;
                output.write(
                    reinterpret_cast<const char*>(pixels),
                    std::streamsize(
                        statistics_pixel_count * sizeof(uint32_t)
                    )
                );
                if(!output)
                {
                    vmaUnmapMemory(
                        dev->allocator, slot.status.get_allocation()
                    );
                    throw std::runtime_error(
                        "Short write for Stereo ReSTIR PT v2.1 status mask: " +
                        path.string()
                    );
                }
            }
        }

        if(statistics_output.is_open())
        {
            vmaMapMemory(
                dev->allocator, slot.depth.get_allocation(), &depth_memory
            );
            vmaInvalidateAllocation(
                dev->allocator, slot.depth.get_allocation(), 0, VK_WHOLE_SIZE
            );
            const float* pixel_depth =
                static_cast<const float*>(depth_memory);
            const uvec2 size = views[0].get_size();
            for(unsigned eye = 0; eye < 2; ++eye)
            for(size_t pixel = 0; pixel < statistics_pixel_count; ++pixel)
            {
                const size_t index = eye * statistics_pixel_count + pixel;
                if((pixel_status[index] & 1u) == 0u)
                    continue;

                const uint32_t x = uint32_t(pixel % size.x);
                const uint32_t y = uint32_t(pixel / size.x);
                const vec2 uv = (vec2(x, y) + vec2(0.5f)) / vec2(size);
                const vec2 ndc_xy =
                    vec2(uv.x, 1.0f - uv.y) * 2.0f - 1.0f;
                const vec4 view_h = slot.projection_inverse[eye] * vec4(
                    ndc_xy, pixel_depth[index], 1.0f
                );
                const float z = -view_h.z / view_h.w;
                if(!std::isfinite(z) || z < 0.0f)
                {
                    bins[eye].invalid++;
                    continue;
                }

                if(std::isinf(opt.recentering_distance) ||
                   z < opt.recentering_distance * 0.99f)
                {
                    bins[eye].nearer++;
                }
                else if(z > opt.recentering_distance * 1.01f)
                {
                    bins[eye].farther++;
                }
                else
                {
                    bins[eye].zero_disparity++;
                }
            }
            vmaUnmapMemory(dev->allocator, slot.depth.get_allocation());
        }

        vmaUnmapMemory(dev->allocator, slot.status.get_allocation());
    }

    if(!statistics_output.is_open())
    {
        slot.pending = false;
        return;
    }

    auto exact_timing = [&](const char* name) -> nlohmann::json {
        std::optional<double> duration =
            dev->ctx->get_timing().get_exact_duration_ns(
                dev->id, slot.frame_number, name
            );
        return duration ? nlohmann::json(*duration) : nlohmann::json(nullptr);
    };

    nlohmann::json directions = nlohmann::json::array();
    const char* eye_names[2] = {"left", "right"};
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        const uint32_t* values =
            counters.data() + eye * STAT_COUNTERS_PER_EYE;
        const uint64_t rejected =
            uint64_t(values[6]) + values[7] + values[8] +
            values[9] + values[10];
        directions.push_back({
            {"target_eye", eye_names[eye]},
            {"source_eye", eye_names[1-eye]},
            {"attempted", values[0]},
            {"projection_valid", values[1]},
            {"surface_valid", values[2]},
            {"shift_success", values[3]},
            {"fusion_valid", values[4]},
            {"source_selected", values[5]},
            {"reciprocal", values[11]},
            {"fallback_verification", {
                {"pixels", values[20]},
                {"reservoir_mismatch", values[21]},
                {"color_mismatch", values[22]}
            }},
            {"rejected", {
                {"projection", values[6]},
                {"surface", values[7]},
                {"empty_reservoir", values[8]},
                {"shift", values[9]},
                {"weight", values[10]}
            }},
            {"depth_bins_cpu", {
                {"z_lt_d", bins[eye].nearer},
                {"abs_z_minus_d_le_0_01d", bins[eye].zero_disparity},
                {"z_gt_d", bins[eye].farther},
                {"invalid", bins[eye].invalid}
            }},
            {"invariants", {
                {"surface_le_projection", values[2] <= values[1]},
                {"projection_le_attempted", values[1] <= values[0]},
                {"shift_le_surface", values[3] <= values[2]},
                {"source_selected_le_fusion", values[5] <= values[4]},
                {"fallback_count_closed",
                    uint64_t(values[20]) + values[4] == values[0]},
                {"fallback_reservoir_bitwise_equal", values[21] == 0},
                {"fallback_color_bitwise_equal", values[22] == 0},
                {"exclusive_rejections_closed",
                    rejected + values[4] == values[0]}
            }}
        });
    }

    nlohmann::json output = {
        {"schema", "tauray.stereo-restir-v2.1.stats.v1"},
        {"frame", slot.frame_number},
        {"stereo_reuse", opt.stereo_reuse},
        {"fusion_dispatch_order", opt.reverse_fusion_order ?
            "right_then_left" : "left_then_right"},
        {"zero_disparity_distance",
            std::isinf(opt.recentering_distance) ?
                nlohmann::json("infinity") :
                nlohmann::json(opt.recentering_distance)},
        {"directions", std::move(directions)},
        {"native_reservoir_hash", {
            {"left", format_hash(counters.data() + 12)},
            {"right", format_hash(
                counters.data() + STAT_COUNTERS_PER_EYE + 12
            )}
        }},
        {"fused_reservoir_hash",
            opt.stereo_reuse ? nlohmann::json{
                {"left", format_hash(counters.data() + 16)},
                {"right", format_hash(
                    counters.data() + STAT_COUNTERS_PER_EYE + 16
                )}
            } : nlohmann::json(nullptr)},
        {"timing_ns", {
            {"native", {
                {"left", {
                    {"total", exact_timing("restir native left")},
                    {"initial", exact_timing("restir native left canonical")},
                    {"temporal", exact_timing("restir native left temporal")},
                    {"spatial_trace", exact_timing("restir native left trace")},
                    {"spatial_gather", exact_timing("restir native left gather")}
                }},
                {"right", {
                    {"total", exact_timing("restir native right")},
                    {"initial", exact_timing("restir native right canonical")},
                    {"temporal", exact_timing("restir native right temporal")},
                    {"spatial_trace", exact_timing("restir native right trace")},
                    {"spatial_gather", exact_timing("restir native right gather")}
                }}
            }},
            {"correspondence", {
                {"left_from_right", exact_timing(
                    "stereo restir v2.1 correspondence L<-R"
                )},
                {"right_from_left", exact_timing(
                    "stereo restir v2.1 correspondence R<-L"
                )}
            }},
            {"fusion", {
                {"left_from_right", exact_timing(
                    "stereo restir v2.1 fusion L<-R"
                )},
                {"right_from_left", exact_timing(
                    "stereo restir v2.1 fusion R<-L"
                )}
            }},
            {"stereo_total", exact_timing("stereo restir v2.1")}
        }}
    };
    statistics_output << output.dump() << '\n';
    statistics_output.flush();
    slot.pending = false;
}

void stereo_restir_v21_stage::flush_statistics()
{
    if(!statistics_output.is_open() && opt.status_output.empty())
        return;

    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> indices{};
    for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        indices[i] = i;
    std::sort(indices.begin(), indices.end(), [&](uint32_t a, uint32_t b){
        if(statistics[a].pending != statistics[b].pending)
            return statistics[a].pending > statistics[b].pending;
        return statistics[a].frame_number < statistics[b].frame_number;
    });
    for(uint32_t index: indices)
        consume_statistics(index);
}

void stereo_restir_v21_stage::update(uint32_t frame_index)
{
    clear_commands();
    vk::CommandBuffer cmd = begin_compute(true);

    native[0]->barrier_native_reservoir_for_read(cmd);
    native[1]->barrier_native_reservoir_for_read(cmd);
    prepare_statistics(cmd, frame_index);
    stage_timer.begin(cmd, dev->id, frame_index);

    if(opt.stereo_reuse)
    {
        if(statistics_output.is_open())
        {
            dispatch_fallback_verification(cmd, frame_index, 0, true);
            dispatch_fallback_verification(cmd, frame_index, 1, true);
            for(unsigned eye = 0; eye < 2; ++eye)
            {
                image_barrier(
                    cmd, *native_color_snapshot[eye], dev->id,
                    vk::AccessFlagBits::eShaderWrite,
                    vk::AccessFlagBits::eShaderRead
                );
            }
        }

        dispatch_correspondence(cmd, frame_index, 0);
        dispatch_correspondence(cmd, frame_index, 1);

        for(unsigned eye = 0; eye < 2; ++eye)
        {
            image_barrier(
                cmd, *correspondence[eye], dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, *status[eye], dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
            );
        }

        unsigned first = opt.reverse_fusion_order ? 1u : 0u;
        dispatch_fusion(cmd, frame_index, first);
        dispatch_fusion(cmd, frame_index, 1-first);

        for(unsigned eye = 0; eye < 2; ++eye)
        {
            image_barrier(
                cmd, *fused[eye].ris_data, dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, *fused[eye].reconnection_data, dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, *fused[eye].reconnection_radiance, dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, *fused[eye].rng_seeds, dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, *status[eye], dev->id,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            image_barrier(
                cmd, views[eye].color,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader
            );
        }

        dispatch_confidence_commit(cmd, 0);
        dispatch_confidence_commit(cmd, 1);

        for(unsigned eye = 0; eye < 2; ++eye)
        {
            image_barrier(
                cmd, views[eye].color,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader
            );
            image_barrier(
                cmd, views[eye].confidence,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead,
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eComputeShader
            );
        }

        if(statistics_output.is_open())
        {
            dispatch_fallback_verification(cmd, frame_index, 0, false);
            dispatch_fallback_verification(cmd, frame_index, 1, false);
        }
    }
    else if(statistics_output.is_open())
    {
        // Reuse-off diagnostics hash the immutable native reservoirs only.
        // hash_only returns before reading correspondence or writing color.
        dispatch_fusion(cmd, frame_index, 0, true);
        dispatch_fusion(cmd, frame_index, 1, true);
    }

    stage_timer.end(cmd, dev->id, frame_index);
    record_statistics_readback(cmd, frame_index);
    end_compute(cmd, frame_index);
}

}
