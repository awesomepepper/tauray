#include "stereo_restir_v2_fusion_stage.hh"

#include "misc.hh"
#include "rt_common.hh"
#include "scene_stage.hh"

#include <cmath>
#include <limits>
#include <stdexcept>

#define DISPATCH_WIDTH 16
#define DISPATCH_HEIGHT 16

namespace
{
using namespace tr;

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

struct fusion_push_constant_buffer
{
    restir_config config;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t left_camera_index;
    uint32_t right_camera_index;
    uint32_t stereo_reuse;
};

restir_config make_config(
    const stereo_restir_v2_native_stage::options& opt,
    const gbuffer_target& output,
    scene_stage& scene_data
){
    uvec2 size = output.get_size();
    if(size.x == 0 || size.y == 0)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 fusion requires a non-empty G-buffer."
        );
    double normalized_reconnection_scale =
        double(opt.reconnection_scale) *
        double(opt.max_spatial_search_radius) / double(size.x);
    if(!std::isfinite(normalized_reconnection_scale) ||
       normalized_reconnection_scale > std::numeric_limits<float>::max())
    {
        throw std::invalid_argument(
            "Normalized Stereo ReSTIR v2 fusion reconnection scale exceeds the float range."
        );
    }
    restir_config config;
    config.sm_params = create_shadow_mapping_parameters(opt.sm_filter, scene_data);
    config.display_size = size;
    config.max_ray_dist = opt.max_ray_dist;
    config.min_ray_dist = opt.min_ray_dist;
    config.reconnection_scale = float(normalized_reconnection_scale);
    config.max_confidence = opt.max_confidence;
    config.min_spatial_radius = opt.min_spatial_search_radius / size.x;
    config.max_spatial_radius = opt.max_spatial_search_radius / size.x;
    return config;
}

}

namespace tr
{

stereo_restir_v2_fusion_stage::stereo_restir_v2_fusion_stage(
    device& dev,
    scene_stage& scene_data,
    stereo_restir_v2_native_stage& left_native,
    stereo_restir_v2_native_stage& right_native,
    const gbuffer_target& left_gbuffer,
    const gbuffer_target& right_gbuffer,
    const options& opt
):  single_device_stage(dev),
    scene_data(&scene_data),
    left_native(&left_native),
    right_native(&right_native),
    left_gbuffer(left_gbuffer),
    right_gbuffer(right_gbuffer),
    opt(opt),
    fusion(dev),
    fusion_set(dev),
    gbuffer_sampler(
        dev,
        vk::Filter::eNearest,
        vk::Filter::eNearest,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0, true, false, false, 0
    ),
    pair_lineage(
        dev,
        left_gbuffer.get_size(),
        1,
        vk::Format::eR32Uint,
        0, nullptr,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eStorage,
        vk::ImageLayout::eGeneral,
        vk::SampleCountFlagBits::e1
    ),
    stage_timer(dev, "stereo restir v2 fusion")
{
    const auto& native_opt = left_native.get_options();
    const auto& right_opt = right_native.get_options();
    if(native_opt.shift_map != stereo_restir_v2_native_stage::HYBRID_SHIFT ||
       right_opt.shift_map != stereo_restir_v2_native_stage::HYBRID_SHIFT)
    {
        throw std::runtime_error(
            "Stereo ReSTIR v2 fusion requires hybrid-shift Native reservoirs."
        );
    }
    if(native_opt.max_bounces != right_opt.max_bounces)
        throw std::runtime_error("Stereo ReSTIR v2 Native path depths must match.");
    if(native_opt.demodulated_output || right_opt.demodulated_output)
        throw std::runtime_error(
            "Stereo ReSTIR v2 first version does not support demodulated/SVGF output."
        );
    if(opt.reconnect != LEGACY_HYBRID)
        throw std::runtime_error("Unsupported Stereo ReSTIR v2 reconnection criterion.");

    auto require_gbuffer = [](const gbuffer_target& g)
    {
        return g.color && g.depth && g.normal && g.flat_normal && g.albedo &&
               g.curvature && g.material && g.screen_motion && g.emission;
    };
    if(!require_gbuffer(left_gbuffer) || !require_gbuffer(right_gbuffer))
        throw std::runtime_error("Stereo ReSTIR v2 fusion is missing a required G-buffer input.");
    if(left_gbuffer.get_size().x == 0 || left_gbuffer.get_size().y == 0 ||
       left_gbuffer.get_size() != right_gbuffer.get_size())
    {
        throw std::runtime_error(
            "Stereo ReSTIR v2 fusion requires equal, non-empty eye resolutions."
        );
    }
    if(left_gbuffer.color.format != right_gbuffer.color.format)
    {
        throw std::runtime_error(
            "Stereo ReSTIR v2 fusion requires matching eye color formats."
        );
    }

    std::map<std::string, std::string> defines;
    scene_data.get_defines(defines);
    left_gbuffer.get_storage_image_format_defines(defines);
    uint32_t visibility_ray_mask = 0xFF ^ 0x02;
    uint32_t ray_mask = 0xFF;
    if(native_opt.shade_all_explicit_lights)
        ray_mask ^= 0x02;

    defines["DISPATCH_WIDTH"] = std::to_string(DISPATCH_WIDTH);
    defines["DISPATCH_HEIGHT"] = std::to_string(DISPATCH_HEIGHT);
    defines["VISIBILITY_RAY_MASK"] = std::to_string(visibility_ray_mask);
    defines["RAY_MASK"] = std::to_string(ray_mask);
    defines["MAX_BOUNCES"] = std::to_string(native_opt.max_bounces);
    defines["CANONICAL_SAMPLES"] = std::to_string(native_opt.canonical_samples);
    defines["TEMPORAL_REUSE_ATTEMPTS"] =
        std::to_string(native_opt.temporal_reuse_search_attempts);
    defines["MAX_SPATIAL_SAMPLES"] = std::to_string(native_opt.spatial_samples);
    if(!native_opt.opaque_only)
        defines["STOCHASTIC_ALPHA_BLENDING"];
    if(native_opt.shade_all_explicit_lights)
        defines["SHADE_ALL_EXPLICIT_LIGHTS"];
    if(native_opt.shade_fake_indirect)
        defines["SHADE_FAKE_INDIRECT"];
    if(native_opt.regularization_gamma > 0)
        defines["PATH_SPACE_REGULARIZATION"] =
            std::to_string(native_opt.regularization_gamma);

    light_sampling_weights weights = native_opt.sampling_weights;
    if(native_opt.shade_all_explicit_lights)
    {
        weights.directional_lights = 0;
        weights.point_lights = 0;
    }
    add_defines(weights, defines);

    shader_source shader = {"shader/stereo_restir_v2_fusion.comp", defines};
    fusion_set.add(shader);
    fusion_set.set_binding_params(
        "envmap_alias_table", 1, vk::DescriptorBindingFlagBits::ePartiallyBound
    );
    fusion.init(
        shader,
        {
            &fusion_set,
            &scene_data.get_descriptors(),
            &scene_data.get_raster_descriptors()
        }
    );
}

void stereo_restir_v2_fusion_stage::update(uint32_t frame_index)
{
    clear_commands();
    vk::CommandBuffer cmd = begin_graphics(true);
    stage_timer.begin(cmd, dev->id, frame_index);

    auto left_reservoir = left_native->get_native_reservoir_view();
    auto right_reservoir = right_native->get_native_reservoir_view();
    if(!left_reservoir.ris_data || !left_reservoir.reconnection_data ||
       !left_reservoir.reconnection_radiance || !left_reservoir.rng_seeds ||
       !left_reservoir.path_record || !right_reservoir.ris_data ||
       !right_reservoir.reconnection_data || !right_reservoir.reconnection_radiance ||
       !right_reservoir.rng_seeds || !right_reservoir.path_record)
    {
        throw std::runtime_error("Stereo ReSTIR v2 Native reservoir snapshot is incomplete.");
    }

    auto bind_sampled = [&](std::string_view name, const render_target& target)
    {
        fusion_set.set_image(
            dev->id,
            name,
            {{gbuffer_sampler.get_sampler(dev->id), target.view, vk::ImageLayout::eGeneral}}
        );
    };
    auto bind_storage = [&](std::string_view name, const render_target& target)
    {
        fusion_set.set_image(
            dev->id,
            name,
            {{{}, target.view, vk::ImageLayout::eGeneral}}
        );
    };

    bind_sampled("depth_or_position_tex", left_gbuffer.depth);
    bind_sampled("normal_tex", left_gbuffer.normal);
    bind_sampled("flat_normal_tex", left_gbuffer.flat_normal);
    bind_sampled("albedo_tex", left_gbuffer.albedo);
    bind_sampled("curvature_tex", left_gbuffer.curvature);
    bind_sampled("material_tex", left_gbuffer.material);
    bind_sampled("right_depth_tex", right_gbuffer.depth);
    bind_sampled("right_normal_tex", right_gbuffer.normal);
    bind_sampled("right_flat_normal_tex", right_gbuffer.flat_normal);
    bind_sampled("right_albedo_tex", right_gbuffer.albedo);
    bind_sampled("right_curvature_tex", right_gbuffer.curvature);
    bind_sampled("right_material_tex", right_gbuffer.material);
    bind_sampled("left_surface_key_tex", left_gbuffer.screen_motion);
    bind_sampled("right_surface_key_tex", right_gbuffer.screen_motion);
    bind_sampled("left_emission_tex", left_gbuffer.emission);
    bind_sampled("right_emission_tex", right_gbuffer.emission);

    fusion_set.set_image("in_reservoir_ris_data_tex", *left_reservoir.ris_data);
    fusion_set.set_image("in_reservoir_reconnection_data_tex", *left_reservoir.reconnection_data);
    fusion_set.set_image("in_reservoir_reconnection_radiance_tex", *left_reservoir.reconnection_radiance);
    fusion_set.set_image("in_reservoir_rng_seeds_tex", *left_reservoir.rng_seeds);
    fusion_set.set_image("in_reservoir_path_record_tex", *left_reservoir.path_record);
    fusion_set.set_image("right_reservoir_ris_data_tex", *right_reservoir.ris_data);
    fusion_set.set_image("right_reservoir_reconnection_data_tex", *right_reservoir.reconnection_data);
    fusion_set.set_image("right_reservoir_reconnection_radiance_tex", *right_reservoir.reconnection_radiance);
    fusion_set.set_image("right_reservoir_rng_seeds_tex", *right_reservoir.rng_seeds);
    fusion_set.set_image("right_reservoir_path_record_tex", *right_reservoir.path_record);
    bind_storage("left_output_color", left_gbuffer.color);
    bind_storage("right_output_color", right_gbuffer.color);
    fusion_set.set_image("pair_lineage", pair_lineage);

    fusion.bind(cmd);
    fusion.push_descriptors(cmd, fusion_set, 0);
    fusion.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    fusion.set_descriptors(cmd, scene_data->get_raster_descriptors(), 0, 2);

    const auto& native_opt = left_native->get_options();
    fusion_push_constant_buffer pc;
    pc.config = make_config(native_opt, left_gbuffer, *scene_data);
    pc.sample_index =
        uint32_t(dev->ctx->get_frame_counter() * uint64_t(native_opt.passes)) +
        native_opt.rng_seed;
    pc.camera_index = uint32_t(native_opt.camera_index);
    pc.left_camera_index = uint32_t(native_opt.camera_index);
    pc.right_camera_index = uint32_t(right_native->get_options().camera_index);
    pc.stereo_reuse = opt.stereo_reuse ? 1u : 0u;
    fusion.push_constants(cmd, pc);

    uvec2 size = left_gbuffer.get_size();
    cmd.dispatch(
        (size.x + DISPATCH_WIDTH - 1) / DISPATCH_WIDTH,
        (size.y + DISPATCH_HEIGHT - 1) / DISPATCH_HEIGHT,
        1
    );

    vk::ImageMemoryBarrier color_barriers[2] = {
        {
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead,
            vk::ImageLayout::eGeneral,
            vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            left_gbuffer.color.image,
            left_gbuffer.color.get_range()
        },
        {
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead,
            vk::ImageLayout::eGeneral,
            vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            right_gbuffer.color.image,
            right_gbuffer.color.get_range()
        }
    };
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eAllCommands,
        {}, {}, {}, color_barriers
    );

    stage_timer.end(cmd, dev->id, frame_index);
    end_graphics(cmd, frame_index);
}

}
