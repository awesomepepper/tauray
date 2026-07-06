#include "ssc_stage.hh"
#include "scene_stage.hh"
#include "misc.hh"
#include <array>
#include <cmath>

namespace
{
using namespace tr;

constexpr uint32_t DISPATCH_WIDTH = 16;
constexpr uint32_t DISPATCH_HEIGHT = 8;

struct ssc_push_constants
{
    puvec2 display_size;
    uint32_t layers;
    uint32_t target_count;
    float min_ray_dist;
    float visibility_epsilon;
    float target_density;
    float density_tolerance;
    float max_sample_history;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t sampling_mode;
    uint32_t shading_mode;
    uint32_t rng_seed;
    uint32_t history_valid;
    uint32_t samples;
    uint32_t previous_samples;
    float indirect_clamping;
    float film_radius;
    int antialiasing;
    float regularization_gamma;
};

static_assert(sizeof(ssc_push_constants) <= 128);

ssc_push_constants make_push_constants(
    const ssc_stage::options& opt,
    render_target output,
    uint32_t sample_index,
    bool history_valid
){
    ssc_push_constants pc;
    pc.display_size = output.size;
    pc.layers = opt.layers;
    pc.target_count = std::max(
        1u,
        std::min(opt.layers, uint32_t(std::ceil(opt.target_density)))
    );
    if(opt.sampling == ssc_stage::SINGLE_SAMPLING)
        pc.target_count = 1;
    else if(opt.sampling == ssc_stage::MULTI_SAMPLING)
        pc.target_count = opt.layers;

    pc.min_ray_dist = opt.min_ray_dist;
    pc.visibility_epsilon = opt.visibility_epsilon;
    pc.target_density = opt.target_density;
    pc.density_tolerance = opt.density_tolerance;
    pc.max_sample_history = opt.max_sample_history;
    pc.sample_index = sample_index;
    pc.camera_index = opt.camera_index;
    pc.sampling_mode = opt.sampling;
    pc.shading_mode = opt.shading;
    pc.rng_seed = opt.rng_seed;
    pc.history_valid = history_valid ? 1 : 0;
    pc.samples = 1;
    pc.previous_samples = 0;
    pc.indirect_clamping = 0.0f;
    pc.film_radius = 0.5f;
    pc.antialiasing = 0;
    pc.regularization_gamma = 0.0f;
    return pc;
}

vk::ImageSubresourceRange all_color_layers()
{
    return {
        vk::ImageAspectFlagBits::eColor,
        0, VK_REMAINING_MIP_LEVELS,
        0, VK_REMAINING_ARRAY_LAYERS
    };
}

rt_shader_sources make_rt_sources(
    const std::string& rgen,
    const std::map<std::string, std::string>& defines
){
    shader_source pl_rint("shader/rt_common_point_light.rint");
    shader_source shadow_chit("shader/rt_common_shadow.rchit");
    return {
        {rgen, defines},
        {
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                {"shader/rt_common.rchit", defines},
                {"shader/rt_common.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                shadow_chit,
                {"shader/rt_common_shadow.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                {"shader/rt_common_point_light.rchit", defines},
                {},
                pl_rint
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                shadow_chit,
                {},
                pl_rint
            }
        },
        {
            {"shader/rt_common.rmiss", defines},
            {"shader/rt_common_shadow.rmiss", defines}
        }
    };
}

}

namespace tr
{

ssc_stage::ssc_stage(
    device& dev,
    scene_stage& ss,
    render_target& output_target,
    const options& opt
):  single_device_stage(dev),
    scene_data(&ss),
    output_target(output_target),
    opt(opt),
    reproject(dev),
    reproject_set(dev),
    first_hit(dev),
    first_hit_set(dev),
    shade(dev),
    shade_set(dev),
    resolve(dev),
    resolve_set(dev),
    stage_timer(dev, "stable sample cache"),
    reproject_timer(dev, "ssc reproject"),
    first_hit_timer(dev, "ssc first hit"),
    shade_timer(dev, "ssc shade"),
    resolve_timer(dev, "ssc resolve")
{
    this->opt.layers = std::max(1u, std::min(this->opt.layers, 16u));

    vk::ImageUsageFlags usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eSampled;

    for(cache_textures& c: cache)
    {
        c.mask.emplace(
            dev,
            output_target.size,
            1,
            vk::Format::eR32Uint,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            usage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        c.first_hit.emplace(
            dev,
            output_target.size,
            this->opt.layers,
            vk::Format::eR32G32B32A32Uint,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            usage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        c.radiance.emplace(
            dev,
            output_target.size,
            this->opt.layers,
            vk::Format::eR32G32B32A32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            usage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    }

    output_target.layout = vk::ImageLayout::eGeneral;
    init_pipelines();
}

void ssc_stage::init_pipelines()
{
    std::map<std::string, std::string> defines;
    defines["DISPATCH_WIDTH"] = std::to_string(DISPATCH_WIDTH);
    defines["DISPATCH_HEIGHT"] = std::to_string(DISPATCH_HEIGHT);
    defines["MAX_BOUNCES"] = std::to_string(std::max(opt.max_bounces, 1u));
    defines["CAMERA_PROJECTION_TYPE"] = std::to_string(int(opt.projection));
    defines["VISIBILITY_RAY_MASK"] = std::to_string(0xFF ^ 0x02);
    defines["RAY_MASK"] = std::to_string(0xFF);
    scene_data->get_defines(defines);
    add_defines(opt.sampling_weights, defines);
    add_defines(opt.mis_mode, defines);
    add_defines(opt.bounce_mode, defines);
    add_defines(opt.tri_light_mode, defines);

    {
        shader_source shader = {"shader/ssc_reproject.comp", defines};
        reproject_set.add(shader);
        reproject.init(shader, {&reproject_set, &scene_data->get_descriptors()});
    }

    {
        rt_shader_sources src = make_rt_sources("shader/ssc_first_hit.rgen", defines);
        first_hit_set.add(src);
        first_hit.init(src, {&first_hit_set, &scene_data->get_descriptors()});
    }

    {
        rt_shader_sources src = make_rt_sources("shader/ssc_shade.rgen", defines);
        shade_set.add(src);
        shade.init(src, {&shade_set, &scene_data->get_descriptors()});
    }

    {
        shader_source shader = {"shader/ssc_resolve.comp", defines};
        resolve_set.add(shader);
        resolve.init(shader, {&resolve_set, &scene_data->get_descriptors()});
    }
}

void ssc_stage::reset_accumulation(bool reset_sample_counter)
{
    if(reset_sample_counter)
        sample_index = 0;
    valid_history_frame = UINT64_MAX;
}

void ssc_stage::barrier(
    vk::CommandBuffer cmd,
    const texture& tex,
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
        tex.get_image(dev->id),
        all_color_layers()
    };
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eAllCommands,
        {}, {}, {}, barrier
    );
}

void ssc_stage::barrier_cache(
    vk::CommandBuffer cmd,
    cache_textures& cache,
    vk::AccessFlags before,
    vk::AccessFlags after
){
    barrier(cmd, *cache.mask, before, after);
    barrier(cmd, *cache.first_hit, before, after);
    barrier(cmd, *cache.radiance, before, after);
}

void ssc_stage::clear_cache(vk::CommandBuffer cmd, cache_textures& cache)
{
    vk::ClearColorValue zero(std::array<uint32_t, 4>{0, 0, 0, 0});
    cmd.clearColorImage(
        cache.mask->get_image(dev->id),
        vk::ImageLayout::eGeneral,
        zero,
        all_color_layers()
    );
    barrier(cmd, *cache.mask, vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
}

void ssc_stage::record_reproject(vk::CommandBuffer cmd)
{
    cache_textures& src = cache[cache_parity];
    cache_textures& dst = cache[1 - cache_parity];
    reproject_set.set_image("src_mask", *src.mask);
    reproject_set.set_image_array("src_first_hit", *src.first_hit);
    reproject_set.set_image_array("src_radiance", *src.radiance);
    reproject_set.set_image("dst_mask", *dst.mask);
    reproject_set.set_image_array("dst_first_hit", *dst.first_hit);
    reproject_set.set_image_array("dst_radiance", *dst.radiance);

    reproject.bind(cmd);
    reproject.push_descriptors(cmd, reproject_set, 0);
    reproject.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    reproject.push_constants(cmd, make_push_constants(opt, output_target, sample_index, true));

    uvec2 wg = (output_target.size + uvec2(DISPATCH_WIDTH, DISPATCH_HEIGHT) - 1u) / uvec2(DISPATCH_WIDTH, DISPATCH_HEIGHT);
    cmd.dispatch(wg.x, wg.y, 1);
}

void ssc_stage::record_first_hit(vk::CommandBuffer cmd)
{
    cache_textures& dst = cache[1 - cache_parity];
    first_hit_set.set_image("cache_mask", *dst.mask);
    first_hit_set.set_image_array("cache_first_hit", *dst.first_hit);
    first_hit_set.set_image_array("cache_radiance", *dst.radiance);

    first_hit.bind(cmd);
    first_hit.push_descriptors(cmd, first_hit_set, 0);
    first_hit.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    first_hit.push_constants(cmd, make_push_constants(
        opt,
        output_target,
        sample_index,
        valid_history_frame != UINT64_MAX &&
        valid_history_frame + 1 == dev->ctx->get_frame_counter()
    ));
    first_hit.trace_rays(cmd, uvec3(output_target.size, 1));
}

void ssc_stage::record_shade(vk::CommandBuffer cmd)
{
    cache_textures& dst = cache[1 - cache_parity];
    shade_set.set_image("cache_mask", *dst.mask);
    shade_set.set_image_array("cache_first_hit", *dst.first_hit);
    shade_set.set_image_array("cache_radiance", *dst.radiance);

    shade.bind(cmd);
    shade.push_descriptors(cmd, shade_set, 0);
    shade.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    shade.push_constants(cmd, make_push_constants(opt, output_target, sample_index, true));
    shade.trace_rays(cmd, uvec3(output_target.size, 1));
}

void ssc_stage::record_resolve(vk::CommandBuffer cmd)
{
    cache_textures& dst = cache[1 - cache_parity];
    resolve_set.set_image("cache_mask", *dst.mask);
    resolve_set.set_image_array("cache_first_hit", *dst.first_hit);
    resolve_set.set_image_array("cache_radiance", *dst.radiance);
    resolve_set.set_image(dev->id, "out_color", {{{}, output_target.view, vk::ImageLayout::eGeneral}});

    resolve.bind(cmd);
    resolve.push_descriptors(cmd, resolve_set, 0);
    resolve.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
    resolve.push_constants(cmd, make_push_constants(opt, output_target, sample_index, true));

    uvec2 wg = (output_target.size + uvec2(DISPATCH_WIDTH, DISPATCH_HEIGHT) - 1u) / uvec2(DISPATCH_WIDTH, DISPATCH_HEIGHT);
    cmd.dispatch(wg.x, wg.y, 1);
}

void ssc_stage::update(uint32_t frame_index)
{
    clear_commands();

    vk::CommandBuffer cmd = begin_graphics(true);
    stage_timer.begin(cmd, dev->id, frame_index);

    output_target.transition_layout_temporary(cmd, vk::ImageLayout::eGeneral, true);

    cache_textures& src = cache[cache_parity];
    cache_textures& dst = cache[1 - cache_parity];
    const bool history_valid =
        valid_history_frame != UINT64_MAX &&
        valid_history_frame + 1 == dev->ctx->get_frame_counter();

    clear_cache(cmd, dst);

    if(history_valid)
    {
        reproject_timer.begin(cmd, dev->id, frame_index);
        barrier_cache(cmd, src, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
        record_reproject(cmd);
        barrier_cache(cmd, dst, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
        reproject_timer.end(cmd, dev->id, frame_index);
    }

    first_hit_timer.begin(cmd, dev->id, frame_index);
    record_first_hit(cmd);
    barrier_cache(cmd, dst, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    first_hit_timer.end(cmd, dev->id, frame_index);

    shade_timer.begin(cmd, dev->id, frame_index);
    record_shade(cmd);
    barrier_cache(cmd, dst, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    shade_timer.end(cmd, dev->id, frame_index);

    resolve_timer.begin(cmd, dev->id, frame_index);
    record_resolve(cmd);
    resolve_timer.end(cmd, dev->id, frame_index);

    stage_timer.end(cmd, dev->id, frame_index);
    end_graphics(cmd, frame_index);

    cache_parity = 1 - cache_parity;
    valid_history_frame = dev->ctx->get_frame_counter();
    sample_index++;
}

}
