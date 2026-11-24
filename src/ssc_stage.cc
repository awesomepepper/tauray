#include "ssc_stage.hh"

#include "log.hh"
#include "misc.hh"
#include "scene_stage.hh"
#include "shader_source.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace
{
using namespace tr;

constexpr uint32_t SSC_DISPATCH_WIDTH = 16;
constexpr uint32_t SSC_DISPATCH_HEIGHT = 16;
constexpr uint32_t SSC_SHADE_WORKLIST_ENTRY_BYTES =
    sizeof(uint32_t);

struct ssc_push_constant_buffer
{
    puvec2 display_size;
    uint32_t slots;
    float target_density;
    float density_tolerance;
    float shading_rate;
    float min_ray_dist;
    float visibility_epsilon;
    float edge_epsilon;
    float max_sample_history;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t tracing_mode;
    uint32_t shading_mode;
    uint32_t reprojection_mode;
    uint32_t rng_seed;
    uint32_t history_valid;
    uint32_t debug_stats;
    uint32_t samples;
    uint32_t previous_samples;
    float indirect_clamping;
    float film_radius;
    float russian_roulette_delta;
    int32_t antialiasing;
    float regularization_gamma;
};

struct stereo_push_constant_buffer
{
    puvec2 display_size;
    uint32_t left_camera_index;
    uint32_t right_camera_index;
    float sharpness;
    float depth_epsilon;
    uint32_t slots;
};

struct cache_hash_push_constant_buffer
{
    puvec2 display_size;
    uint32_t slots;
    uint32_t phase;
};

struct alignas(16) ssc_stereo_gpu_stats
{
    // [phase: before/after][eye: left/right][lane: xor/add/xor/add]
    uint32_t cache_hash[2][2][4];
    uint32_t correspondence_failed[2];
    uint32_t correspondence_accepted[2];
    uint32_t failure_output_mismatch[2];
    uint32_t symmetry_checked[2];
    uint32_t symmetry_mismatch[2];
    uint32_t neighborhood_changed[2];
};

struct ssc_shade_worklist_state
{
    uint32_t count;
    uint32_t overflow;
    vk::TraceRaysIndirectCommandKHR command;
    uint32_t padding[3];
};

struct alignas(16) ssc_gpu_stats
{
    uint32_t reprojection_attempts;
    uint32_t reprojected;
    uint32_t evicted;
    uint32_t primary_new_rays;

    uint32_t primary_validation_rays;
    uint32_t validation_passed;
    uint32_t validation_failed;
    uint32_t fallback_primary_rays;

    uint32_t shade_selected;
    uint32_t shade_forced;
    uint32_t shade_evaluated;
    uint32_t secondary_rays;

    uint32_t shadow_rays;
    uint32_t occupied_samples;
    uint32_t visible_samples;
    uint32_t empty_resolve_pixels;

    uint32_t nonfinite_radiance;
    uint32_t worklist_overflow;
    uint32_t invalid_masks;
    uint32_t invalid_first_hits;

    uint32_t resolve_reference_mismatch;
    uint32_t resolve_nearest_unshaded_hits;
    uint32_t reserved[2];
};

static_assert(sizeof(ssc_push_constant_buffer) == 100);
static_assert(sizeof(ssc_push_constant_buffer) <= 128);
static_assert(sizeof(stereo_push_constant_buffer) == 28);
static_assert(sizeof(cache_hash_push_constant_buffer) == 16);
static_assert(
    sizeof(ssc_stereo_gpu_stats) == 28u * sizeof(uint32_t)
);
static_assert(
    offsetof(ssc_shade_worklist_state, command) == 8u
);
static_assert(sizeof(ssc_shade_worklist_state) == 32u);
static_assert(sizeof(ssc_gpu_stats) == 24u * sizeof(uint32_t));

ssc_push_constant_buffer make_control(
    const ssc_stage::options& opt,
    uvec2 display_size,
    uint32_t sample_index,
    bool history_valid
){
    ssc_push_constant_buffer control{};
    control.display_size = puvec2(display_size);
    control.slots = opt.slots;
    control.target_density = opt.target_density;
    control.density_tolerance = opt.density_tolerance;
    control.shading_rate = opt.shading_rate;
    control.min_ray_dist = opt.min_ray_dist;
    control.visibility_epsilon = opt.visibility_epsilon;
    control.edge_epsilon = opt.edge_epsilon;
    control.max_sample_history = opt.max_sample_history;
    control.sample_index = sample_index;
    control.camera_index = uint32_t(opt.camera_index);
    control.tracing_mode = uint32_t(opt.tracing);
    control.shading_mode = uint32_t(opt.shading);
    control.reprojection_mode = uint32_t(opt.reprojection);
    control.rng_seed = opt.rng_seed;
    control.history_valid = history_valid ? 1u : 0u;
    control.debug_stats = opt.debug_stats ? 1u : 0u;
    control.samples = 1u;
    control.previous_samples = sample_index;
    control.indirect_clamping = opt.indirect_clamping;
    control.film_radius = opt.film_radius;
    control.russian_roulette_delta = opt.russian_roulette_delta;
    control.antialiasing = 0;
    control.regularization_gamma = opt.regularization_gamma;
    return control;
}

uvec3 workgroups(uvec2 size, uint32_t layers = 1u)
{
    return uvec3(
        (size.x + SSC_DISPATCH_WIDTH - 1u) / SSC_DISPATCH_WIDTH,
        (size.y + SSC_DISPATCH_HEIGHT - 1u) / SSC_DISPATCH_HEIGHT,
        layers
    );
}

uint64_t estimate_ssc_bytes(
    uvec2 size,
    uint32_t slots,
    uint32_t shade_worklist_capacity
)
{
    const uint64_t pixels =
        uint64_t(size.x) * uint64_t(size.y);

    // Two cache parities:
    // mask (4 B), packed first hit/RNG seed (16 B/slot), and
    // radiance/history (16 B/slot). Reprojection ownership adds another 4
    // B/slot. The remaining full-resolution images are primary analysis (8
    // B), three primary depth-analysis images (12 B), shade mask (4 B),
    // moments (16 B), depth (4 B), and hit (16 B).
    const uint64_t per_pixel =
        2u * 4u +
        uint64_t(slots) * (2u * (16u + 16u) + 4u) +
        8u + 3u * 4u + 4u + 16u + 4u + 16u;

    // The 15-entry histogram, threshold record, and double-buffered
    // two-value importance ranges are images too. When
    // indirect tracing is available, also account for the compact uint
    // worklist and its count/overflow/indirect-command state buffer.
    return pixels * per_pixel + 15u * 4u + 16u + 2u * 2u * 4u +
        uint64_t(shade_worklist_capacity) *
            SSC_SHADE_WORKLIST_ENTRY_BYTES +
        (shade_worklist_capacity != 0u ?
            sizeof(ssc_shade_worklist_state) : 0u);
}

uint64_t available_device_local_bytes(device& dev)
{
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(dev.allocator, budgets.data());
    const vk::PhysicalDeviceMemoryProperties memory =
        dev.physical.getMemoryProperties();

    uint64_t available = 0u;
    for(uint32_t i = 0u; i < memory.memoryHeapCount; ++i)
    {
        if(!(memory.memoryHeaps[i].flags &
             vk::MemoryHeapFlagBits::eDeviceLocal))
            continue;
        const uint64_t budget = budgets[i].budget;
        const uint64_t usage = budgets[i].usage;
        available += budget > usage ? budget - usage : 0u;
    }
    return available;
}

void set_render_target(
    push_descriptor_set& set,
    device_id id,
    std::string_view name,
    const render_target& target
){
    set.set_image(
        id,
        name,
        {{{}, target.view, vk::ImageLayout::eGeneral}}
    );
}

std::map<std::string, std::string> make_shader_defines(
    scene_stage& scene_data,
    const ssc_stage::options& opt
){
    std::map<std::string, std::string> defines;
    defines["DISPATCH_WIDTH"] = std::to_string(SSC_DISPATCH_WIDTH);
    defines["DISPATCH_HEIGHT"] = std::to_string(SSC_DISPATCH_HEIGHT);
    defines["CAMERA_PROJECTION_TYPE"] =
        std::to_string(int(opt.projection));
    // Light instances use mask bit 0x02. SSC traces its primary ray outside
    // path_tracer.glsl, so hide-lights must be reflected in this shared mask
    // as well as in the ordinary path-tracer entry point.
    defines["RAY_MASK"] = std::to_string(
        opt.hide_lights ? (0xFFu ^ 0x02u) : 0xFFu
    );
    defines["VISIBILITY_RAY_MASK"] =
        std::to_string(0xFFu ^ 0x02u);
    defines["MAX_BOUNCES"] = std::to_string(opt.max_bounces);

    if(opt.russian_roulette_delta > 0.0f)
        defines["USE_RUSSIAN_ROULETTE"];
    if(opt.hide_lights)
        defines["HIDE_LIGHTS"];
    if(opt.use_shadow_terminator_fix)
        defines["USE_SHADOW_TERMINATOR_FIX"];
    if(opt.regularization_gamma != 0.0f)
        defines["PATH_SPACE_REGULARIZATION"];
    if(opt.debug_stats)
        defines["SSC_DEBUG_STATS"];

    add_defines(opt.sampling_weights, defines);
    add_defines(opt.mis_mode, defines);
    add_defines(opt.bounce_mode, defines);
    add_defines(opt.tri_light_mode, defines);
    scene_data.get_defines(defines);
    return defines;
}

rt_shader_sources make_rt_sources(
    const std::string& raygen,
    const std::map<std::string, std::string>& defines
){
    return {
        {raygen, defines},
        {
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                {"shader/rt_common.rchit", defines},
                {"shader/rt_common.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                {"shader/rt_common_shadow.rchit", defines},
                {"shader/rt_common_shadow.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                {"shader/rt_common_point_light.rchit", defines},
                {},
                {"shader/rt_common_point_light.rint", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                {"shader/rt_common_shadow.rchit", defines},
                {},
                {"shader/rt_common_point_light.rint", defines}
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
    const gbuffer_target& output_target,
    const options& opt
):  single_device_stage(dev),
    scene_data(&ss),
    gbuffer_output(output_target),
    output_target(output_target.color),
    opt(opt),
    reproject(dev),
    reproject_set(dev),
    reproject_copy(dev),
    reproject_copy_set(dev),
    primary_depth_pipeline(dev),
    primary_depth_set(dev),
    primary_slope_pipeline(dev),
    primary_slope_set(dev),
    primary_analysis_pipeline(dev),
    primary_analysis_set(dev),
    first_hit(dev),
    first_hit_set(dev),
    shade_histogram_pipeline(dev),
    shade_histogram_set(dev),
    shade_threshold_pipeline(dev),
    shade_threshold_set(dev),
    shade_mask_pipeline(dev),
    shade_mask_set(dev),
    shade_finalize_pipeline(dev),
    shade_finalize_set(dev),
    shade(dev),
    shade_set(dev),
    fallback(dev),
    fallback_set(dev),
    resolve(dev),
    resolve_set(dev),
    stage_timer(dev, "stable sample caching"),
    reproject_timer(dev, "ssc reprojection"),
    primary_timer(dev, "ssc primary analysis"),
    shade_timer(dev, "ssc shading"),
    resolve_timer(dev, "ssc resolve")
{
    if(!this->output_target ||
       !this->gbuffer_output.diffuse ||
       !this->gbuffer_output.reflection ||
       !this->gbuffer_output.albedo ||
       !this->gbuffer_output.material ||
       !this->gbuffer_output.normal ||
       !this->gbuffer_output.pos ||
       !this->gbuffer_output.screen_motion ||
       !this->gbuffer_output.instance_id ||
       !this->gbuffer_output.linear_depth ||
       !this->gbuffer_output.emission ||
       !this->gbuffer_output.depth)
    {
        throw std::runtime_error(
            "SSC requires color, diffuse, reflection, albedo, material, "
            "normal, position, screen-motion, instance-id, linear-depth, "
            "emission, and projected-depth output targets."
        );
    }
    if(this->output_target.layer_count != 1u)
    {
        throw std::runtime_error(
            "Each SSC stage must receive exactly one output layer."
        );
    }
    if(this->output_target.format !=
       vk::Format::eR32G32B32A32Sfloat)
    {
        throw std::runtime_error(
            "SSC output must use R32G32B32A32Sfloat."
        );
    }
    if(this->opt.slots == 0u || this->opt.slots > 16u)
        throw std::runtime_error("SSC slot count must be in [1, 16].");
    if(this->opt.max_bounces == 0u)
    {
        throw std::runtime_error(
            "SSC requires at least one path-tracing bounce."
        );
    }
    if(this->opt.target_density < 1.0f ||
       this->opt.target_density > float(this->opt.slots))
    {
        throw std::runtime_error(
            "SSC target density must be between 1 and slot count."
        );
    }
    if(this->opt.density_tolerance < 0.0f ||
       this->opt.shading_rate < 0.0f ||
       this->opt.min_ray_dist <= 0.0f ||
       this->opt.visibility_epsilon < 0.0f ||
       this->opt.edge_epsilon < 0.0f ||
       this->opt.camera_index < 0)
    {
        throw std::runtime_error("Invalid SSC numeric option.");
    }
    if(this->opt.max_sample_history > 0.0f &&
       this->opt.max_sample_history < 1.0f)
    {
        throw std::runtime_error(
            "SSC max sample history must be zero or at least one."
        );
    }

    this->output_target.layout = vk::ImageLayout::eGeneral;
    const uvec2 size = this->output_target.size;
    const uint64_t pixel_count =
        uint64_t(size.x) * uint64_t(size.y);
    const uint64_t encoded_worklist_domain =
        pixel_count >
            std::numeric_limits<uint64_t>::max() /
                uint64_t(this->opt.slots) ?
            std::numeric_limits<uint64_t>::max() :
            pixel_count * uint64_t(this->opt.slots);
    if(encoded_worklist_domain > 0x7FFFFFFFu)
    {
        throw std::runtime_error(
            "SSC pixel_count * slots must not exceed 0x7fffffff "
            "because the high owner bit encodes visibility."
        );
    }
    const uint64_t desired_worklist_capacity =
        this->opt.shading == shade_mode::SINGLE ?
            pixel_count : encoded_worklist_domain;
    const bool indirect_supported =
        dev.rt_feats.rayTracingPipelineTraceRaysIndirect == VK_TRUE;
    const bool capacity_supported =
        desired_worklist_capacity > 0u &&
        desired_worklist_capacity <=
            std::numeric_limits<uint32_t>::max() &&
        encoded_worklist_domain <=
            std::numeric_limits<uint32_t>::max() &&
        desired_worklist_capacity <=
            dev.rt_props.maxRayDispatchInvocationCount &&
        desired_worklist_capacity <=
            std::numeric_limits<size_t>::max() /
                SSC_SHADE_WORKLIST_ENTRY_BYTES &&
        desired_worklist_capacity <=
            uint64_t(dev.props.limits.maxStorageBufferRange) /
                SSC_SHADE_WORKLIST_ENTRY_BYTES;
    this->compact_shading =
        this->opt.shading != shade_mode::MULTI &&
        indirect_supported &&
        capacity_supported;
    if(this->compact_shading)
    {
        this->shade_worklist_capacity =
            uint32_t(desired_worklist_capacity);
        TR_LOG(
            "SSC compact shading worklist enabled: capacity=",
            this->shade_worklist_capacity,
            " indirect_dispatch=1"
        );
    }
    else if(this->opt.shading != shade_mode::MULTI)
    {
        TR_WARN(
            "SSC compact shading worklist unavailable; using ",
            "full-screen masked ray dispatch (indirect_supported=",
            indirect_supported ? 1 : 0,
            ", desired_capacity=", desired_worklist_capacity,
            ", max_dispatch_invocations=",
            dev.rt_props.maxRayDispatchInvocationCount,
            ", max_storage_buffer_bytes=",
            dev.props.limits.maxStorageBufferRange, ")."
        );
    }

    const uint64_t required_bytes =
        estimate_ssc_bytes(
            size, this->opt.slots,
            this->shade_worklist_capacity
        ) + (this->opt.debug_stats ? sizeof(ssc_gpu_stats) : 0u);
    const uint64_t available_bytes =
        available_device_local_bytes(dev);
    TR_LOG(
        "SSC memory estimate: view=", this->opt.camera_index,
        "/", this->opt.view_count,
        " resolution=", size.x, "x", size.y,
        " slots=", this->opt.slots,
        " required_bytes=", required_bytes,
        " available_device_local_bytes=", available_bytes
    );
    if(required_bytes > available_bytes)
    {
        throw std::runtime_error(
            "SSC cache allocation preflight failed for resolution " +
            std::to_string(size.x) + "x" + std::to_string(size.y) +
            ", views " + std::to_string(this->opt.view_count) +
            " (allocating view " +
            std::to_string(this->opt.camera_index) + ")" +
            ", slots " + std::to_string(this->opt.slots) +
            ": requires " + std::to_string(required_bytes) +
            " bytes, but only " + std::to_string(available_bytes) +
            " device-local bytes are currently available."
        );
    }
    const vk::ImageUsageFlags usage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eTransferDst |
        vk::ImageUsageFlagBits::eTransferSrc;

    auto allocate = [&](std::optional<texture>& target,
                        uint32_t layers,
                        vk::Format format)
    {
        target.emplace(
            device_mask(dev),
            size,
            layers,
            format,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            usage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    };

    try
    {
      for(cache_textures& item: cache)
      {
        allocate(item.mask, 1u, vk::Format::eR32Uint);
        allocate(
            item.first_hit, this->opt.slots,
            vk::Format::eR32G32B32A32Uint
        );
        allocate(
            item.radiance, this->opt.slots,
            vk::Format::eR32G32B32A32Sfloat
        );
      }

      allocate(
          reprojection_owner, this->opt.slots,
          vk::Format::eR32Uint
      );
      allocate(primary_depth_min, 1u, vk::Format::eR32Uint);
      allocate(primary_depth_max, 1u, vk::Format::eR32Uint);
      allocate(primary_depth_slope, 1u, vk::Format::eR32Uint);
      allocate(primary_analysis, 1u, vk::Format::eR32G32Uint);
      shading_histogram.emplace(
          device_mask(dev),
          uvec2(15u, 1u),
          1u,
          vk::Format::eR32Uint,
          0, nullptr,
          vk::ImageTiling::eOptimal,
          usage,
          vk::ImageLayout::eGeneral,
          vk::SampleCountFlagBits::e1
      );
      shading_threshold.emplace(
          device_mask(dev),
          uvec2(1u),
          1u,
          vk::Format::eR32G32B32A32Uint,
          0, nullptr,
          vk::ImageTiling::eOptimal,
          usage,
          vk::ImageLayout::eGeneral,
          vk::SampleCountFlagBits::e1
      );
      for(size_t i = 0u; i < shading_importance_min.size(); ++i)
      {
          shading_importance_min[i].emplace(
              device_mask(dev),
              uvec2(1u),
              1u,
              vk::Format::eR32Uint,
              0, nullptr,
              vk::ImageTiling::eOptimal,
              usage,
              vk::ImageLayout::eGeneral,
              vk::SampleCountFlagBits::e1
          );
          shading_importance_max[i].emplace(
              device_mask(dev),
              uvec2(1u),
              1u,
              vk::Format::eR32Uint,
              0, nullptr,
              vk::ImageTiling::eOptimal,
              usage,
              vk::ImageLayout::eGeneral,
              vk::SampleCountFlagBits::e1
          );
      }
      allocate(shade_mask, 1u, vk::Format::eR32Uint);
      allocate(moments, 1u, vk::Format::eR32G32B32A32Sfloat);
      allocate(stable_depth, 1u, vk::Format::eR32Sfloat);
      allocate(stable_hit, 1u, vk::Format::eR32G32B32A32Uint);
      if(this->compact_shading)
      {
          shade_worklist = create_buffer(
              dev,
              {
                  {},
                  size_t(this->shade_worklist_capacity) *
                      SSC_SHADE_WORKLIST_ENTRY_BYTES,
                  vk::BufferUsageFlagBits::eStorageBuffer |
                      vk::BufferUsageFlagBits::eTransferDst,
                  vk::SharingMode::eExclusive
              },
              VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
          );
          shade_worklist_state = create_buffer(
              dev,
              {
                  {},
                  sizeof(ssc_shade_worklist_state),
                  vk::BufferUsageFlagBits::eStorageBuffer |
                      vk::BufferUsageFlagBits::eIndirectBuffer |
                      vk::BufferUsageFlagBits::eShaderDeviceAddress |
                      vk::BufferUsageFlagBits::eTransferDst,
                  vk::SharingMode::eExclusive
              },
              VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
          );
      }
      if(this->opt.debug_stats)
      {
          debug_stats_buffer = create_buffer(
              dev,
              {
                  {},
                  sizeof(ssc_gpu_stats),
                  vk::BufferUsageFlagBits::eStorageBuffer |
                      vk::BufferUsageFlagBits::eTransferDst |
                      vk::BufferUsageFlagBits::eTransferSrc,
                  vk::SharingMode::eExclusive
              },
              VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
          );
          for(vkm<vk::Buffer>& download: debug_stats_download)
          {
              download = create_download_buffer(
                  dev, sizeof(ssc_gpu_stats)
              );
          }
      }
    }
    catch(const std::exception& error)
    {
        throw std::runtime_error(
            "SSC cache allocation failed for resolution " +
            std::to_string(size.x) + "x" + std::to_string(size.y) +
            ", views " + std::to_string(this->opt.view_count) +
            " (allocating view " +
            std::to_string(this->opt.camera_index) + ")" +
            ", slots " + std::to_string(this->opt.slots) +
            ", required " + std::to_string(required_bytes) +
            " bytes: " + error.what()
        );
    }

    init_pipelines();
}

void ssc_stage::init_pipelines()
{
    auto defines = make_shader_defines(*scene_data, opt);
    if(compact_shading)
        defines["SSC_COMPACT_SHADE_WORKLIST"];

    {
        shader_source source("shader/ssc_reproject.comp", defines);
        reproject_set.add(source);
        reproject.init(
            source,
            {
                &reproject_set,
                &scene_data->get_descriptors(),
                &scene_data->get_temporal_tables()
            }
        );
    }
    {
        shader_source source(
            "shader/ssc_reproject_copy.comp", defines
        );
        reproject_copy_set.add(source);
        reproject_copy.init(
            source,
            {
                &reproject_copy_set,
                &scene_data->get_descriptors(),
                &scene_data->get_temporal_tables()
            }
        );
    }
    {
        shader_source source(
            "shader/ssc_primary_depth.comp", defines
        );
        primary_depth_set.add(source);
        primary_depth_pipeline.init(
            source,
            {
                &primary_depth_set,
                &scene_data->get_descriptors()
            }
        );
    }
    {
        shader_source source(
            "shader/ssc_primary_slope.comp", defines
        );
        primary_slope_set.add(source);
        primary_slope_pipeline.init(
            source,
            {
                &primary_slope_set,
                &scene_data->get_descriptors()
            }
        );
    }
    {
        shader_source source(
            "shader/ssc_primary_analysis.comp", defines
        );
        primary_analysis_set.add(source);
        primary_analysis_pipeline.init(
            source,
            {
                &primary_analysis_set,
                &scene_data->get_descriptors()
            }
        );
    }
    {
        rt_shader_sources sources = make_rt_sources(
            "shader/ssc_first_hit.rgen", defines
        );
        first_hit_set.add(sources);
        first_hit.init(
            sources,
            {&first_hit_set, &scene_data->get_descriptors()}
        );
    }
    {
        shader_source source(
            "shader/ssc_shade_histogram.comp", defines
        );
        shade_histogram_set.add(source);
        shade_histogram_pipeline.init(
            source, {&shade_histogram_set}
        );
    }
    {
        shader_source source(
            "shader/ssc_shade_threshold.comp", defines
        );
        shade_threshold_set.add(source);
        shade_threshold_pipeline.init(
            source, {&shade_threshold_set}
        );
    }
    {
        shader_source source("shader/ssc_shade_mask.comp", defines);
        shade_mask_set.add(source);
        shade_mask_pipeline.init(source, {&shade_mask_set});
    }
    if(compact_shading)
    {
        shader_source source(
            "shader/ssc_shade_finalize.comp", defines
        );
        shade_finalize_set.add(source);
        shade_finalize_pipeline.init(
            source, {&shade_finalize_set}
        );
    }
    {
        rt_shader_sources sources = make_rt_sources(
            "shader/ssc_shade.rgen", defines
        );
        shade_set.add(sources);
        shade.init(
            sources,
            {&shade_set, &scene_data->get_descriptors()}
        );
    }
    {
        rt_shader_sources sources = make_rt_sources(
            "shader/ssc_fallback.rgen", defines
        );
        fallback_set.add(sources);
        fallback.init(
            sources,
            {&fallback_set, &scene_data->get_descriptors()}
        );
    }
    {
        shader_source source("shader/ssc_resolve.comp", defines);
        resolve_set.add(source);
        resolve.init(
            source,
            {&resolve_set, &scene_data->get_descriptors()}
        );
    }
}

void ssc_stage::reset_accumulation(bool reset_sample_counter)
{
    (void)reset_sample_counter;
}

void ssc_stage::invalidate_history(history_reset_reason reason)
{
    if(reason == history_reset_reason::HARD)
    {
        pending_hard_reset = true;
        pending_radiance_reset = false;
        valid_history_frame = UINT64_MAX;
    }
    else if(!pending_hard_reset)
    {
        pending_radiance_reset = true;
    }
}

const render_target& ssc_stage::get_output() const
{
    return output_target;
}

render_target ssc_stage::get_moments() const
{
    return moments->get_layer_render_target(dev->id, 0u);
}

render_target ssc_stage::get_stable_depth() const
{
    return stable_depth->get_layer_render_target(dev->id, 0u);
}

render_target ssc_stage::get_stable_hit() const
{
    return stable_hit->get_layer_render_target(dev->id, 0u);
}

ssc_stage::cache_view ssc_stage::get_current_cache() const
{
    const cache_textures& current = cache[cache_parity];
    return {
        current.mask->get_layer_render_target(dev->id, 0u),
        current.first_hit->get_array_render_target(dev->id),
        current.radiance->get_array_render_target(dev->id)
    };
}

void ssc_stage::record_cache_read_barrier(
    vk::CommandBuffer cmd
) const
{
    barrier_cache(
        cmd,
        cache[cache_parity],
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
}

int ssc_stage::get_camera_index() const
{
    return opt.camera_index;
}

void ssc_stage::clear_uint_texture(
    vk::CommandBuffer cmd,
    const texture& tex,
    const std::array<uint32_t, 4>& value
){
    cmd.clearColorImage(
        tex.get_image(dev->id),
        vk::ImageLayout::eGeneral,
        vk::ClearColorValue(value),
        tex.get_array_render_target(dev->id).get_range()
    );
}

void ssc_stage::barrier(
    vk::CommandBuffer cmd,
    const texture& tex,
    vk::AccessFlags before,
    vk::AccessFlags after
) const
{
    vk::ImageMemoryBarrier image_barrier{
        before,
        after,
        vk::ImageLayout::eGeneral,
        vk::ImageLayout::eGeneral,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        tex.get_image(dev->id),
        {
            vk::ImageAspectFlagBits::eColor,
            0, VK_REMAINING_MIP_LEVELS,
            0, VK_REMAINING_ARRAY_LAYERS
        }
    };
    cmd.pipelineBarrier(
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eAllCommands,
        {},
        {}, {},
        image_barrier
    );
}

void ssc_stage::barrier_cache(
    vk::CommandBuffer cmd,
    const cache_textures& item,
    vk::AccessFlags before,
    vk::AccessFlags after
) const
{
    barrier(cmd, *item.mask, before, after);
    barrier(cmd, *item.first_hit, before, after);
    barrier(cmd, *item.radiance, before, after);
}

void ssc_stage::buffer_barrier(
    vk::CommandBuffer cmd,
    vk::Buffer buffer,
    vk::AccessFlags before,
    vk::AccessFlags after,
    vk::PipelineStageFlags before_stage,
    vk::PipelineStageFlags after_stage
){
    vk::BufferMemoryBarrier memory_barrier{
        before,
        after,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        buffer,
        0u,
        VK_WHOLE_SIZE
    };
    cmd.pipelineBarrier(
        before_stage,
        after_stage,
        {},
        {},
        memory_barrier,
        {}
    );
}

void ssc_stage::bind_debug_stats(push_descriptor_set& set)
{
    if(!opt.debug_stats)
        return;
    set.set_buffer(
        dev->id,
        "ssc_stats",
        {{*debug_stats_buffer, 0u, sizeof(ssc_gpu_stats)}}
    );
}

void ssc_stage::consume_debug_stats(uint32_t frame_index)
{
    if(!opt.debug_stats)
        return;

    debug_stats_slot& slot = debug_stats_slots[frame_index];
    if(!slot.pending)
        return;

    void* mapped = nullptr;
    VkResult result = vmaMapMemory(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation(),
        &mapped
    );
    if(result != VK_SUCCESS)
    {
        TR_ERR(
            "SSC GPU statistics map failed for frame ",
            slot.submitted_frame, ": VkResult=", int(result)
        );
        slot.pending = false;
        return;
    }

    result = vmaInvalidateAllocation(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation(),
        0u,
        VK_WHOLE_SIZE
    );

    ssc_gpu_stats stats{};
    if(result == VK_SUCCESS)
        std::memcpy(&stats, mapped, sizeof(stats));
    vmaUnmapMemory(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation()
    );

    if(result != VK_SUCCESS)
    {
        TR_ERR(
            "SSC GPU statistics invalidate failed for frame ",
            slot.submitted_frame, ": VkResult=", int(result)
        );
        slot.pending = false;
        return;
    }

    const uint32_t reprojection_dropped =
        stats.reprojection_attempts >= stats.reprojected ?
            stats.reprojection_attempts - stats.reprojected : 0u;
    const uint32_t primary_rays =
        stats.primary_new_rays + stats.primary_validation_rays;

    TR_LOG(
        "SSC_STATS frame=", slot.submitted_frame,
        " view=", opt.camera_index,
        " history_valid=", slot.history_valid ? 1 : 0,
        " gpu_ready=1",
        " reprojection_attempts=", stats.reprojection_attempts,
        " reprojected=", stats.reprojected,
        " reprojection_dropped=", reprojection_dropped,
        " evicted=", stats.evicted,
        " primary_rays=", primary_rays,
        " primary_new_rays=", stats.primary_new_rays,
        " primary_validation_rays=",
            stats.primary_validation_rays,
        " validation_passed=", stats.validation_passed,
        " validation_failed=", stats.validation_failed,
        " fallback_primary_rays=", stats.fallback_primary_rays,
        " shade_selected=", stats.shade_selected,
        " shade_forced=", stats.shade_forced,
        " shade_evaluated=", stats.shade_evaluated,
        " secondary_rays=", stats.secondary_rays,
        " shadow_rays=", stats.shadow_rays,
        " occupied_samples=", stats.occupied_samples,
        " visible_samples=", stats.visible_samples,
        " empty_resolve_pixels=", stats.empty_resolve_pixels,
        " nonfinite_radiance=", stats.nonfinite_radiance,
        " worklist_overflow=", stats.worklist_overflow,
        " invalid_masks=", stats.invalid_masks,
        " invalid_first_hits=", stats.invalid_first_hits,
        " resolve_reference_mismatch=",
            stats.resolve_reference_mismatch,
        " resolve_nearest_unshaded_hits=",
            stats.resolve_nearest_unshaded_hits
    );
    slot.pending = false;
}

void ssc_stage::record_reproject(vk::CommandBuffer cmd)
{
    cache_textures& source = cache[cache_parity];
    cache_textures& destination = cache[1u - cache_parity];
    reproject_set.set_image("src_mask", *source.mask);
    reproject_set.set_image_array(
        "src_first_hit", *source.first_hit
    );
    reproject_set.set_image_array(
        "src_radiance", *source.radiance
    );
    reproject_set.set_image("dst_mask", *destination.mask);
    reproject_set.set_image_array(
        "dst_first_hit", *destination.first_hit
    );
    reproject_set.set_image_array(
        "dst_radiance", *destination.radiance
    );
    reproject_set.set_image_array(
        "owner_map", *reprojection_owner
    );
    bind_debug_stats(reproject_set);

    reproject.bind(cmd);
    reproject.push_descriptors(cmd, reproject_set, 0);
    reproject.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    reproject.set_descriptors(
        cmd, scene_data->get_temporal_tables(), 0, 2
    );
    reproject.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_reproject_copy(vk::CommandBuffer cmd)
{
    cache_textures& source = cache[cache_parity];
    cache_textures& destination = cache[1u - cache_parity];
    reproject_copy_set.set_image("src_mask", *source.mask);
    reproject_copy_set.set_image_array(
        "src_first_hit", *source.first_hit
    );
    reproject_copy_set.set_image_array(
        "src_radiance", *source.radiance
    );
    reproject_copy_set.set_image("dst_mask", *destination.mask);
    reproject_copy_set.set_image_array(
        "dst_first_hit", *destination.first_hit
    );
    reproject_copy_set.set_image_array(
        "dst_radiance", *destination.radiance
    );
    reproject_copy_set.set_image_array(
        "owner_map", *reprojection_owner
    );
    bind_debug_stats(reproject_copy_set);

    reproject_copy.bind(cmd);
    reproject_copy.push_descriptors(cmd, reproject_copy_set, 0);
    reproject_copy.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    reproject_copy.set_descriptors(
        cmd, scene_data->get_temporal_tables(), 0, 2
    );
    reproject_copy.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size, opt.slots);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_primary_depth(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    primary_depth_set.set_image("cache_mask", *current.mask);
    primary_depth_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    primary_depth_set.set_image(
        "depth_min", *primary_depth_min
    );
    primary_depth_set.set_image(
        "depth_max", *primary_depth_max
    );

    primary_depth_pipeline.bind(cmd);
    primary_depth_pipeline.push_descriptors(
        cmd, primary_depth_set, 0
    );
    primary_depth_pipeline.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    primary_depth_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(
        output_target.size, opt.slots
    );
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_primary_slope(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    primary_slope_set.set_image("cache_mask", *current.mask);
    primary_slope_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    primary_slope_set.set_image(
        "depth_min", *primary_depth_min
    );
    primary_slope_set.set_image(
        "depth_slope", *primary_depth_slope
    );

    primary_slope_pipeline.bind(cmd);
    primary_slope_pipeline.push_descriptors(
        cmd, primary_slope_set, 0
    );
    primary_slope_pipeline.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    primary_slope_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(
        output_target.size, opt.slots
    );
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_primary_analysis(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    primary_analysis_set.set_image("cache_mask", *current.mask);
    primary_analysis_set.set_image(
        "depth_min", *primary_depth_min
    );
    primary_analysis_set.set_image(
        "depth_max", *primary_depth_max
    );
    primary_analysis_set.set_image(
        "depth_slope", *primary_depth_slope
    );
    primary_analysis_set.set_image(
        "analysis_out", *primary_analysis
    );

    primary_analysis_pipeline.bind(cmd);
    primary_analysis_pipeline.push_descriptors(
        cmd, primary_analysis_set, 0
    );
    primary_analysis_pipeline.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    primary_analysis_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_first_hit(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    first_hit_set.set_image("cache_mask", *current.mask);
    first_hit_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    first_hit_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    first_hit_set.set_image(
        "primary_analysis", *primary_analysis
    );
    bind_debug_stats(first_hit_set);

    first_hit.bind(cmd);
    first_hit.push_descriptors(cmd, first_hit_set, 0);
    first_hit.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    first_hit.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    first_hit.trace_rays(cmd, uvec3(output_target.size, 1u));
}

void ssc_stage::record_shade_mask(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    const uint32_t previous_index = 1u - (sample_index & 1u);
    shade_mask_set.set_image("cache_mask", *current.mask);
    shade_mask_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    shade_mask_set.set_image("output_mask", *shade_mask);
    shade_mask_set.set_image("threshold", *shading_threshold);
    shade_mask_set.set_image(
        "previous_min", *shading_importance_min[previous_index]
    );
    shade_mask_set.set_image(
        "previous_max", *shading_importance_max[previous_index]
    );
    if(compact_shading)
    {
        shade_mask_set.set_buffer(
            dev->id,
            "shade_worklist",
            {{*shade_worklist, 0u, VK_WHOLE_SIZE}}
        );
        shade_mask_set.set_buffer(
            dev->id,
            "shade_worklist_state",
            {{*shade_worklist_state, 0u, VK_WHOLE_SIZE}}
        );
    }
    bind_debug_stats(shade_mask_set);

    shade_mask_pipeline.bind(cmd);
    shade_mask_pipeline.push_descriptors(
        cmd, shade_mask_set, 0
    );
    shade_mask_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_shade_finalize(vk::CommandBuffer cmd)
{
    shade_finalize_set.set_buffer(
        dev->id,
        "shade_worklist",
        {{*shade_worklist, 0u, VK_WHOLE_SIZE}}
    );
    shade_finalize_set.set_buffer(
        dev->id,
        "shade_worklist_state",
        {{*shade_worklist_state, 0u, VK_WHOLE_SIZE}}
    );
    bind_debug_stats(shade_finalize_set);

    shade_finalize_pipeline.bind(cmd);
    shade_finalize_pipeline.push_descriptors(
        cmd, shade_finalize_set, 0
    );
    cmd.dispatch(1u, 1u, 1u);
}

void ssc_stage::record_shade_histogram(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    const uint32_t current_index = sample_index & 1u;
    const uint32_t previous_index = 1u - current_index;
    shade_histogram_set.set_image("cache_mask", *current.mask);
    shade_histogram_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    shade_histogram_set.set_image(
        "histogram", *shading_histogram
    );
    shade_histogram_set.set_image(
        "previous_min", *shading_importance_min[previous_index]
    );
    shade_histogram_set.set_image(
        "previous_max", *shading_importance_max[previous_index]
    );
    shade_histogram_set.set_image(
        "current_min", *shading_importance_min[current_index]
    );
    shade_histogram_set.set_image(
        "current_max", *shading_importance_max[current_index]
    );

    shade_histogram_pipeline.bind(cmd);
    shade_histogram_pipeline.push_descriptors(
        cmd, shade_histogram_set, 0
    );
    shade_histogram_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::record_shade_threshold(vk::CommandBuffer cmd)
{
    shade_threshold_set.set_image(
        "histogram", *shading_histogram
    );
    shade_threshold_set.set_image(
        "threshold", *shading_threshold
    );

    shade_threshold_pipeline.bind(cmd);
    shade_threshold_pipeline.push_descriptors(
        cmd, shade_threshold_set, 0
    );
    shade_threshold_pipeline.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    cmd.dispatch(1u, 1u, 1u);
}

void ssc_stage::record_shade(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    shade_set.set_image("cache_mask", *current.mask);
    shade_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    shade_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    shade_set.set_image("shade_mask", *shade_mask);
    if(compact_shading)
    {
        shade_set.set_buffer(
            dev->id,
            "shade_worklist",
            {{*shade_worklist, 0u, VK_WHOLE_SIZE}}
        );
    }
    bind_debug_stats(shade_set);

    shade.bind(cmd);
    shade.push_descriptors(cmd, shade_set, 0);
    shade.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    shade.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    if(compact_shading)
    {
        shade.trace_rays_indirect(
            cmd,
            shade_worklist_state.get_address() +
                offsetof(ssc_shade_worklist_state, command)
        );
    }
    else
    {
        shade.trace_rays(
            cmd, uvec3(output_target.size, opt.slots)
        );
    }
}

void ssc_stage::record_fallback(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    fallback_set.set_image("cache_mask", *current.mask);
    fallback_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    fallback_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    bind_debug_stats(fallback_set);

    fallback.bind(cmd);
    fallback.push_descriptors(cmd, fallback_set, 0);
    fallback.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    fallback.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    fallback.trace_rays(cmd, uvec3(output_target.size, 1u));
}

void ssc_stage::record_resolve(vk::CommandBuffer cmd)
{
    cache_textures& current = cache[1u - cache_parity];
    resolve_set.set_image("cache_mask", *current.mask);
    resolve_set.set_image_array(
        "cache_first_hit", *current.first_hit
    );
    resolve_set.set_image_array(
        "cache_radiance", *current.radiance
    );
    set_render_target(
        resolve_set, dev->id, "output_color", output_target
    );
    resolve_set.set_image("output_moments", *moments);
    resolve_set.set_image("output_depth", *stable_depth);
    resolve_set.set_image("output_hit", *stable_hit);
    set_render_target(
        resolve_set, dev->id, "output_albedo",
        gbuffer_output.albedo
    );
    set_render_target(
        resolve_set, dev->id, "output_normal",
        gbuffer_output.normal
    );
    set_render_target(
        resolve_set, dev->id, "output_position",
        gbuffer_output.pos
    );
    set_render_target(
        resolve_set, dev->id, "output_screen_motion",
        gbuffer_output.screen_motion
    );
    set_render_target(
        resolve_set, dev->id, "output_instance_id",
        gbuffer_output.instance_id
    );
    set_render_target(
        resolve_set, dev->id, "output_linear_depth",
        gbuffer_output.linear_depth
    );
    set_render_target(
        resolve_set, dev->id, "output_material",
        gbuffer_output.material
    );
    set_render_target(
        resolve_set, dev->id, "output_diffuse",
        gbuffer_output.diffuse
    );
    set_render_target(
        resolve_set, dev->id, "output_reflection",
        gbuffer_output.reflection
    );
    set_render_target(
        resolve_set, dev->id, "output_emission",
        gbuffer_output.emission
    );
    set_render_target(
        resolve_set, dev->id, "output_projected_depth",
        gbuffer_output.depth
    );
    bind_debug_stats(resolve_set);

    resolve.bind(cmd);
    resolve.push_descriptors(cmd, resolve_set, 0);
    resolve.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    resolve.push_constants(
        cmd,
        make_control(
            opt, output_target.size, sample_index,
            history_valid_this_frame
        )
    );
    const uvec3 groups = workgroups(output_target.size);
    cmd.dispatch(groups.x, groups.y, groups.z);
}

void ssc_stage::update(uint32_t frame_index)
{
    // begin_frame() has already waited for this frame slot's fence, so a
    // download recorded MAX_FRAMES_IN_FLIGHT frames ago is safe to map.
    consume_debug_stats(frame_index);

    clear_commands();
    vk::CommandBuffer cmd = begin_graphics(true);
    stage_timer.begin(cmd, dev->id, frame_index);
    gbuffer_output.visit([&](render_target& target) {
        // Temporal post-processing may leave the previous frame's feature
        // images in transfer-source layout. Resolve overwrites every texel, so
        // discard the old contents and begin from a layout-independent state.
        target.transition_layout(
            cmd,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::eGeneral
        );
    });

    const uint64_t frame_counter = dev->ctx->get_frame_counter();
    if(!pending_hard_reset &&
       valid_history_frame != UINT64_MAX &&
       valid_history_frame + 1u != frame_counter)
    {
        pending_hard_reset = true;
        pending_radiance_reset = false;
        if(opt.debug_stats)
        {
            TR_LOG(
                "SSC_INVALIDATE reason=noncontiguous-frame mode=hard",
                " previous_frame=", valid_history_frame,
                " current_frame=", frame_counter
            );
        }
    }
    const vk::PipelineStageFlags stats_shader_stages =
        vk::PipelineStageFlagBits::eComputeShader |
        vk::PipelineStageFlagBits::eRayTracingShaderKHR;
    if(opt.debug_stats)
    {
        cmd.fillBuffer(
            *debug_stats_buffer, 0u, sizeof(ssc_gpu_stats), 0u
        );
        buffer_barrier(
            cmd,
            *debug_stats_buffer,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eTransfer,
            stats_shader_stages
        );
    }

    if(pending_hard_reset)
    {
        sample_index = 0u;
        valid_history_frame = UINT64_MAX;
        for(cache_textures& item: cache)
        {
            clear_uint_texture(cmd, *item.mask, {0u, 0u, 0u, 0u});
            clear_uint_texture(
                cmd, *item.radiance, {0u, 0u, 0u, 0u}
            );
            barrier(
                cmd, *item.mask,
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead |
                    vk::AccessFlagBits::eShaderWrite
            );
            barrier(
                cmd, *item.radiance,
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead |
                    vk::AccessFlagBits::eShaderWrite
            );
        }
    }
    else if(pending_radiance_reset)
    {
        for(cache_textures& item: cache)
        {
            clear_uint_texture(
                cmd, *item.radiance, {0u, 0u, 0u, 0u}
            );
            barrier(
                cmd, *item.radiance,
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead |
                    vk::AccessFlagBits::eShaderWrite
            );
        }
    }

    history_valid_this_frame =
        !pending_hard_reset &&
        valid_history_frame != UINT64_MAX &&
        valid_history_frame + 1u == frame_counter;

    cache_textures& destination = cache[1u - cache_parity];
    // Hard resets have already cleared both cache masks.
    if(!pending_hard_reset)
        clear_uint_texture(cmd, *destination.mask, {0u, 0u, 0u, 0u});
    clear_uint_texture(
        cmd, *reprojection_owner, {0u, 0u, 0u, 0u}
    );
    barrier(
        cmd, *destination.mask,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );
    barrier(
        cmd, *reprojection_owner,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );

    reproject_timer.begin(cmd, dev->id, frame_index);
    if(history_valid_this_frame)
    {
        record_reproject(cmd);
        if(opt.reprojection == reprojection_mode::TWO_PASS)
        {
            barrier(
                cmd, *reprojection_owner,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            record_reproject_copy(cmd);
        }
        barrier_cache(
            cmd,
            destination,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite
        );
    }
    reproject_timer.end(cmd, dev->id, frame_index);

    primary_timer.begin(cmd, dev->id, frame_index);
    clear_uint_texture(
        cmd, *primary_depth_min,
        {0x7F800000u, 0u, 0u, 0u}
    );
    clear_uint_texture(
        cmd, *primary_depth_max, {0u, 0u, 0u, 0u}
    );
    clear_uint_texture(
        cmd, *primary_depth_slope, {0u, 0u, 0u, 0u}
    );
    barrier(
        cmd, *primary_depth_min,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );
    barrier(
        cmd, *primary_depth_max,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );
    barrier(
        cmd, *primary_depth_slope,
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );
    record_primary_depth(cmd);
    barrier(
        cmd, *primary_depth_min,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    barrier(
        cmd, *primary_depth_max,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    record_primary_slope(cmd);
    barrier(
        cmd, *primary_depth_slope,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    record_primary_analysis(cmd);
    barrier(
        cmd, *primary_analysis,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    record_first_hit(cmd);
    barrier_cache(
        cmd,
        destination,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead |
            vk::AccessFlagBits::eShaderWrite
    );
    primary_timer.end(cmd, dev->id, frame_index);

    shade_timer.begin(cmd, dev->id, frame_index);
    if(opt.shading == shade_mode::ADAPTIVE)
    {
        const uint32_t current_range_index = sample_index & 1u;
        const uint32_t previous_range_index =
            1u - current_range_index;
        texture& current_min =
            *shading_importance_min[current_range_index];
        texture& current_max =
            *shading_importance_max[current_range_index];
        texture& previous_min =
            *shading_importance_min[previous_range_index];
        texture& previous_max =
            *shading_importance_max[previous_range_index];
        clear_uint_texture(
            cmd, *shading_histogram, {0u, 0u, 0u, 0u}
        );
        clear_uint_texture(
            cmd, current_min, {0x7F800000u, 0u, 0u, 0u}
        );
        clear_uint_texture(
            cmd, current_max, {0u, 0u, 0u, 0u}
        );
        if(!history_valid_this_frame)
        {
            clear_uint_texture(
                cmd, previous_min,
                {0x7F800000u, 0u, 0u, 0u}
            );
            clear_uint_texture(
                cmd, previous_max, {0u, 0u, 0u, 0u}
            );
        }
        barrier(
            cmd, *shading_histogram,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite
        );
        barrier(
            cmd, current_min,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
        );
        barrier(
            cmd, current_max,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
        );
        barrier(
            cmd, previous_min,
            history_valid_this_frame ?
                vk::AccessFlagBits::eShaderWrite :
                vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead
        );
        barrier(
            cmd, previous_max,
            history_valid_this_frame ?
                vk::AccessFlagBits::eShaderWrite :
                vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead
        );
        record_shade_histogram(cmd);
        barrier(
            cmd, *shading_histogram,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
        record_shade_threshold(cmd);
        barrier(
            cmd, *shading_threshold,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
    }
    if(compact_shading)
    {
        cmd.fillBuffer(
            *shade_worklist_state,
            0u,
            VK_WHOLE_SIZE,
            0u
        );
        buffer_barrier(
            cmd,
            *shade_worklist_state,
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite
        );
    }
    record_shade_mask(cmd);
    barrier(
        cmd, *shade_mask,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    if(compact_shading)
    {
        buffer_barrier(
            cmd,
            *shade_worklist_state,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite
        );
        record_shade_finalize(cmd);
        buffer_barrier(
            cmd,
            *shade_worklist,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
        buffer_barrier(
            cmd,
            *shade_worklist_state,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eIndirectCommandRead
        );
    }
    record_shade(cmd);
    if(opt.shading == shade_mode::ADAPTIVE)
    {
        // Adaptive mode's requested rate is a strict total shading budget.
        // A fallback ray would be additional, unbudgeted work; unresolved
        // pixels are therefore allowed while a cold cache converges.
        barrier_cache(
            cmd, destination,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
    }
    else
    {
        barrier_cache(
            cmd, destination,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite
        );
        record_fallback(cmd);
        barrier_cache(
            cmd, destination,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
    }
    shade_timer.end(cmd, dev->id, frame_index);

    resolve_timer.begin(cmd, dev->id, frame_index);
    record_resolve(cmd);
    resolve_timer.end(cmd, dev->id, frame_index);

    if(opt.debug_stats)
    {
        buffer_barrier(
            cmd,
            *debug_stats_buffer,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            stats_shader_stages,
            vk::PipelineStageFlagBits::eTransfer
        );
        cmd.copyBuffer(
            *debug_stats_buffer,
            *debug_stats_download[frame_index],
            {{
                0u,
                0u,
                sizeof(ssc_gpu_stats)
            }}
        );
        buffer_barrier(
            cmd,
            *debug_stats_download[frame_index],
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead,
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost
        );
    }

    stage_timer.end(cmd, dev->id, frame_index);
    end_graphics(cmd, frame_index);

    if(opt.debug_stats)
    {
        debug_stats_slots[frame_index] = {
            frame_counter,
            history_valid_this_frame,
            true
        };
        // Keep an immediate eligibility record for very short runs. The full
        // GPU record for this submitted frame is emitted asynchronously when
        // its frame slot is reused.
        TR_LOG(
            "SSC_STATS frame=", frame_counter,
            " view=", opt.camera_index,
            " history_valid=",
            history_valid_this_frame ? 1 : 0,
            " gpu_ready=0"
        );
    }

    cache_parity = 1u - cache_parity;
    valid_history_frame = frame_counter;
    pending_hard_reset = false;
    pending_radiance_reset = false;
    ++sample_index;
}

ssc_stereo_stage::ssc_stereo_stage(
    device& dev,
    scene_stage& ss,
    const ssc_stage& left,
    const ssc_stage& right,
    render_target left_output,
    render_target right_output,
    const options& opt
):  single_device_stage(dev),
    scene_data(&ss),
    left(&left),
    right(&right),
    output{left_output, right_output},
    opt(opt),
    blend(dev),
    blend_set(dev),
    cache_hash(dev),
    cache_hash_set(dev),
    validate(dev),
    validate_set(dev),
    stage_timer(dev, "ssc stereo fusion")
{
    if(!output[0] || !output[1] ||
       output[0].size != output[1].size ||
       output[0].size != left.get_output().size ||
       output[1].size != right.get_output().size)
    {
        throw std::runtime_error(
            "SSC stereo inputs and outputs must have equal dimensions."
        );
    }
    if(output[0].format != vk::Format::eR32G32B32A32Sfloat ||
       output[1].format != vk::Format::eR32G32B32A32Sfloat)
    {
        throw std::runtime_error(
            "SSC stereo outputs must use R32G32B32A32Sfloat."
        );
    }
    if(left.opt.projection != right.opt.projection)
    {
        throw std::runtime_error(
            "SSC stereo views must use the same projection type."
        );
    }
    if(left.opt.slots != right.opt.slots)
    {
        throw std::runtime_error(
            "SSC stereo views must use the same cache slot count."
        );
    }
    output[0].layout = vk::ImageLayout::eGeneral;
    output[1].layout = vk::ImageLayout::eGeneral;

    std::map<std::string, std::string> defines;
    defines["DISPATCH_WIDTH"] =
        std::to_string(SSC_DISPATCH_WIDTH);
    defines["DISPATCH_HEIGHT"] =
        std::to_string(SSC_DISPATCH_HEIGHT);
    defines["CAMERA_PROJECTION_TYPE"] =
        std::to_string(int(left.opt.projection));
    scene_data->get_defines(defines);

    shader_source source("shader/ssc_stereo.comp", defines);
    blend_set.add(source);
    blend.init(
        source,
        {&blend_set, &scene_data->get_descriptors()}
    );

    if(this->opt.debug_stats)
    {
        shader_source hash_source(
            "shader/ssc_cache_hash.comp", defines
        );
        cache_hash_set.add(hash_source);
        cache_hash.init(hash_source, {&cache_hash_set});

        auto validation_defines = defines;
        validation_defines["SSC_STEREO_VALIDATE"];
        shader_source validation_source(
            "shader/ssc_stereo.comp", validation_defines
        );
        validate_set.add(validation_source);
        validate.init(
            validation_source,
            {&validate_set, &scene_data->get_descriptors()}
        );

        debug_stats_buffer = create_buffer(
            dev,
            {
                {},
                sizeof(ssc_stereo_gpu_stats),
                vk::BufferUsageFlagBits::eStorageBuffer |
                    vk::BufferUsageFlagBits::eTransferDst |
                    vk::BufferUsageFlagBits::eTransferSrc,
                vk::SharingMode::eExclusive
            },
            VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
        );
        for(vkm<vk::Buffer>& download: debug_stats_download)
        {
            download = create_download_buffer(
                dev, sizeof(ssc_stereo_gpu_stats)
            );
        }
    }
}

void ssc_stereo_stage::consume_debug_stats(uint32_t frame_index)
{
    if(!opt.debug_stats)
        return;

    debug_stats_slot& slot = debug_stats_slots[frame_index];
    if(!slot.pending)
        return;

    void* mapped = nullptr;
    VkResult result = vmaMapMemory(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation(),
        &mapped
    );
    if(result != VK_SUCCESS)
    {
        TR_ERR(
            "SSC stereo GPU statistics map failed for frame ",
            slot.submitted_frame, ": VkResult=", int(result)
        );
        slot.pending = false;
        return;
    }

    result = vmaInvalidateAllocation(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation(),
        0u,
        VK_WHOLE_SIZE
    );
    ssc_stereo_gpu_stats stats{};
    if(result == VK_SUCCESS)
        std::memcpy(&stats, mapped, sizeof(stats));
    vmaUnmapMemory(
        dev->allocator,
        debug_stats_download[frame_index].get_allocation()
    );
    if(result != VK_SUCCESS)
    {
        TR_ERR(
            "SSC stereo GPU statistics invalidate failed for frame ",
            slot.submitted_frame, ": VkResult=", int(result)
        );
        slot.pending = false;
        return;
    }

    bool eye_cache_unchanged[2] = {true, true};
    for(uint32_t eye = 0u; eye < 2u; ++eye)
    for(uint32_t lane = 0u; lane < 4u; ++lane)
    {
        eye_cache_unchanged[eye] &=
            stats.cache_hash[0][eye][lane] ==
            stats.cache_hash[1][eye][lane];
    }
    const bool cache_unchanged =
        eye_cache_unchanged[0] && eye_cache_unchanged[1];
    const uint32_t failure_mismatch =
        stats.failure_output_mismatch[0] +
        stats.failure_output_mismatch[1];
    const uint32_t symmetry_mismatch =
        stats.symmetry_mismatch[0] +
        stats.symmetry_mismatch[1];
    const uint32_t failed =
        stats.correspondence_failed[0] +
        stats.correspondence_failed[1];
    const uint32_t accepted =
        stats.correspondence_accepted[0] +
        stats.correspondence_accepted[1];
    const uint32_t checked =
        stats.symmetry_checked[0] +
        stats.symmetry_checked[1];
    const uint32_t neighborhood_changed =
        stats.neighborhood_changed[0] +
        stats.neighborhood_changed[1];
    const uint32_t expected_pixels =
        output[0].size.x * output[0].size.y * 2u;

    TR_LOG(
        "SSC_STEREO_STATS frame=", slot.submitted_frame,
        " gpu_ready=1",
        " native_cache_unchanged=", cache_unchanged ? 1 : 0,
        " left_cache_unchanged=",
            eye_cache_unchanged[0] ? 1 : 0,
        " right_cache_unchanged=",
            eye_cache_unchanged[1] ? 1 : 0,
        " correspondence_failed=", failed,
        " correspondence_accepted=", accepted,
        " failure_output_mismatch=", failure_mismatch,
        " symmetry_checked=", checked,
        " symmetry_expected=", expected_pixels,
        " symmetry_mismatch=", symmetry_mismatch,
        " neighborhood_changed=", neighborhood_changed,
        " left_correspondence_failed=",
            stats.correspondence_failed[0],
        " right_correspondence_failed=",
            stats.correspondence_failed[1],
        " left_correspondence_accepted=",
            stats.correspondence_accepted[0],
        " right_correspondence_accepted=",
            stats.correspondence_accepted[1],
        " left_failure_output_mismatch=",
            stats.failure_output_mismatch[0],
        " right_failure_output_mismatch=",
            stats.failure_output_mismatch[1],
        " left_symmetry_checked=", stats.symmetry_checked[0],
        " right_symmetry_checked=", stats.symmetry_checked[1],
        " left_symmetry_mismatch=", stats.symmetry_mismatch[0],
        " right_symmetry_mismatch=", stats.symmetry_mismatch[1],
        " left_neighborhood_changed=",
            stats.neighborhood_changed[0],
        " right_neighborhood_changed=",
            stats.neighborhood_changed[1],
        " left_hash_before_0=", stats.cache_hash[0][0][0],
        " left_hash_before_1=", stats.cache_hash[0][0][1],
        " left_hash_before_2=", stats.cache_hash[0][0][2],
        " left_hash_before_3=", stats.cache_hash[0][0][3],
        " left_hash_after_0=", stats.cache_hash[1][0][0],
        " left_hash_after_1=", stats.cache_hash[1][0][1],
        " left_hash_after_2=", stats.cache_hash[1][0][2],
        " left_hash_after_3=", stats.cache_hash[1][0][3],
        " right_hash_before_0=", stats.cache_hash[0][1][0],
        " right_hash_before_1=", stats.cache_hash[0][1][1],
        " right_hash_before_2=", stats.cache_hash[0][1][2],
        " right_hash_before_3=", stats.cache_hash[0][1][3],
        " right_hash_after_0=", stats.cache_hash[1][1][0],
        " right_hash_after_1=", stats.cache_hash[1][1][1],
        " right_hash_after_2=", stats.cache_hash[1][1][2],
        " right_hash_after_3=", stats.cache_hash[1][1][3]
    );
    slot.pending = false;
}

void ssc_stereo_stage::update(uint32_t frame_index)
{
    consume_debug_stats(frame_index);

    clear_commands();
    vk::CommandBuffer cmd = begin_graphics(true);
    stage_timer.begin(cmd, dev->id, frame_index);
    const uint64_t frame_counter = dev->ctx->get_frame_counter();
    output[0].transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);
    output[1].transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);

    // Fusion consumes the c_s-weighted resolve products. Native cache records
    // are read only by the optional integrity hash below.
    left->record_cache_read_barrier(cmd);
    right->record_cache_read_barrier(cmd);
    ssc_stage::cache_view left_cache = left->get_current_cache();
    ssc_stage::cache_view right_cache = right->get_current_cache();
    render_target left_moments = left->get_moments();
    render_target right_moments = right->get_moments();

    auto bind_blend_targets = [&](push_descriptor_set& set) {
        set_render_target(
            set, dev->id, "left_color", left->get_output()
        );
        set_render_target(
            set, dev->id, "right_color", right->get_output()
        );
        set_render_target(
            set, dev->id, "left_moments", left_moments
        );
        set_render_target(
            set, dev->id, "right_moments", right_moments
        );
        set_render_target(
            set, dev->id, "left_depth", left->get_stable_depth()
        );
        set_render_target(
            set, dev->id, "right_depth", right->get_stable_depth()
        );
        set_render_target(
            set, dev->id, "left_hit", left->get_stable_hit()
        );
        set_render_target(
            set, dev->id, "right_hit", right->get_stable_hit()
        );
        set_render_target(
            set, dev->id, "left_output", output[0]
        );
        set_render_target(
            set, dev->id, "right_output", output[1]
        );
    };
    bind_blend_targets(blend_set);

    auto stats_buffer_barrier = [&](
        vk::AccessFlags before,
        vk::AccessFlags after,
        vk::PipelineStageFlags before_stage,
        vk::PipelineStageFlags after_stage
    ){
        vk::BufferMemoryBarrier memory_barrier{
            before,
            after,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            *debug_stats_buffer,
            0u,
            VK_WHOLE_SIZE
        };
        cmd.pipelineBarrier(
            before_stage, after_stage, {},
            {}, memory_barrier, {}
        );
    };

    auto record_cache_hash = [&](uint32_t phase) {
        // Push descriptors are consumed by push_descriptors(). Re-queue every
        // write for the post-validation hash because binding the validation
        // pipeline makes the previous push-descriptor state incompatible.
        set_render_target(
            cache_hash_set, dev->id, "left_mask",
            left_cache.mask
        );
        set_render_target(
            cache_hash_set, dev->id, "right_mask",
            right_cache.mask
        );
        set_render_target(
            cache_hash_set, dev->id, "left_first_hit",
            left_cache.first_hit
        );
        set_render_target(
            cache_hash_set, dev->id, "right_first_hit",
            right_cache.first_hit
        );
        set_render_target(
            cache_hash_set, dev->id, "left_radiance",
            left_cache.radiance
        );
        set_render_target(
            cache_hash_set, dev->id, "right_radiance",
            right_cache.radiance
        );
        cache_hash_set.set_buffer(
            dev->id,
            "stereo_stats",
            {{*debug_stats_buffer, 0u, sizeof(ssc_stereo_gpu_stats)}}
        );
        cache_hash.bind(cmd);
        cache_hash.push_descriptors(cmd, cache_hash_set, 0);
        cache_hash_push_constant_buffer hash_control{};
        hash_control.display_size = puvec2(output[0].size);
        hash_control.slots = left->opt.slots;
        hash_control.phase = phase;
        cache_hash.push_constants(cmd, hash_control);
        const uvec3 hash_groups = workgroups(
            output[0].size, 2u * left->opt.slots
        );
        cmd.dispatch(
            hash_groups.x, hash_groups.y, hash_groups.z
        );
    };

    if(opt.debug_stats)
    {
        cmd.fillBuffer(
            *debug_stats_buffer,
            0u,
            sizeof(ssc_stereo_gpu_stats),
            0u
        );
        stats_buffer_barrier(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead |
                vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eComputeShader
        );

        record_cache_hash(0u);
    }

    blend.bind(cmd);
    blend.push_descriptors(cmd, blend_set, 0);
    blend.set_descriptors(
        cmd, scene_data->get_descriptors(), 0, 1
    );
    stereo_push_constant_buffer control{};
    control.display_size = puvec2(output[0].size);
    control.left_camera_index =
        uint32_t(left->get_camera_index());
    control.right_camera_index =
        uint32_t(right->get_camera_index());
    control.sharpness = opt.sharpness;
    control.depth_epsilon = opt.depth_epsilon;
    control.slots = left->opt.slots;
    blend.push_constants(cmd, control);
    const uvec3 groups = workgroups(output[0].size, 2u);
    cmd.dispatch(groups.x, groups.y, groups.z);

    if(opt.debug_stats)
    {
        std::array<vk::ImageMemoryBarrier, 2> output_barriers;
        for(uint32_t eye = 0u; eye < 2u; ++eye)
        {
            output_barriers[eye] = {
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead,
                vk::ImageLayout::eGeneral,
                vk::ImageLayout::eGeneral,
                VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED,
                output[eye].image,
                output[eye].get_range()
            };
        }
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eComputeShader,
            {}, {}, {}, output_barriers
        );

        set_render_target(
            validate_set, dev->id, "left_color",
            right->get_output()
        );
        set_render_target(
            validate_set, dev->id, "right_color",
            left->get_output()
        );
        set_render_target(
            validate_set, dev->id, "left_moments",
            right_moments
        );
        set_render_target(
            validate_set, dev->id, "right_moments",
            left_moments
        );
        set_render_target(
            validate_set, dev->id, "left_depth",
            right->get_stable_depth()
        );
        set_render_target(
            validate_set, dev->id, "right_depth",
            left->get_stable_depth()
        );
        set_render_target(
            validate_set, dev->id, "left_hit",
            right->get_stable_hit()
        );
        set_render_target(
            validate_set, dev->id, "right_hit",
            left->get_stable_hit()
        );
        set_render_target(
            validate_set, dev->id, "left_output", output[1]
        );
        set_render_target(
            validate_set, dev->id, "right_output", output[0]
        );
        validate_set.set_buffer(
            dev->id,
            "stereo_stats",
            {{*debug_stats_buffer, 0u, sizeof(ssc_stereo_gpu_stats)}}
        );
        validate.bind(cmd);
        validate.push_descriptors(cmd, validate_set, 0);
        validate.set_descriptors(
            cmd, scene_data->get_descriptors(), 0, 1
        );
        stereo_push_constant_buffer validation_control = control;
        std::swap(
            validation_control.left_camera_index,
            validation_control.right_camera_index
        );
        validate.push_constants(cmd, validation_control);
        cmd.dispatch(groups.x, groups.y, groups.z);

        // The validation dispatch is read-only with respect to the cache.
        // Hashing it again after fusion catches any future descriptor or
        // shader regression that accidentally writes native cache storage.
        record_cache_hash(1u);

        stats_buffer_barrier(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eTransfer
        );
        cmd.copyBuffer(
            *debug_stats_buffer,
            *debug_stats_download[frame_index],
            {{0u, 0u, sizeof(ssc_stereo_gpu_stats)}}
        );
        vk::BufferMemoryBarrier download_barrier{
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eHostRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            *debug_stats_download[frame_index],
            0u,
            VK_WHOLE_SIZE
        };
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eHost,
            {}, {}, download_barrier, {}
        );
    }

    stage_timer.end(cmd, dev->id, frame_index);
    end_graphics(cmd, frame_index);

    if(opt.debug_stats)
    {
        debug_stats_slots[frame_index] = {
            frame_counter,
            true
        };
        TR_LOG(
            "SSC_STEREO_STATS frame=", frame_counter,
            " gpu_ready=0"
        );
    }
}

}
