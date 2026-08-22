#include "stereo_restir_v2_native_stage.hh"
#include "scene_stage.hh"
#include "gbuffer.hh"
#include "log.hh"
#include "misc.hh"
#include "rt_common.hh"

#include <cmath>
#include <limits>
#include <stdexcept>

#define DISPATCH_WIDTH 16
#define DISPATCH_HEIGHT 16
#define DISPATCH_SIZE uvec2(DISPATCH_WIDTH, DISPATCH_HEIGHT)

namespace
{
using namespace tr;

uint32_t native_sample_index(
    const stereo_restir_v2_native_stage::options& opt,
    uint64_t frame,
    uint32_t pass
){
    return uint32_t(frame * uint64_t(opt.passes) + pass) + opt.rng_seed;
}

struct restir_config
{
    gpu_shadow_mapping_parameters sm_params;
    puvec2 display_size;

    float min_ray_dist;
    float max_ray_dist;
    //float regularization_gamma;

    float reconnection_scale;
    float max_confidence;

    float min_spatial_radius;
    float max_spatial_radius;
};

struct canonical_push_constant_buffer
{
    restir_config config;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t first_pass;
};

struct temporal_push_constant_buffer
{
    restir_config config;
    float search_base_radius;
    float search_widening;
    uint32_t sample_index;
    uint32_t camera_index;
    pvec2 jitter;
    int permutation;
};

struct selection_push_constant_buffer
{
    restir_config config;
    uint32_t sample_index;
    uint32_t camera_index;
    puvec2 display_size;
};

struct spatial_trace_push_constant_buffer
{
    restir_config config;
    uint32_t sample_index;
    uint32_t camera_index;
};

struct spatial_gather_push_constant_buffer
{
    restir_config config;
    puvec2 display_size;
    uint32_t sample_index;
    uint32_t camera_index;
    uint32_t accumulated_samples;
    uint32_t update_sample_color;
};

struct spatial_selection_data
{
    uint candidate_key; // 2 bits per candidate, max 16 candidates.
    float total_confidence;
};

struct spatial_candidate_data
{
    pvec4 color_half_jacobian;
};

struct spatial_canonical_mis_data
{
    float mis_part;
};

restir_config get_restir_config(stereo_restir_v2_native_stage::options& opt, gbuffer_target& output, scene_stage& ss)
{
    uvec2 size = output.albedo.size;
    double normalized_reconnection_scale =
        double(opt.reconnection_scale) *
        double(opt.max_spatial_search_radius) / double(size.x);
    if(!std::isfinite(normalized_reconnection_scale) ||
       normalized_reconnection_scale > std::numeric_limits<float>::max())
    {
        throw std::invalid_argument(
            "Normalized Stereo ReSTIR v2 reconnection scale exceeds the float range."
        );
    }
    restir_config config;
    config.sm_params = create_shadow_mapping_parameters(opt.sm_filter, ss);
    config.display_size = output.get_size();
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

#define USED_BUFFERS \
    X(depth) \
    X(pos) \
    X(normal) \
    X(flat_normal) \
    X(curvature) \
    X(albedo) \
    X(emission) \
    X(material)

stereo_restir_v2_native_stage::stereo_restir_v2_native_stage(
    device& dev,
    scene_stage& ss,
    gbuffer_target& current_buffers,
    gbuffer_target& previous_buffers,
    const options& opt
):  single_device_stage(dev),
    scene_data(&ss),
    canonical(dev),
    canonical_set(dev),
    temporal(dev),
    temporal_set(dev),
    spatial_trace(dev),
    spatial_trace_set(dev),
    hybrid_resolve_mis(dev),
    hybrid_resolve_mis_set(dev),
    spatial_gather(dev),
    spatial_gather_set(dev),
    current_buffers(current_buffers),
    previous_buffers(previous_buffers),
    gbuf_sampler(
        dev, vk::Filter::eNearest, vk::Filter::eNearest,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0, true, false, false, 0
    ),
    opt(opt),
    stage_timer(dev, "restir"),
    canonical_timer(dev, "restir canonical"),
    temporal_timer(dev, "restir temporal"),
    trace_timer(dev, "restir trace"),
#ifdef TAURAY_ENABLE_GPU_PROFILING
    hybrid_retrace_timer(dev, "restir hybrid retrace"),
    hybrid_resolve_mis_timer(dev, "restir hybrid resolve mis"),
#endif
    gather_timer(dev, "restir gather")
{
    if(this->opt.passes == 0)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 requires at least one pass."
        );
    if(this->opt.canonical_samples == 0)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 requires at least one canonical sample."
        );
    if(this->opt.spatial_samples > 16)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 supports at most 16 spatial samples."
        );
    if(this->opt.max_bounces == 0 || this->opt.max_bounces > 16)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 supports between 1 and 16 path bounces."
        );
    if(!(this->opt.max_confidence >= 1.0f &&
         this->opt.max_confidence <= 32767.0f) ||
       std::floor(this->opt.max_confidence) != this->opt.max_confidence)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 max confidence must be an integer in [1, 32767]."
        );
    }
    if(!std::isfinite(this->opt.min_ray_dist) ||
       !std::isfinite(this->opt.max_ray_dist) ||
       this->opt.min_ray_dist < 0.0f ||
       this->opt.max_ray_dist <= this->opt.min_ray_dist)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 requires finite ray distances with 0 <= min < max."
        );
    }
    if(!std::isfinite(this->opt.min_spatial_search_radius) ||
       !std::isfinite(this->opt.max_spatial_search_radius) ||
       this->opt.min_spatial_search_radius < 0.0f ||
       this->opt.max_spatial_search_radius <
           this->opt.min_spatial_search_radius)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 requires finite spatial radii with 0 <= min <= max."
        );
    }
    if(!std::isfinite(this->opt.temporal_search_base_radius) ||
       !std::isfinite(this->opt.temporal_search_widening) ||
       this->opt.temporal_search_base_radius < 0.0f ||
       this->opt.temporal_search_widening < 0.0f)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 temporal search parameters must be finite and non-negative."
        );
    }
    if(!std::isfinite(this->opt.reconnection_scale) ||
       this->opt.reconnection_scale < 0.0f ||
       !std::isfinite(this->opt.regularization_gamma) ||
       this->opt.regularization_gamma < 0.0f)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 reconnection scale and regularization must be finite and non-negative."
        );
    }
    if(this->opt.camera_index < 0)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 camera index cannot be negative."
        );
    switch(this->opt.shift_map)
    {
    case RECONNECTION_SHIFT:
    case RANDOM_REPLAY_SHIFT:
    case HYBRID_SHIFT:
        break;
    default:
        throw std::invalid_argument(
            "Invalid Stereo ReSTIR v2 shift mapping type."
        );
    }
    if(this->opt.accumulate && this->opt.demodulated_output)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 accumulation requires non-demodulated output."
        );
    if(this->opt.accumulate && this->opt.shade_all_explicit_lights)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 accumulation is incompatible with hybrid explicit-light shading."
        );

    reservoir_data_parity = 0,
    cached_sample_color_parity = 0,
    accumulated_samples = 0;
    valid_history_frame = UINT64_MAX;
    temporal_light_revision = scene_data->get_temporal_light_revision();
    accumulation_scene_revision =
        scene_data->get_accumulation_revision();

    gbuffer_target& c = current_buffers;
    gbuffer_target& p = previous_buffers;
    if(!((c.depth && p.depth) || (c.pos && p.pos)) ||
       !c.normal || !p.normal || !c.albedo || !c.material ||
       !c.screen_motion || !c.curvature || !p.curvature)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 is missing required current/previous G-buffer inputs."
        );
    }
    uvec2 size = current_buffers.get_size();
    if(size.x == 0 || size.y == 0 || previous_buffers.get_size() != size)
        throw std::invalid_argument(
            "Stereo ReSTIR v2 requires matching, non-empty current and previous G-buffers."
        );
    if(current_buffers.get_layer_count() != 1 ||
       previous_buffers.get_layer_count() != 1)
    {
        throw std::invalid_argument(
            "Stereo ReSTIR v2 native stages require single-layer G-buffer views."
        );
    }

    if((c.albedo && !p.albedo) || (c.material && !p.material))
    {
        this->opt.assume_unchanged_material = true;
    }

    if(!c.color && !opt.demodulated_output)
    {
        throw std::runtime_error("Missing color output buffer!");
    }
    if((!c.diffuse || !c.reflection) && opt.demodulated_output)
    {
        throw std::runtime_error("Missing demodulated output buffers (diffuse, reflection)!");
    }

    if(!scene_data->has_prev_tlas() && !opt.assume_unchanged_acceleration_structures)
    {
        TR_LOG(
            "ReSTIR will now assume unchanged acceleration structures due to "
            "previous acceleration structures not being available."
        );
        this->opt.assume_unchanged_acceleration_structures = true;
    }
    if(!this->opt.demodulated_output && (!c.emission || !p.emission))
        throw std::invalid_argument(
            "Stereo ReSTIR v2 full-radiance output requires current and previous emission buffers."
        );

    for(std::optional<texture>& sample_color: cached_sample_color)
    {
        sample_color.emplace(
            dev,
            size,
            1,
            vk::Format::eR32G32B32A32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    }
    if(this->opt.accumulate)
    {
        accumulated_color.emplace(
            dev,
            size,
            1,
            vk::Format::eR32G32B32A32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    }

    for(int i = 0; i < 2; ++i)
    {
        reservoir_textures& rtex = reservoir_data[i];
        rtex.ris_data.emplace(
            dev,
            size,
            1,
            vk::Format::eR32G32B32A32Uint,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        if(opt.shift_map != RANDOM_REPLAY_SHIFT)
        {
            rtex.reconnection_data.emplace(
                dev,
                size,
                1,
                vk::Format::eR32G32B32A32Uint,
                0, nullptr,
                vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
            rtex.reconnection_radiance.emplace(
                dev,
                size,
                1,
                vk::Format::eR32G32B32A32Sfloat,
                0, nullptr,
                vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
        }
        if(opt.max_bounces != 1 || opt.shift_map != RECONNECTION_SHIFT)
        {
            rtex.rng_seeds.emplace(
                dev, size, 1,
                vk::Format::eR32G32B32A32Uint,
                0, nullptr,
                vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
        }
        rtex.path_record.emplace(
            dev, size, 1,
            vk::Format::eR32G32B32A32Uint,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    }

    std::map<std::string, std::string> defines;
    ss.get_defines(defines);
    current_buffers.get_storage_image_format_defines(defines);
    if(c.normal.format == vk::Format::eR16G16Snorm &&
       p.normal.format == vk::Format::eR16G16Snorm)
        defines["RESTIR_NORMAL_IS_RG16_SNORM"] = "";
    if(c.flat_normal && p.flat_normal &&
       c.flat_normal.format == vk::Format::eR16G16Snorm &&
       p.flat_normal.format == vk::Format::eR16G16Snorm)
        defines["RESTIR_FLAT_NORMAL_IS_RG16_SNORM"] = "";

    uint32_t visibility_ray_mask = 0xFF ^ 0x02;
    uint32_t ray_mask = 0xFF;
    if(opt.shade_all_explicit_lights) ray_mask ^= 0x02;

    defines["DISPATCH_WIDTH"] = std::to_string(DISPATCH_WIDTH);
    defines["DISPATCH_HEIGHT"] = std::to_string(DISPATCH_HEIGHT);
    defines["VISIBILITY_RAY_MASK"] = std::to_string(visibility_ray_mask);
    defines["RAY_MASK"] = std::to_string(ray_mask);
    defines["MAX_BOUNCES"] = std::to_string(opt.max_bounces);
    defines["CANONICAL_SAMPLES"] = std::to_string(opt.canonical_samples);
    defines["TEMPORAL_REUSE_ATTEMPTS"] = std::to_string(opt.temporal_reuse_search_attempts);
    defines["MAX_SPATIAL_SAMPLES"] = std::to_string(opt.spatial_samples);
    if(opt.spatial_samples > 0)
    {
        // This kernel does expensive per-candidate tracing and keeps one
        // shared-memory slot per invocation. Larger groups reduce occupancy
        // on current desktop GPUs; keep the measured 128-lane ceiling while
        // still honoring a lower device limit.
        const uint32_t max_invocations = std::min(
            128u, dev.props.limits.maxComputeWorkGroupInvocations
        );
        selection_tile_size = 8;
        while(selection_tile_size > 1 &&
              uint32_t(selection_tile_size * selection_tile_size) >
                  max_invocations / opt.spatial_samples)
        {
            selection_tile_size /= 2;
        }
        defines["SELECTION_TILE_SIZE"] = std::to_string(selection_tile_size);
    }
    if(c.pos) defines["USE_POSITION"];
    if(c.flat_normal && p.flat_normal) defines["USE_FLAT_NORMAL"];
    if(!opt.opaque_only) defines["STOCHASTIC_ALPHA_BLENDING"];

    if(this->opt.assume_unchanged_material)
        defines["ASSUME_SAME_MATERIAL_IN_TEMPORAL"];
    if(this->opt.assume_unchanged_reconnection_radiance)
        defines["ASSUME_UNCHANGED_RECONNECTION_RADIANCE"];
    if(this->opt.assume_unchanged_temporal_visibility)
        defines["ASSUME_UNCHANGED_TEMPORAL_VISIBILITY"];
    if(this->opt.assume_unchanged_acceleration_structures)
        defines["ASSUME_UNCHANGED_ACCELERATION_STRUCTURES"];
    if(this->opt.spatial_sample_oriented_disk)
        defines["NEIGHBOR_SAMPLE_ORIENTED_DISKS"];
    if(this->opt.shade_all_explicit_lights)
        defines["SHADE_ALL_EXPLICIT_LIGHTS"];
    if(this->opt.shade_fake_indirect)
        defines["SHADE_FAKE_INDIRECT"];
    if(this->opt.demodulated_output)
        defines["DEMODULATE_OUTPUT"];
    if(this->opt.accumulate)
        defines["ACCUMULATE_OUTPUT"];
    if(this->opt.regularization_gamma > 0)
        defines["PATH_SPACE_REGULARIZATION"] = std::to_string(this->opt.regularization_gamma);
    if(this->opt.expect_taa_jitter)
        defines["CANCEL_TAA_JITTER"];

    if(c.temporal_gradient)
        defines["TEMPORAL_GRADIENTS"];
    if(c.confidence)
        defines["OUTPUT_CONFIDENCE"];

    if(this->opt.shade_all_explicit_lights)
    {
        this->opt.sampling_weights.directional_lights = 0;
        this->opt.sampling_weights.point_lights = 0;
    }
    add_defines(this->opt.sampling_weights, defines);

    switch(opt.shift_map)
    {
    case RECONNECTION_SHIFT:
        defines["USE_RECONNECTION_SHIFT"];
        break;
    case RANDOM_REPLAY_SHIFT:
        defines["USE_RANDOM_REPLAY_SHIFT"];
        break;
    case HYBRID_SHIFT:
        defines["USE_HYBRID_SHIFT"];
        break;
    }

#define SET_BINDING_PARAMS(set) \
    set.add(shader); \
    set.set_binding_params("envmap_alias_table", 1, vk::DescriptorBindingFlagBits::ePartiallyBound);\
    set.set_binding_params("emission_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("flat_normal_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("prev_flat_normal_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("in_reservoir_ris_data_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("in_reservoir_reconnection_data_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("in_reservoir_reconnection_radiance_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("in_reservoir_rng_seeds_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reservoir_ris_data_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reservoir_reconnection_data_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reservoir_reconnection_radiance_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reservoir_rng_seeds_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("in_reservoir_path_record_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reservoir_path_record_tex", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_diffuse", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_reflection", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_length", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_temporal_gradients", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_confidence", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("spatial_selection", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("spatial_candidates", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("mis_data", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("spatial_candidate_jacobian", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("spatial_path_probability", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("out_sample_color", 1, vk::DescriptorBindingFlagBits::ePartiallyBound); \
    set.set_binding_params("accumulation_color", 1, vk::DescriptorBindingFlagBits::ePartiallyBound);

    { // CANONICAL
        shader_source shader = {"shader/stereo_restir_v2_canonical.comp", defines};
        SET_BINDING_PARAMS(canonical_set);
        canonical.init(
            shader,
            {
                &canonical_set,
                &ss.get_descriptors(),
                &ss.get_raster_descriptors()
            }
        );
    }

    { // TEMPORAL
        shader_source shader = {"shader/stereo_restir_v2_temporal.comp", defines};
        SET_BINDING_PARAMS(temporal_set);
        temporal.init(
            shader,
            {
                &temporal_set,
                &ss.get_descriptors(),
                &ss.get_raster_descriptors(),
                &ss.get_temporal_tables()
            }
        );
    }

    if(opt.spatial_samples > 0)
    {
        selection_data.emplace(
            dev,
            size,
            1,
            vk::Format::eR32G32Uint,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        spatial_mis_data.emplace(
            dev,
            size,
            max(opt.spatial_samples, 1u),
            vk::Format::eR32G32B32A32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        spatial_candidate_color.emplace(
            dev,
            size,
            max(opt.spatial_samples, 1u),
            vk::Format::eR32G32B32A32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        spatial_candidate_path_probability.emplace(
            dev,
            size,
            max(opt.spatial_samples, 1u),
            vk::Format::eR32Sfloat,
            0, nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
        if(opt.shift_map == HYBRID_SHIFT && opt.demodulated_output)
        {
            spatial_candidate_jacobian.emplace(
                dev,
                size,
                max(opt.spatial_samples, 1u),
                vk::Format::eR32Sfloat,
                0, nullptr,
                vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eStorage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
        }
    }

    if(opt.spatial_samples > 0)
    { // SPATIAL TRACE
        shader_source shader = {
            opt.shift_map == HYBRID_SHIFT ?
                "shader/stereo_restir_v2_hybrid_trace.comp" :
                "shader/stereo_restir_v2_spatial_trace.comp",
            defines
        };
        SET_BINDING_PARAMS(spatial_trace_set);
        spatial_trace.init(
            shader,
            {
                &spatial_trace_set,
                &ss.get_descriptors(),
                &ss.get_raster_descriptors()
            }
        );
    }

    if(opt.spatial_samples > 0 && opt.shift_map == HYBRID_SHIFT)
    { // HYBRID RESOLVE MIS
        shader_source shader = {
            "shader/stereo_restir_v2_hybrid_resolve_mis.comp", defines
        };
        SET_BINDING_PARAMS(hybrid_resolve_mis_set);
        hybrid_resolve_mis.init(
            shader,
            {
                &hybrid_resolve_mis_set,
                &ss.get_descriptors(),
                &ss.get_raster_descriptors()
            }
        );
    }

    { // SPATIAL GATHER
        shader_source shader = {"shader/stereo_restir_v2_spatial_gather.comp", defines};
        SET_BINDING_PARAMS(spatial_gather_set);
        spatial_gather.init(
            shader,
            {
                &spatial_gather_set,
                &ss.get_descriptors(),
                &ss.get_raster_descriptors()
            }
        );
    }

    if(opt.demodulated_output)
    {
        current_buffers.diffuse.layout = vk::ImageLayout::eGeneral;
        current_buffers.reflection.layout = vk::ImageLayout::eGeneral;
    }
    else current_buffers.color.layout = vk::ImageLayout::eGeneral;

    if(current_buffers.temporal_gradient)
        current_buffers.temporal_gradient.layout = vk::ImageLayout::eGeneral;

#define X(name) \
    if(c.name) c.name.layout = vk::ImageLayout::eGeneral; \
    if(p.name) p.name.layout = vk::ImageLayout::eGeneral;

    USED_BUFFERS
#undef X
    c.screen_motion.layout = vk::ImageLayout::eGeneral;
}

void stereo_restir_v2_native_stage::reset_accumulation(bool reset_history)
{
    accumulated_samples = 0;
    if(reset_history)
        valid_history_frame = UINT64_MAX;
}

stereo_restir_v2_native_stage::native_reservoir_view
stereo_restir_v2_native_stage::get_native_reservoir_view() const
{
    const reservoir_textures& r = reservoir_data[reservoir_data_parity];
    return {
        r.ris_data ? &*r.ris_data : nullptr,
        r.reconnection_data ? &*r.reconnection_data : nullptr,
        r.reconnection_radiance ? &*r.reconnection_radiance : nullptr,
        r.rng_seeds ? &*r.rng_seeds : nullptr,
        r.path_record ? &*r.path_record : nullptr
    };
}

void stereo_restir_v2_native_stage::update(uint32_t frame_index)
{
    if(static_cast<size_t>(opt.camera_index) >=
       scene_data->get_camera_count())
    {
        throw std::runtime_error(
            "Stereo ReSTIR v2 camera index is out of range."
        );
    }

    uint64_t current_scene_revision =
        scene_data->get_accumulation_revision();
    if(current_scene_revision != accumulation_scene_revision)
    {
        accumulated_samples = 0;
        accumulation_scene_revision = current_scene_revision;
    }

    uint64_t current_light_revision =
        scene_data->get_temporal_light_revision();
    if(current_light_revision != temporal_light_revision)
    {
        // Point lights have old buffers and ID maps, but environment and
        // directional lights do not. Their old reservoirs cannot be evaluated
        // after the lighting state changes.
        valid_history_frame = UINT64_MAX;
        accumulated_samples = 0;
        temporal_light_revision = current_light_revision;
    }

    clear_commands();

    vk::CommandBuffer cmd = begin_graphics(true);
    stage_timer.begin(cmd, dev->id, frame_index);

    if(opt.demodulated_output)
    {
        current_buffers.diffuse.transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);
        current_buffers.reflection.transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);
    }
    else current_buffers.color.transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);

    if(current_buffers.temporal_gradient)
        current_buffers.temporal_gradient.transition_layout_temporary(cmd, vk::ImageLayout::eGeneral);

#define X(name) \
    if(current_buffers.name) \
        current_buffers.name.transition_layout_temporary(cmd, vk::ImageLayout::eShaderReadOnlyOptimal); \
    if(previous_buffers.name) \
        previous_buffers.name.transition_layout_temporary(cmd, vk::ImageLayout::eShaderReadOnlyOptimal); \

    USED_BUFFERS
#undef X
    current_buffers.screen_motion.transition_layout_temporary(cmd, vk::ImageLayout::eShaderReadOnlyOptimal);

#define X(name) \
    { \
        const char* bind_name = #name "_tex";\
        const char* prev_bind_name = "prev_" #name "_tex";\
        bool do_bind = current_buffers.name;\
        if(\
            &current_buffers.name == &current_buffers.depth ||\
            &current_buffers.name == &current_buffers.pos\
        ){\
            bind_name = "depth_or_position_tex";\
            prev_bind_name = "prev_depth_or_position_tex";\
            /* Don't bind depth if position is available.*/\
            if(\
                &current_buffers.name == &current_buffers.depth &&\
                current_buffers.pos\
            ) do_bind = false;\
        }\
        if(do_bind)\
        {\
            if(current_buffers.name) \
                set.set_image(dev->id, bind_name, {{gbuf_sampler.get_sampler(dev->id), current_buffers.name.view, vk::ImageLayout::eShaderReadOnlyOptimal}}); \
            if(previous_buffers.name) \
                set.set_image(dev->id, prev_bind_name, {{gbuf_sampler.get_sampler(dev->id), previous_buffers.name.view, vk::ImageLayout::eShaderReadOnlyOptimal}});\
        }\
    }

#define sample_color_barrier(happens_before, happens_after) \
    { \
        vk::ImageMemoryBarrier barriers[5]; \
        uint32_t barrier_count = 0; \
        for(const std::optional<texture>& sample_color: cached_sample_color) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                sample_color->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(accumulated_color) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                accumulated_color->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(opt.demodulated_output) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                current_buffers.diffuse.image, \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                current_buffers.reflection.image, \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        cmd.pipelineBarrier( \
            vk::PipelineStageFlagBits::eComputeShader, \
            vk::PipelineStageFlagBits::eComputeShader, \
            {}, {}, {}, \
            {barrier_count, barriers} \
        ); \
    }

#define reservoir_barrier(r, happens_before, happens_after) \
    { \
        vk::ImageMemoryBarrier barriers[5]; \
        uint32_t barrier_count = 0; \
        if(r.ris_data.has_value()) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                r.ris_data->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(r.reconnection_data.has_value()) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                r.reconnection_data->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(r.reconnection_radiance.has_value()) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                r.reconnection_radiance->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(r.rng_seeds.has_value()) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, \
                happens_after, \
                vk::ImageLayout::eGeneral, \
                vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, \
                VK_QUEUE_FAMILY_IGNORED, \
                r.rng_seeds->get_image(dev->id), \
                { \
                    vk::ImageAspectFlagBits::eColor, \
                    0, VK_REMAINING_MIP_LEVELS, \
                    0, VK_REMAINING_ARRAY_LAYERS \
                } \
            }; \
        } \
        if(r.path_record.has_value()) \
        { \
            barriers[barrier_count++] = vk::ImageMemoryBarrier{ \
                happens_before, happens_after, \
                vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral, \
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, \
                r.path_record->get_image(dev->id), \
                {vk::ImageAspectFlagBits::eColor, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} \
            }; \
        } \
        cmd.pipelineBarrier( \
            vk::PipelineStageFlagBits::eComputeShader, \
            vk::PipelineStageFlagBits::eComputeShader, \
            {}, {}, {}, \
            {barrier_count, barriers} \
        ); \
    }

#define image_barrier(cmd, tex, happens_before, happens_after) \
    { \
        vk::ImageMemoryBarrier barrier{ \
            happens_before, \
            happens_after, \
            vk::ImageLayout::eGeneral, \
            vk::ImageLayout::eGeneral, \
            VK_QUEUE_FAMILY_IGNORED, \
            VK_QUEUE_FAMILY_IGNORED, \
            tex->get_image(dev->id), \
            { \
                vk::ImageAspectFlagBits::eColor, \
                0, VK_REMAINING_MIP_LEVELS, \
                0, VK_REMAINING_ARRAY_LAYERS \
            } \
        }; \
        cmd.pipelineBarrier( \
            vk::PipelineStageFlagBits::eComputeShader, \
            vk::PipelineStageFlagBits::eComputeShader, \
            {}, {}, {}, \
            barrier \
        ); \
    }

    // These ping-pong resources and scratch images are shared by every
    // frame-in-flight. Queue submission order alone is not a Vulkan memory
    // dependency, so publish all prior accesses before reusing them.
    for(reservoir_textures& data: reservoir_data)
    {
        reservoir_barrier(
            data,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
        );
    }
    sample_color_barrier(
        vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
    );
    if(opt.spatial_samples > 0)
    {
        image_barrier(
            cmd, spatial_mis_data,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderWrite
        );
        image_barrier(
            cmd, spatial_candidate_color,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderWrite
        );
        if(spatial_candidate_jacobian)
        {
            image_barrier(
                cmd, spatial_candidate_jacobian,
                vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderWrite
            );
        }
        image_barrier(
            cmd, selection_data,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderWrite
        );
        image_barrier(
            cmd, spatial_candidate_path_probability,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderWrite
        );
    }


    for(uint32_t i = 0; i < opt.passes; ++i)
    {
        if(i != 0)
        {
            reservoir_textures& in_reservoir_data = reservoir_data[reservoir_data_parity];
            reservoir_textures& out_reservoir_data = reservoir_data[1-reservoir_data_parity];
            reservoir_barrier(in_reservoir_data, vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead);
            reservoir_barrier(out_reservoir_data, vk::AccessFlagBits::eShaderRead, vk::AccessFlagBits::eShaderWrite);
            sample_color_barrier(
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
            );
            if(opt.spatial_samples > 0)
            {
                image_barrier(
                    cmd, spatial_mis_data,
                    vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eShaderWrite
                );
                image_barrier(
                    cmd, spatial_candidate_color,
                    vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eShaderWrite
                );
                if(spatial_candidate_jacobian)
                {
                    image_barrier(
                        cmd, spatial_candidate_jacobian,
                        vk::AccessFlagBits::eShaderRead,
                        vk::AccessFlagBits::eShaderWrite
                    );
                }
                image_barrier(
                    cmd, selection_data,
                    vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eShaderWrite
                );
                image_barrier(
                    cmd, spatial_candidate_path_probability,
                    vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eShaderWrite
                );
            }
        }

        if(i == 0 || opt.do_canonical_samples_for_passes)
        {
            record_canonical_pass(cmd, frame_index, i);
        }

        record_spatial_pass(cmd, frame_index, i == opt.passes-1, i);
    }

    restore_input_layouts(cmd);

    reservoir_barrier(
        reservoir_data[reservoir_data_parity],
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );
    sample_color_barrier(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );

    stage_timer.end(cmd, dev->id, frame_index);
    end_graphics(cmd, frame_index);

    if(opt.accumulate &&
       accumulated_samples != std::numeric_limits<uint32_t>::max())
        accumulated_samples++;
    valid_history_frame = dev->ctx->get_frame_counter();
}

#define BIND_RESERVOIRS \
    if(out_reservoir_data.ris_data.has_value()) \
        set.set_image("out_reservoir_ris_data_tex", *out_reservoir_data.ris_data); \
    if(out_reservoir_data.reconnection_data.has_value()) \
        set.set_image("out_reservoir_reconnection_data_tex", *out_reservoir_data.reconnection_data); \
    if(out_reservoir_data.reconnection_radiance.has_value()) \
        set.set_image("out_reservoir_reconnection_radiance_tex", *out_reservoir_data.reconnection_radiance); \
    if(out_reservoir_data.rng_seeds.has_value()) \
        set.set_image("out_reservoir_rng_seeds_tex", *out_reservoir_data.rng_seeds); \
    if(out_reservoir_data.path_record.has_value()) \
        set.set_image("out_reservoir_path_record_tex", *out_reservoir_data.path_record); \
    if(in_reservoir_data.ris_data.has_value()) \
        set.set_image("in_reservoir_ris_data_tex", *in_reservoir_data.ris_data); \
    if(in_reservoir_data.reconnection_data.has_value()) \
        set.set_image("in_reservoir_reconnection_data_tex", *in_reservoir_data.reconnection_data); \
    if(in_reservoir_data.reconnection_radiance.has_value()) \
        set.set_image("in_reservoir_reconnection_radiance_tex", *in_reservoir_data.reconnection_radiance); \
    if(in_reservoir_data.rng_seeds.has_value()) \
        set.set_image("in_reservoir_rng_seeds_tex", *in_reservoir_data.rng_seeds); \
    if(in_reservoir_data.path_record.has_value()) \
        set.set_image("in_reservoir_path_record_tex", *in_reservoir_data.path_record); \

#define BIND_INPUT_RESERVOIRS \
    if(in_reservoir_data.ris_data.has_value()) \
        set.set_image("in_reservoir_ris_data_tex", *in_reservoir_data.ris_data); \
    if(in_reservoir_data.reconnection_data.has_value()) \
        set.set_image("in_reservoir_reconnection_data_tex", *in_reservoir_data.reconnection_data); \
    if(in_reservoir_data.reconnection_radiance.has_value()) \
        set.set_image("in_reservoir_reconnection_radiance_tex", *in_reservoir_data.reconnection_radiance); \
    if(in_reservoir_data.rng_seeds.has_value()) \
        set.set_image("in_reservoir_rng_seeds_tex", *in_reservoir_data.rng_seeds); \
    if(in_reservoir_data.path_record.has_value()) \
        set.set_image("in_reservoir_path_record_tex", *in_reservoir_data.path_record); \

void stereo_restir_v2_native_stage::record_canonical_pass(vk::CommandBuffer cmd, uint32_t frame_index, int pass_index)
{
    restir_config config = get_restir_config(opt, current_buffers, *scene_data);
    reservoir_textures& in_reservoir_data = reservoir_data[reservoir_data_parity];
    reservoir_textures& out_reservoir_data = reservoir_data[1-reservoir_data_parity];

    uvec2 size = current_buffers.albedo.size;

    TR_GPU_LABEL_BEGIN(*dev, cmd, "Stereo ReSTIR v2 Canonical");
    canonical_timer.begin(cmd, dev->id, frame_index);
    { // CANONICAL
        canonical_set.set_image(
            "out_color", *cached_sample_color[cached_sample_color_parity]
        );
        if(opt.demodulated_output)
            canonical_set.set_image(dev->id, "out_length", {{{}, current_buffers.reflection.view, vk::ImageLayout::eGeneral}});
        auto& set = canonical_set;
        BIND_RESERVOIRS
        USED_BUFFERS

        canonical.bind(cmd);
        canonical.push_descriptors(cmd, canonical_set, 0);
        canonical.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
        canonical.set_descriptors(cmd, scene_data->get_raster_descriptors(), 0, 2);

        canonical_push_constant_buffer pc;
        pc.config = config;
        pc.camera_index = opt.camera_index;
        pc.sample_index = native_sample_index(
            opt, dev->ctx->get_frame_counter(), uint32_t(pass_index)
        );
        pc.first_pass = pass_index == 0;

        canonical.push_constants(cmd, pc);
        uvec3 wg = uvec3((size+DISPATCH_SIZE-1u)/DISPATCH_SIZE, 1);
        cmd.dispatch(wg.x, wg.y, wg.z);

        reservoir_barrier(
            out_reservoir_data,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
        );
        sample_color_barrier(
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
        );
    }
    canonical_timer.end(cmd, dev->id, frame_index);
    TR_GPU_LABEL_END(*dev, cmd);

    uint64_t frame_counter = dev->ctx->get_frame_counter();
    TR_GPU_LABEL_BEGIN(*dev, cmd, "Stereo ReSTIR v2 Temporal");
    temporal_timer.begin(cmd, dev->id, frame_index);
    if(pass_index == 0 && opt.temporal_reuse && valid_history_frame+1 == frame_counter)
    { // TEMPORAL
        temporal_set.set_image(dev->id, "motion_tex", {{gbuf_sampler.get_sampler(dev->id), current_buffers.screen_motion.view, vk::ImageLayout::eShaderReadOnlyOptimal}});
        temporal_set.set_image(
            "out_color", *cached_sample_color[cached_sample_color_parity]
        );
        if(current_buffers.temporal_gradient)
            temporal_set.set_image(dev->id, "out_temporal_gradients", {{{}, current_buffers.temporal_gradient.view, vk::ImageLayout::eGeneral}});

        auto& set = temporal_set;
        BIND_RESERVOIRS
        USED_BUFFERS

        temporal.bind(cmd);
        temporal.push_descriptors(cmd, temporal_set, 0);
        temporal.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
        temporal.set_descriptors(cmd, scene_data->get_raster_descriptors(), 0, 2);
        temporal.set_descriptors(cmd, scene_data->get_temporal_tables(), 0, 3);

        temporal_push_constant_buffer pc;
        pc.config = config;
        pc.search_base_radius = opt.temporal_search_base_radius;
        pc.search_widening = opt.temporal_search_widening;
        pc.camera_index = opt.camera_index;
        pc.sample_index = native_sample_index(
            opt, frame_counter, uint32_t(pass_index)
        );

        scene* cur_scene = scene_data->get_scene();
        std::vector<entity> camera_entities = get_sorted_cameras(*cur_scene);
        camera* cam = nullptr;
        if(static_cast<size_t>(opt.camera_index) < camera_entities.size())
            cam = cur_scene->get<camera>(camera_entities[opt.camera_index]);
        pc.jitter = clamp(r2_noise(vec2(pc.sample_index)), vec2(0.05f), vec2(0.95f))-0.5f;
        if(cam && cam->jitter_sequence_length() > 1)
            pc.jitter = clamp(cam->get_jitter() * vec2(config.display_size) * 0.5f, vec2(-0.49f), vec2(0.49f));
        pc.permutation = opt.temporal_permutation;

        temporal.push_constants(cmd, pc);
        uvec3 wg = uvec3((size+DISPATCH_SIZE-1u)/DISPATCH_SIZE, 1);
        cmd.dispatch(wg.x, wg.y, wg.z);

        reservoir_barrier(
            out_reservoir_data,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
        );
        sample_color_barrier(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
        );
    }
    temporal_timer.end(cmd, dev->id, frame_index);
    TR_GPU_LABEL_END(*dev, cmd);

    reservoir_data_parity = 1-reservoir_data_parity;
}

void stereo_restir_v2_native_stage::record_spatial_pass(vk::CommandBuffer cmd, uint32_t frame_index, bool /*final_pass*/, int pass_index)
{
    restir_config config = get_restir_config(opt, current_buffers, *scene_data);
    reservoir_textures& in_reservoir_data = reservoir_data[reservoir_data_parity];
    reservoir_textures& out_reservoir_data = reservoir_data[1-reservoir_data_parity];

    uvec2 size = current_buffers.albedo.size;

    TR_GPU_LABEL_BEGIN(*dev, cmd, "Stereo ReSTIR v2 Spatial Trace");
    trace_timer.begin(cmd, dev->id, frame_index);
    if(opt.spatial_samples > 0)
    {
        spatial_trace_set.set_image_array("spatial_candidates", *spatial_candidate_color);
        spatial_trace_set.set_image_array("mis_data", *spatial_mis_data);
        if(spatial_candidate_jacobian)
        {
            spatial_trace_set.set_image_array(
                "spatial_candidate_jacobian", *spatial_candidate_jacobian
            );
        }
        spatial_trace_set.set_image_array("spatial_path_probability", *spatial_candidate_path_probability);
        if(opt.shift_map != HYBRID_SHIFT)
            spatial_trace_set.set_image("spatial_selection", *selection_data);

        {
            auto& set = spatial_trace_set;
            BIND_RESERVOIRS
            USED_BUFFERS
        }

        spatial_trace.bind(cmd);
        spatial_trace.push_descriptors(cmd, spatial_trace_set, 0);
        spatial_trace.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
        spatial_trace.set_descriptors(cmd, scene_data->get_raster_descriptors(), 0, 2);

        spatial_trace_push_constant_buffer pc;
        pc.config = config;
        pc.camera_index = opt.camera_index;
        pc.sample_index = native_sample_index(
            opt, dev->ctx->get_frame_counter(), uint32_t(pass_index)
        );

        spatial_trace.push_constants(cmd, pc);
        uvec3 wg = uvec3((ivec2(size) + selection_tile_size-1) / selection_tile_size, 1);
        if(opt.shift_map == HYBRID_SHIFT)
        {
            TR_GPU_LABEL_BEGIN(*dev, cmd, "Stereo ReSTIR v2 Hybrid Trace");
#ifdef TAURAY_ENABLE_GPU_PROFILING
            hybrid_retrace_timer.begin(cmd, dev->id, frame_index);
#endif
        }
        cmd.dispatch(wg.x, wg.y, wg.z);
        if(opt.shift_map == HYBRID_SHIFT)
        {
#ifdef TAURAY_ENABLE_GPU_PROFILING
            hybrid_retrace_timer.end(cmd, dev->id, frame_index);
#endif
            TR_GPU_LABEL_END(*dev, cmd);

            image_barrier(
                cmd, spatial_mis_data,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite
            );
            image_barrier(
                cmd, spatial_candidate_color,
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eShaderRead
            );
            if(spatial_candidate_jacobian)
            {
                image_barrier(
                    cmd, spatial_candidate_jacobian,
                    vk::AccessFlagBits::eShaderWrite,
                    vk::AccessFlagBits::eShaderRead
                );
            }
            hybrid_resolve_mis_set.set_image(
                "spatial_selection", *selection_data
            );
            hybrid_resolve_mis_set.set_image_array(
                "spatial_candidates", *spatial_candidate_color
            );
            hybrid_resolve_mis_set.set_image_array(
                "mis_data", *spatial_mis_data
            );
            if(spatial_candidate_jacobian)
            {
                hybrid_resolve_mis_set.set_image_array(
                    "spatial_candidate_jacobian", *spatial_candidate_jacobian
                );
            }
            {
                auto& set = hybrid_resolve_mis_set;
                BIND_INPUT_RESERVOIRS
                USED_BUFFERS
            }

            TR_GPU_LABEL_BEGIN(
                *dev, cmd, "Stereo ReSTIR v2 Hybrid Resolve MIS"
            );
#ifdef TAURAY_ENABLE_GPU_PROFILING
            hybrid_resolve_mis_timer.begin(cmd, dev->id, frame_index);
#endif
            hybrid_resolve_mis.bind(cmd);
            hybrid_resolve_mis.push_descriptors(
                cmd, hybrid_resolve_mis_set, 0
            );
            hybrid_resolve_mis.set_descriptors(
                cmd, scene_data->get_descriptors(), 0, 1
            );
            hybrid_resolve_mis.set_descriptors(
                cmd, scene_data->get_raster_descriptors(), 0, 2
            );
            hybrid_resolve_mis.push_constants(cmd, pc);
            cmd.dispatch(wg.x, wg.y, wg.z);
#ifdef TAURAY_ENABLE_GPU_PROFILING
            hybrid_resolve_mis_timer.end(cmd, dev->id, frame_index);
#endif
            TR_GPU_LABEL_END(*dev, cmd);
        }
    }

    if(opt.spatial_samples > 0)
    {
        image_barrier(
            cmd, spatial_mis_data,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
        image_barrier(
            cmd, spatial_candidate_color,
            vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
        image_barrier(
            cmd, selection_data,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
        image_barrier(
            cmd, spatial_candidate_path_probability,
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead
        );
    }
    trace_timer.end(cmd, dev->id, frame_index);
    TR_GPU_LABEL_END(*dev, cmd);

    // Temporal/canonical may have read the set that spatial gather is about
    // to overwrite. This is required even when spatial sampling is disabled.
    reservoir_barrier(
        out_reservoir_data,
        vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderWrite
    );

    TR_GPU_LABEL_BEGIN(*dev, cmd, "Stereo ReSTIR v2 Gather");
    gather_timer.begin(cmd, dev->id, frame_index);
    {
        if(opt.spatial_samples > 0)
        {
            spatial_gather_set.set_image("spatial_selection", *selection_data);
            spatial_gather_set.set_image_array("spatial_candidates", *spatial_candidate_color);
            spatial_gather_set.set_image_array("mis_data", *spatial_mis_data);
            spatial_gather_set.set_image_array("spatial_path_probability", *spatial_candidate_path_probability);
        }

        spatial_gather_set.set_image(
            "in_color", *cached_sample_color[cached_sample_color_parity]
        );
        spatial_gather_set.set_image(
            "out_sample_color",
            *cached_sample_color[1-cached_sample_color_parity]
        );

        if(opt.demodulated_output)
        {
            spatial_gather_set.set_image(dev->id, "out_diffuse", {{{}, current_buffers.diffuse.view, vk::ImageLayout::eGeneral}});
            spatial_gather_set.set_image(dev->id, "out_reflection", {{{}, current_buffers.reflection.view, vk::ImageLayout::eGeneral}});
        }
        else
        {
            spatial_gather_set.set_image(dev->id, "out_reflection", {{{}, current_buffers.color.view, vk::ImageLayout::eGeneral}});
        }
        if(accumulated_color)
            spatial_gather_set.set_image(
                "accumulation_color", *accumulated_color
            );
        if(current_buffers.confidence)
            spatial_gather_set.set_image(dev->id, "out_confidence", {{{}, current_buffers.confidence.view, vk::ImageLayout::eGeneral}});

        auto& set = spatial_gather_set;
        BIND_RESERVOIRS
        USED_BUFFERS

        spatial_gather.bind(cmd);
        spatial_gather.push_descriptors(cmd, spatial_gather_set, 0);
        spatial_gather.set_descriptors(cmd, scene_data->get_descriptors(), 0, 1);
        spatial_gather.set_descriptors(cmd, scene_data->get_raster_descriptors(), 0, 2);

        spatial_gather_push_constant_buffer pc;
        pc.config = config;
        pc.display_size = size;
        pc.camera_index = opt.camera_index;
        pc.sample_index = native_sample_index(
            opt, dev->ctx->get_frame_counter(), uint32_t(pass_index)
        );
        pc.accumulated_samples = accumulated_samples;
        pc.update_sample_color = pass_index != int(opt.passes)-1 ? 1 : 0;

        spatial_gather.push_constants(cmd, pc);
        uvec3 wg = uvec3((size+15u)/16u, 1);
        cmd.dispatch(wg.x, wg.y, wg.z);
    }
    gather_timer.end(cmd, dev->id, frame_index);
    TR_GPU_LABEL_END(*dev, cmd);

    cached_sample_color_parity = 1-cached_sample_color_parity;

    reservoir_barrier(
        out_reservoir_data,
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead
    );

    reservoir_data_parity = 1-reservoir_data_parity;

#undef X
}

void stereo_restir_v2_native_stage::restore_input_layouts(
    vk::CommandBuffer cmd
){
#define X(name) \
    if(current_buffers.name) \
        current_buffers.name.transition_layout(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eGeneral); \
    if(previous_buffers.name) \
        previous_buffers.name.transition_layout(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::ImageLayout::eGeneral); \

    USED_BUFFERS
#undef X
    current_buffers.screen_motion.transition_layout(
        cmd,
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::ImageLayout::eGeneral
    );
}

}
