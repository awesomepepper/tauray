#include "mrwskp_stage.hh"

#include "misc.hh"
#include "scene_stage.hh"

#include <map>
#include <stdexcept>
#include <vector>

namespace
{

using namespace tr;

constexpr uint32_t FEATURE_GROUPS = (MRWSKP_FEATURE_CHANNELS + 3u) / 4u;
constexpr uint32_t PREDICTOR_GROUPS =
    (MRWSKP_PREDICTOR_CHANNELS + 3u) / 4u;
constexpr uint32_t HEAD_CHANNELS = MRWSKP_KERNEL_COUNT * 2u + 1u;
constexpr uint32_t HEAD_GROUPS = (HEAD_CHANNELS + 3u) / 4u;

struct temporal_push_constants
{
    pivec2 size;
    int32_t base_camera_index;
    int32_t pad;
};

struct temporal_runtime_data
{
    uint32_t frame_counter;
    float position_limit_squared;
    float normal_limit_squared;
    float min_alpha;
    float albedo_epsilon;
};

struct depth_push_constants
{
    pivec2 size;
    uint32_t layer_count;
    uint32_t reset;
};

struct preprocess_push_constants
{
    pivec2 size;
    uint32_t predictor_groups;
    float albedo_epsilon;
    float effective_albedo_threshold;
};

struct conv_push_constants
{
    pivec2 size;
    uint32_t input_a_channels;
    uint32_t input_b_channels;
    uint32_t output_channels;
    uint32_t weight_offset;
    uint32_t bias_offset;
    uint32_t apply_activation;
};

struct deconv_push_constants
{
    pivec2 output_size;
    pivec2 input_size;
    uint32_t input_a_channels;
    uint32_t input_b_channels;
    uint32_t output_channels;
    uint32_t weight_offset;
    uint32_t bias_offset;
    uint32_t apply_activation;
};

struct pool_push_constants
{
    pivec2 input_size;
    pivec2 output_size;
    uint32_t groups;
};

struct filter_push_constants
{
    pivec2 size;
    uint32_t head_groups;
    uint32_t pad;
};

struct blend_push_constants
{
    pivec2 fine_size;
    pivec2 coarse_size;
    uint32_t head_groups;
    uint32_t pad;
};

struct output_push_constants
{
    pivec2 size;
};

static_assert(sizeof(depth_push_constants) <= 128);
static_assert(sizeof(temporal_push_constants) <= 128);
static_assert(sizeof(temporal_runtime_data) == 20);
static_assert(sizeof(preprocess_push_constants) <= 128);
static_assert(sizeof(conv_push_constants) <= 128);
static_assert(sizeof(deconv_push_constants) <= 128);
static_assert(sizeof(pool_push_constants) <= 128);
static_assert(sizeof(filter_push_constants) <= 128);
static_assert(sizeof(blend_push_constants) <= 128);
static_assert(sizeof(output_push_constants) <= 128);

std::vector<vk::DescriptorImageInfo> image_info(
    const render_target& target,
    vk::Sampler sampler = {}
){
    return {{sampler, target.view, target.layout}};
}

void compute_barrier(vk::CommandBuffer cb)
{
    vk::MemoryBarrier barrier{
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
    };
    cb.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        {}, barrier, {}, {}
    );
}

uvec2 half_size(uvec2 size)
{
    return uvec2((size.x + 1u) / 2u, (size.y + 1u) / 2u);
}

} // namespace

namespace tr
{

mrwskp_stage::mrwskp_stage(
    device& dev,
    gbuffer_target& current_features,
    gbuffer_target& previous_features,
    const options& opt,
    scene_stage* scene_data,
    unsigned base_camera_index
):  single_device_stage(dev),
    nearest_sampler(
        dev,
        vk::Filter::eNearest,
        vk::Filter::eNearest,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerAddressMode::eClampToEdge,
        vk::SamplerMipmapMode::eNearest,
        0,
        true,
        false
    ),
    temporal_desc(dev),
    temporal_comp(dev),
    depth_desc(dev),
    depth_comp(dev),
    preprocess_desc(dev),
    preprocess_comp(dev),
    conv_desc(dev),
    conv_comp(dev),
    pool_desc(dev),
    pool_comp(dev),
    deconv_desc(dev),
    deconv_comp(dev),
    filter_desc(dev),
    filter_comp(dev),
    blend_desc(dev),
    blend_comp(dev),
    output_desc(dev),
    output_comp(dev),
    current_features(current_features),
    previous_features(previous_features),
    opt(opt),
    scene_data(scene_data),
    base_camera_index(base_camera_index),
    bound_camera_buffer(),
    temporal_runtime_buffer(
        dev,
        sizeof(temporal_runtime_data),
        vk::BufferUsageFlagBits::eStorageBuffer
    ),
    stage_timer(
        dev,
        "mrwskp (" + std::to_string(current_features.get_layer_count()) +
        " viewports)"
    )
{
    if(!current_features.color || !current_features.albedo ||
       !current_features.normal || !current_features.depth)
    {
        throw std::runtime_error(
            "MR-WSKP requires color, albedo, normal, and depth G-buffer inputs."
        );
    }
    if(!(opt.albedo_epsilon > 0.0f))
        throw std::runtime_error("MR-WSKP albedo epsilon must be positive.");
    if(!(opt.effective_albedo_threshold > 0.0f))
    {
        throw std::runtime_error(
            "MR-WSKP effective albedo threshold must be positive."
        );
    }
    if(opt.temporal)
    {
        if(!scene_data || !current_features.screen_motion ||
           !previous_features.normal || !previous_features.depth)
        {
            throw std::runtime_error(
                "Temporal MR-WSKP requires screen motion, previous normal/"
                "depth, and a scene stage with camera matrices."
            );
        }
        if(!(opt.temporal_position_limit_squared > 0.0f) ||
           !(opt.temporal_normal_limit_squared > 0.0f) ||
           !(opt.temporal_min_alpha > 0.0f) ||
           opt.temporal_min_alpha > 1.0f ||
           !(opt.temporal_albedo_epsilon > 0.0f))
        {
            throw std::runtime_error(
                "Temporal MR-WSKP parameters must be positive and min alpha "
                "must not exceed one."
            );
        }
    }

    const mrwskp_model_data model = load_mrwskp_model(opt.model_path);
    layers = model.layers;

    if(opt.temporal)
    {
        std::map<std::string, std::string> defines;
        current_features.get_storage_image_format_defines(defines);
        shader_source source("shader/mrwskp_temporal.comp", defines);
        temporal_desc.add(source);
        temporal_comp.init(source, {&temporal_desc});
    }
    {
        std::map<std::string, std::string> defines;
        defines["WSKP_SCREEN_SPACE_DEPTH"];
        shader_source source("shader/wskp_depth.comp", defines);
        depth_desc.add(source);
        depth_comp.init(source, {&depth_desc});
    }
    {
        std::map<std::string, std::string> defines;
        current_features.get_storage_image_format_defines(defines);
        if(opt.temporal)
            defines["MRWSKP_TEMPORAL_INPUT"];
        shader_source source("shader/mrwskp_preprocess.comp", defines);
        preprocess_desc.add(source);
        preprocess_comp.init(source, {&preprocess_desc});
    }
    {
        shader_source source("shader/mrwskp_conv.comp");
        conv_desc.add(source);
        conv_comp.init(source, {&conv_desc});
    }
    {
        shader_source source("shader/mrwskp_pool.comp");
        pool_desc.add(source);
        pool_comp.init(source, {&pool_desc});
    }
    {
        shader_source source("shader/mrwskp_deconv.comp");
        deconv_desc.add(source);
        deconv_comp.init(source, {&deconv_desc});
    }
    {
        shader_source source("shader/mrwskp_filter.comp");
        filter_desc.add(source);
        filter_comp.init(source, {&filter_desc});
    }
    {
        shader_source source("shader/mrwskp_blend.comp");
        blend_desc.add(source);
        blend_comp.init(source, {&blend_desc});
    }
    {
        shader_source source("shader/mrwskp_output.comp");
        output_desc.add(source);
        output_comp.init(source, {&output_desc});
    }

    init_resources(model);
    if(!opt.temporal)
        record_command_buffers();
}

void mrwskp_stage::init_tensor(
    tensor& value,
    uvec2 size,
    uint32_t groups
){
    const uint32_t array_layers = current_features.get_layer_count() * groups;
    value.image = std::make_unique<texture>(
        *dev,
        size,
        array_layers,
        vk::Format::eR32G32B32A32Sfloat,
        0,
        nullptr,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eStorage,
        vk::ImageLayout::eGeneral,
        vk::SampleCountFlagBits::e1
    );
    value.target = value.image->get_array_render_target(dev->id);
    value.size = size;
    value.groups = groups;
}

void mrwskp_stage::init_resources(const mrwskp_model_data& model)
{
    std::array<uvec2, 6> sizes;
    sizes[0] = current_features.get_size();
    for(size_t i = 1; i < sizes.size(); ++i)
        sizes[i] = half_size(sizes[i - 1]);

    init_tensor(predictor, sizes[0], PREDICTOR_GROUPS);
    for(size_t i = 0; i < encoder.size(); ++i)
    {
        init_tensor(encoder[i], sizes[i], FEATURE_GROUPS);
        init_tensor(pooled[i], sizes[i + 1], FEATURE_GROUPS);
    }

    // Decoder outputs at 1/16 through 1/2 resolution can safely reuse the
    // encoder-pool scratch tensors after the encoder has consumed them.
    for(size_t i = 0; i < decoder.size() - 1; ++i)
    {
        tensor& scratch = pooled[3 - i];
        decoder[i].target = scratch.target;
        decoder[i].size = scratch.size;
        decoder[i].groups = scratch.groups;
    }
    init_tensor(decoder[4], sizes[0], FEATURE_GROUPS);

    for(size_t scale = 0; scale < heads.size(); ++scale)
    {
        init_tensor(heads[scale], sizes[scale], HEAD_GROUPS);
        init_tensor(filtered[scale], sizes[scale], 1);
        init_tensor(blended[scale], sizes[scale], 1);
    }
    for(size_t scale = 0; scale < irradiance.size(); ++scale)
        init_tensor(irradiance[scale], sizes[scale], 1);
    init_tensor(modulation, sizes[0], 1);
    if(opt.temporal)
    {
        for(tensor& history: temporal_history)
            init_tensor(history, sizes[0], 1);
    }

    parameter_buffer = create_buffer(
        *dev,
        vk::BufferCreateInfo(
            {},
            model.parameters.size() * sizeof(float),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::SharingMode::eExclusive
        ),
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        model.parameters.data()
    );
    depth_range_buffer = create_buffer(
        *dev,
        vk::BufferCreateInfo(
            {},
            current_features.get_layer_count() * 2u * sizeof(uint32_t),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::SharingMode::eExclusive
        ),
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
    );
}

void mrwskp_stage::update(uint32_t frame_index)
{
    if(!opt.temporal)
        return;

    const bool history_available = temporal_history_initialized &&
        dev->ctx->get_displayed_frame_counter() > 0u;
    temporal_runtime_data data{
        // Hidden renderer warmup is for ReSTIR reservoirs only. Keep the
        // model at logical frame one until the first displayed frame has
        // completed, matching the WSKP training capture contract.
        history_available ? 2u : 1u,
        opt.temporal_position_limit_squared,
        opt.temporal_normal_limit_squared,
        opt.temporal_min_alpha,
        opt.temporal_albedo_epsilon
    };
    temporal_runtime_buffer.update(frame_index, &data, 0, sizeof(data));
    temporal_history_initialized = true;

    const gpu_buffer& camera_data = scene_data->get_camera_data_buffer();
    vk::Buffer camera_buffer = camera_data[dev->id];
    if(camera_buffer != bound_camera_buffer)
    {
        bound_camera_buffer = camera_buffer;
        record_command_buffers();
    }
}

void mrwskp_stage::record_command_buffers()
{
    clear_commands();
    const uint32_t view_count = current_features.get_layer_count();
    const pivec2 full_size = current_features.get_size();

    for(uint32_t frame_index = 0;
        frame_index < MAX_FRAMES_IN_FLIGHT;
        ++frame_index)
    {
        vk::CommandBuffer cb = begin_compute();
        stage_timer.begin(cb, dev->id, frame_index);

        if(opt.temporal)
        {
            temporal_runtime_buffer.upload(dev->id, frame_index, cb);
            vk::MemoryBarrier upload_barrier{
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead
            };
            cb.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eComputeShader,
                {}, upload_barrier, {}, {}
            );

            temporal_comp.bind(cb);
            temporal_desc.set_image(
                dev->id, "in_color", image_info(current_features.color)
            );
            temporal_desc.set_image(
                dev->id, "in_albedo", image_info(current_features.albedo)
            );
            temporal_desc.set_image(
                dev->id, "in_normal", image_info(current_features.normal)
            );
            temporal_desc.set_image(
                dev->id,
                "in_depth",
                image_info(
                    current_features.depth,
                    nearest_sampler.get_sampler(dev->id)
                )
            );
            temporal_desc.set_image(
                dev->id,
                "in_screen_motion",
                image_info(current_features.screen_motion)
            );
            temporal_desc.set_image(
                dev->id,
                "previous_normal",
                image_info(previous_features.normal)
            );
            temporal_desc.set_image(
                dev->id,
                "previous_depth",
                image_info(
                    previous_features.depth,
                    nearest_sampler.get_sampler(dev->id)
                )
            );
            temporal_desc.set_image(
                dev->id,
                "previous_history",
                image_info(
                    temporal_history[
                        (frame_index + 1u) % MAX_FRAMES_IN_FLIGHT
                    ].target
                )
            );
            temporal_desc.set_image(
                dev->id,
                "current_history",
                image_info(temporal_history[frame_index].target)
            );
            temporal_desc.set_buffer(dev->id, "camera", {{
                bound_camera_buffer, 0, VK_WHOLE_SIZE
            }});
            temporal_desc.set_buffer(dev->id, "runtime", {{
                temporal_runtime_buffer[dev->id], 0, VK_WHOLE_SIZE
            }});
            temporal_comp.push_descriptors(cb, temporal_desc, 0);
            temporal_comp.push_constants(cb, temporal_push_constants{
                full_size, int32_t(base_camera_index), 0
            });
            cb.dispatch(
                (uint32_t(full_size.x) + 15u) / 16u,
                (uint32_t(full_size.y) + 15u) / 16u,
                view_count
            );
            compute_barrier(cb);
        }

        depth_comp.bind(cb);
        depth_desc.set_image(
            dev->id,
            "in_depth",
            image_info(
                current_features.depth,
                nearest_sampler.get_sampler(dev->id)
            )
        );
        depth_desc.set_buffer(dev->id, "depth_ranges", {{
            depth_range_buffer, 0, VK_WHOLE_SIZE
        }});
        depth_comp.push_descriptors(cb, depth_desc, 0);
        depth_push_constants depth_control{
            full_size, view_count, 1u
        };
        depth_comp.push_constants(cb, depth_control);
        cb.dispatch((view_count + 15u) / 16u, 1, 1);
        compute_barrier(cb);
        depth_control.reset = 0u;
        depth_comp.push_constants(cb, depth_control);
        cb.dispatch(
            (uint32_t(full_size.x) + 15u) / 16u,
            (uint32_t(full_size.y) + 15u) / 16u,
            view_count
        );
        compute_barrier(cb);

        preprocess_comp.bind(cb);
        preprocess_desc.set_image(
            dev->id,
            "in_color",
            image_info(
                opt.temporal ? temporal_history[frame_index].target :
                    current_features.color
            )
        );
        preprocess_desc.set_image(
            dev->id, "in_albedo", image_info(current_features.albedo)
        );
        preprocess_desc.set_image(
            dev->id, "in_normal", image_info(current_features.normal)
        );
        preprocess_desc.set_image(
            dev->id,
            "in_depth",
            image_info(
                current_features.depth,
                nearest_sampler.get_sampler(dev->id)
            )
        );
        preprocess_desc.set_image(
            dev->id, "predictor", image_info(predictor.target)
        );
        preprocess_desc.set_image(
            dev->id, "irradiance", image_info(irradiance[0].target)
        );
        preprocess_desc.set_image(
            dev->id, "modulation", image_info(modulation.target)
        );
        preprocess_desc.set_buffer(dev->id, "depth_ranges", {{
            depth_range_buffer, 0, VK_WHOLE_SIZE
        }});
        preprocess_comp.push_descriptors(cb, preprocess_desc, 0);
        preprocess_comp.push_constants(cb, preprocess_push_constants{
            full_size,
            PREDICTOR_GROUPS,
            opt.albedo_epsilon,
            opt.effective_albedo_threshold
        });
        cb.dispatch(
            (uint32_t(full_size.x) + 15u) / 16u,
            (uint32_t(full_size.y) + 15u) / 16u,
            view_count
        );
        compute_barrier(cb);

        auto record_conv = [&](size_t layer_index,
                               const tensor& input_a,
                               uint32_t input_a_channels,
                               const tensor* input_b,
                               uint32_t input_b_channels,
                               tensor& output,
                               bool activation)
        {
            const mrwskp_layer_description& layer = layers[layer_index];
            conv_comp.bind(cb);
            conv_desc.set_image(
                dev->id, "in_a", image_info(input_a.target)
            );
            conv_desc.set_image(
                dev->id,
                "in_b",
                image_info(input_b ? input_b->target : input_a.target)
            );
            conv_desc.set_image(
                dev->id, "out_features", image_info(output.target)
            );
            conv_desc.set_buffer(dev->id, "parameters", {{
                parameter_buffer, 0, VK_WHOLE_SIZE
            }});
            conv_comp.push_descriptors(cb, conv_desc, 0);
            conv_comp.push_constants(cb, conv_push_constants{
                output.size,
                input_a_channels,
                input_b_channels,
                layer.output_channels,
                layer.weight_offset,
                layer.bias_offset,
                activation ? 1u : 0u
            });
            cb.dispatch(
                (uint32_t(output.size.x) + 7u) / 8u,
                (uint32_t(output.size.y) + 7u) / 8u,
                view_count * output.groups
            );
            compute_barrier(cb);
        };

        auto record_pool = [&](const tensor& input, tensor& output)
        {
            pool_comp.bind(cb);
            pool_desc.set_image(
                dev->id, "in_features", image_info(input.target)
            );
            pool_desc.set_image(
                dev->id, "out_features", image_info(output.target)
            );
            pool_comp.push_descriptors(cb, pool_desc, 0);
            pool_comp.push_constants(cb, pool_push_constants{
                input.size, output.size, input.groups
            });
            cb.dispatch(
                (uint32_t(output.size.x) + 7u) / 8u,
                (uint32_t(output.size.y) + 7u) / 8u,
                view_count * output.groups
            );
            compute_barrier(cb);
        };

        for(size_t i = 0; i < encoder.size(); ++i)
        {
            const tensor& input = i == 0 ? predictor : pooled[i - 1];
            record_conv(
                i,
                input,
                i == 0 ? MRWSKP_PREDICTOR_CHANNELS : MRWSKP_FEATURE_CHANNELS,
                nullptr,
                0,
                encoder[i],
                true
            );
            record_pool(encoder[i], pooled[i]);
        }

        auto record_deconv = [&](size_t layer_index,
                                 const tensor& input_a,
                                 const tensor* input_b,
                                 tensor& output)
        {
            const mrwskp_layer_description& layer = layers[layer_index];
            const uint32_t b_channels = input_b ? MRWSKP_FEATURE_CHANNELS : 0u;
            deconv_comp.bind(cb);
            deconv_desc.set_image(
                dev->id, "in_a", image_info(input_a.target)
            );
            deconv_desc.set_image(
                dev->id,
                "in_b",
                image_info(input_b ? input_b->target : input_a.target)
            );
            deconv_desc.set_image(
                dev->id, "out_features", image_info(output.target)
            );
            deconv_desc.set_buffer(dev->id, "parameters", {{
                parameter_buffer, 0, VK_WHOLE_SIZE
            }});
            deconv_comp.push_descriptors(cb, deconv_desc, 0);
            deconv_comp.push_constants(cb, deconv_push_constants{
                output.size,
                input_a.size,
                MRWSKP_FEATURE_CHANNELS,
                b_channels,
                layer.output_channels,
                layer.weight_offset,
                layer.bias_offset,
                1u
            });
            cb.dispatch(
                (uint32_t(output.size.x) + 7u) / 8u,
                (uint32_t(output.size.y) + 7u) / 8u,
                view_count * output.groups
            );
            compute_barrier(cb);
        };

        record_deconv(5, pooled[4], nullptr, decoder[0]);
        for(size_t i = 1; i < decoder.size(); ++i)
            record_deconv(5 + i, decoder[i - 1], &encoder[5 - i], decoder[i]);

        // Model layer order is quarter, half, full; runtime tensors are
        // indexed full, half, quarter.
        record_conv(
            10, decoder[2], MRWSKP_FEATURE_CHANNELS, &encoder[2],
            MRWSKP_FEATURE_CHANNELS, heads[2], false
        );
        record_conv(
            11, decoder[3], MRWSKP_FEATURE_CHANNELS, &encoder[1],
            MRWSKP_FEATURE_CHANNELS, heads[1], false
        );
        record_conv(
            12, decoder[4], MRWSKP_FEATURE_CHANNELS, &encoder[0],
            MRWSKP_FEATURE_CHANNELS, heads[0], false
        );

        for(size_t scale = 1; scale < irradiance.size(); ++scale)
            record_pool(irradiance[scale - 1], irradiance[scale]);

        for(size_t scale = 0; scale < filtered.size(); ++scale)
        {
            filter_comp.bind(cb);
            filter_desc.set_image(
                dev->id, "signal", image_info(irradiance[scale].target)
            );
            filter_desc.set_image(
                dev->id, "head", image_info(heads[scale].target)
            );
            filter_desc.set_image(
                dev->id, "output_signal", image_info(filtered[scale].target)
            );
            filter_comp.push_descriptors(cb, filter_desc, 0);
            filter_comp.push_constants(cb, filter_push_constants{
                filtered[scale].size, HEAD_GROUPS, 0u
            });
            cb.dispatch(
                (uint32_t(filtered[scale].size.x) + 7u) / 8u,
                (uint32_t(filtered[scale].size.y) + 7u) / 8u,
                view_count
            );
            compute_barrier(cb);
        }

        for(int scale = 2; scale >= 0; --scale)
        {
            const tensor& coarse = scale == 2 ?
                irradiance[3] : blended[size_t(scale + 1)];
            blend_comp.bind(cb);
            blend_desc.set_image(
                dev->id, "fine_signal", image_info(filtered[size_t(scale)].target)
            );
            blend_desc.set_image(
                dev->id, "coarse_signal", image_info(coarse.target)
            );
            blend_desc.set_image(
                dev->id, "head", image_info(heads[size_t(scale)].target)
            );
            blend_desc.set_image(
                dev->id, "output_signal", image_info(blended[size_t(scale)].target)
            );
            blend_comp.push_descriptors(cb, blend_desc, 0);
            blend_comp.push_constants(cb, blend_push_constants{
                blended[size_t(scale)].size,
                coarse.size,
                HEAD_GROUPS,
                0u
            });
            cb.dispatch(
                (uint32_t(blended[size_t(scale)].size.x) + 7u) / 8u,
                (uint32_t(blended[size_t(scale)].size.y) + 7u) / 8u,
                view_count
            );
            compute_barrier(cb);
        }

        output_comp.bind(cb);
        output_desc.set_image(
            dev->id, "denoised", image_info(blended[0].target)
        );
        output_desc.set_image(
            dev->id, "modulation", image_info(modulation.target)
        );
        output_desc.set_image(
            dev->id, "out_color", image_info(current_features.color)
        );
        output_comp.push_descriptors(cb, output_desc, 0);
        output_comp.push_constants(cb, output_push_constants{full_size});
        cb.dispatch(
            (uint32_t(full_size.x) + 7u) / 8u,
            (uint32_t(full_size.y) + 7u) / 8u,
            view_count
        );

        stage_timer.end(cb, dev->id, frame_index);
        end_compute(cb, frame_index);
    }
}

} // namespace tr
