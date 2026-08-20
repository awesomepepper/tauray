#include "wskp_stage.hh"
#include "scene_stage.hh"

#include "log.hh"
#include "misc.hh"
#include "tinyexr.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace
{
using namespace tr;

constexpr uint32_t WSKP_MODEL_VERSION_LEGACY = 1;
constexpr uint32_t WSKP_MODEL_VERSION_CONTRACT = 2;
constexpr std::array<char, 8> WSKP_MODEL_MAGIC = {
    'T', 'R', 'W', 'S', 'K', 'P', '\0', '\0'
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
    int32_t base_camera_index;
    int32_t pad;
};

struct conv_push_constants
{
    pivec2 size;
    uint32_t input_channels;
    uint32_t output_channels;
    uint32_t weight_offset;
    uint32_t apply_activation;
};

struct reconstruct_push_constants
{
    pivec2 size;
    float albedo_epsilon;
};

struct capture_push_constants
{
    pivec2 size;
};

struct runtime_data
{
    uint32_t frame_counter;
    float position_limit_squared;
    float normal_limit_squared;
    float min_alpha;
    float albedo_epsilon;
};

static_assert(sizeof(depth_push_constants) <= 128);
static_assert(sizeof(preprocess_push_constants) <= 128);
static_assert(sizeof(conv_push_constants) <= 128);
static_assert(sizeof(reconstruct_push_constants) <= 128);
static_assert(sizeof(capture_push_constants) <= 128);

std::vector<vk::DescriptorImageInfo> image_infos(
    const render_target* targets,
    size_t count
){
    std::vector<vk::DescriptorImageInfo> result;
    result.reserve(count);
    for(size_t i = 0; i < count; ++i)
    {
        result.push_back({
            {}, targets[i].view, vk::ImageLayout::eGeneral
        });
    }
    return result;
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

} // namespace

namespace tr
{

wskp_stage::wskp_stage(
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
    depth_desc(dev),
    depth_comp(dev),
    preprocess_desc(dev),
    preprocess_comp(dev),
    conv_desc(dev),
    conv_comp(dev),
    reconstruct_desc(dev),
    reconstruct_comp(dev),
    capture_desc(dev),
    capture_comp(dev),
    current_features(current_features),
    previous_features(previous_features),
    opt(opt),
    scene_data(scene_data),
    base_camera_index(base_camera_index),
    bound_camera_buffer(),
    capture_pixel_count(0),
    runtime_buffer(
        dev,
        sizeof(runtime_data),
        vk::BufferUsageFlagBits::eStorageBuffer
    ),
    stage_timer(
        dev,
        "wskp (" + std::to_string(current_features.get_layer_count()) +
        " viewports)"
    )
{
    if(opt.reconstruct_world_geometry_from_depth &&
       (!opt.screen_space_geometry || !scene_data))
    {
        throw std::runtime_error(
            "WSKP world-position reconstruction requires raster depth and "
            "a scene stage with camera matrices."
        );
    }
    if(!opt.capture_directory.empty() &&
       current_features.get_layer_count() != 1)
    {
        throw std::runtime_error(
            "WSKP FP32 accumulated-C capture requires exactly one view."
        );
    }
    if((opt.demodulated_input && opt.output != output_mode::FULL) ||
       (opt.bmfr_albedo_removed_input &&
        opt.output != output_mode::FULL &&
        opt.output != output_mode::ACCUMULATED_IRRADIANCE))
    {
        throw std::runtime_error(
            "The selected WSKP diagnostic output is not supported by the "
            "active input contract."
        );
    }
    unsigned input_mode_count =
        unsigned(opt.radiance_albedo_input) +
        unsigned(opt.bmfr_albedo_removed_input) +
        unsigned(opt.demodulated_input) +
        unsigned(opt.strict_irradiance_input);
    if(input_mode_count > 1)
    {
        throw std::runtime_error(
            "WSKP input modes are mutually exclusive."
        );
    }
    if(opt.strict_irradiance_input &&
       opt.output != output_mode::FULL &&
       opt.output != output_mode::FILTERED_IRRADIANCE &&
       opt.output != output_mode::ACCUMULATED_IRRADIANCE)
    {
        throw std::runtime_error(
            "Strict irradiance input supports only full or "
            "filtered-irradiance or accumulated-irradiance output."
        );
    }

    const render_target& signal_target =
        opt.strict_irradiance_input ? current_features.irradiance :
        (opt.demodulated_input ? current_features.diffuse :
        (opt.radiance_albedo_input || opt.bmfr_albedo_removed_input ?
            current_features.color : current_features.diffuse));
    if(!signal_target)
    {
        throw std::invalid_argument(
            "WSKP input contract requires a signal target that is absent."
        );
    }
    const char* signal_format =
        get_storage_image_format_qualifier(signal_target.format);
    if(!signal_format)
    {
        throw std::invalid_argument(
            "WSKP signal target uses an unsupported storage-image format."
        );
    }
    auto add_gbuffer_formats = [&](auto& defines)
    {
        current_features.get_storage_image_format_defines(defines);
        defines["wskp_signal_format"] = signal_format;
    };

    {
        std::map<std::string, std::string> defines;
        add_gbuffer_formats(defines);
        if(opt.screen_space_depth)
            defines["WSKP_SCREEN_SPACE_DEPTH"];
        shader_source source("shader/wskp_depth.comp", defines);
        depth_desc.add(source);
        depth_comp.init(source, {&depth_desc});
    }
    {
        std::map<std::string, std::string> defines;
        add_gbuffer_formats(defines);
        if(opt.screen_space_geometry)
            defines["WSKP_SCREEN_SPACE_GEOMETRY"];
        if(opt.reconstruct_world_geometry_from_depth)
            defines["WSKP_RECONSTRUCT_WORLD_GEOMETRY"];
        if(!opt.screen_space_geometry ||
           opt.reconstruct_world_geometry_from_depth)
            defines["WSKP_FLIP_REPROJECTION_Y"];
        if(opt.screen_space_depth)
            defines["WSKP_SCREEN_SPACE_DEPTH"];
        if(opt.rt_feature_guides)
            defines["WSKP_RT_FEATURE_GUIDES"];
        if(opt.radiance_albedo_input)
            defines["WSKP_RADIANCE_ALBEDO_INPUT"];
        if(opt.bmfr_albedo_removed_input)
            defines["WSKP_BMFR_ALBEDO_REMOVED_INPUT"];
        if(opt.demodulated_input)
            defines["WSKP_DEMODULATED_INPUT"];
        if(opt.strict_irradiance_input)
            defines["WSKP_STRICT_IRRADIANCE_INPUT"];
        if(!opt.temporal)
            defines["WSKP_TEMPORAL_OFF"];
        shader_source source("shader/wskp_preprocess.comp", defines);
        preprocess_desc.add(source);
        preprocess_comp.init(source, {&preprocess_desc});
    }
    {
        shader_source source("shader/wskp_conv.comp");
        conv_desc.add(source);
        conv_comp.init(source, {&conv_desc});
    }
    {
        std::map<std::string, std::string> defines;
        add_gbuffer_formats(defines);
        if(opt.screen_space_geometry)
            defines["WSKP_SCREEN_SPACE_GEOMETRY"];
        if(opt.rt_feature_guides)
            defines["WSKP_RT_FEATURE_GUIDES"];
        if(opt.radiance_albedo_input)
            defines["WSKP_RADIANCE_ALBEDO_INPUT"];
        if(opt.bmfr_albedo_removed_input)
            defines["WSKP_BMFR_ALBEDO_REMOVED_INPUT"];
        if(opt.demodulated_input)
            defines["WSKP_DEMODULATED_INPUT"];
        if(opt.strict_irradiance_input)
            defines["WSKP_STRICT_IRRADIANCE_INPUT"];
        if(opt.output == output_mode::FILTERED_DIFFUSE)
            defines["WSKP_OUTPUT_FILTERED_DIFFUSE"];
        else if(opt.output == output_mode::FILTERED_IRRADIANCE)
            defines["WSKP_OUTPUT_FILTERED_IRRADIANCE"];
        else if(opt.output == output_mode::ACCUMULATED_IRRADIANCE)
            defines["WSKP_OUTPUT_ACCUMULATED_IRRADIANCE"];
        else if(opt.output == output_mode::RESIDUAL)
            defines["WSKP_OUTPUT_RESIDUAL"];
        shader_source source("shader/wskp_reconstruct.comp", defines);
        reconstruct_desc.add(source);
        reconstruct_comp.init(source, {&reconstruct_desc});
    }
    if(!opt.capture_directory.empty())
    {
        std::filesystem::create_directories(opt.capture_directory);
        shader_source source("shader/wskp_capture.comp");
        capture_desc.add(source);
        capture_comp.init(source, {&capture_desc});
        capture_pixel_count = size_t(current_features.get_size().x) *
            size_t(current_features.get_size().y) *
            size_t(current_features.get_layer_count());
    }

    model_data model = load_model(opt.model_path);
    bool model_is_strict =
        model.contract == model_data::input_contract::STRICT_IRRADIANCE;
    if(model_is_strict != opt.strict_irradiance_input)
    {
        throw std::runtime_error(
            model_is_strict ?
                "Strict-irradiance WSKP model requires "
                "--wskp-input=strict-irradiance." :
                "Legacy WSKP model cannot consume strict irradiance; export "
                "a checkpoint trained with signal_contract=strict-irradiance."
        );
    }
    layers = model.layers;
    init_resources(model);
    if(!opt.reconstruct_world_geometry_from_depth)
        record_command_buffers();
}

wskp_stage::~wskp_stage()
{
    if(opt.capture_directory.empty()) return;
    dev->logical.waitIdle();
    for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        consume_capture(i);
}

wskp_stage::model_data wskp_stage::load_model(const std::string& path)
{
    std::string resolved_path = get_resource_path(path);
    std::ifstream input(resolved_path, std::ios::binary | std::ios::ate);
    if(!input)
        throw std::runtime_error("Unable to open WSKP model " + resolved_path);

    std::streamsize file_size = input.tellg();
    input.seekg(0, std::ios::beg);
    if(file_size < 16)
        throw std::runtime_error("WSKP model is truncated: " + resolved_path);
    std::vector<char> bytes(static_cast<size_t>(file_size));
    if(!input.read(bytes.data(), file_size))
        throw std::runtime_error("Unable to read WSKP model " + resolved_path);

    size_t cursor = 0;
    auto read_u32 = [&]()
    {
        if(cursor + sizeof(uint32_t) > bytes.size())
        {
            throw std::runtime_error(
                "WSKP model header is truncated: " + resolved_path
            );
        }
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + cursor, sizeof(value));
        cursor += sizeof(value);
        return value;
    };

    if(!std::equal(
        WSKP_MODEL_MAGIC.begin(), WSKP_MODEL_MAGIC.end(), bytes.begin()
    ))
        throw std::runtime_error("Invalid WSKP model magic: " + resolved_path);
    cursor += WSKP_MODEL_MAGIC.size();
    uint32_t version = read_u32();
    uint32_t layer_count = read_u32();
    if((version != WSKP_MODEL_VERSION_LEGACY &&
        version != WSKP_MODEL_VERSION_CONTRACT) || layer_count != 6)
    {
        throw std::runtime_error(
            "Unsupported WSKP model version or layer count: " + resolved_path
        );
    }

    model_data result;
    if(version >= WSKP_MODEL_VERSION_CONTRACT)
    {
        uint32_t contract = read_u32();
        if(contract > uint32_t(model_data::input_contract::STRICT_IRRADIANCE))
        {
            throw std::runtime_error(
                "Unsupported WSKP input contract: " + resolved_path
            );
        }
        result.contract = model_data::input_contract(contract);
    }
    for(layer_description& layer: result.layers)
    {
        layer.input_channels = read_u32();
        layer.output_channels = read_u32();
        layer.kernel_size = read_u32();
        layer.weight_offset = read_u32();
    }

    if((bytes.size() - cursor) % sizeof(float) != 0)
    {
        throw std::runtime_error(
            "Invalid WSKP weight payload size: " + resolved_path
        );
    }
    result.weights.resize((bytes.size() - cursor) / sizeof(float));
    std::memcpy(
        result.weights.data(),
        bytes.data() + cursor,
        result.weights.size() * sizeof(float)
    );

    constexpr std::array<std::array<uint32_t, 2>, 6> expected_shapes = {{
        {{10, 14}}, {{14, 14}}, {{14, 14}},
        {{14, 14}}, {{14, 14}}, {{14, 12}}
    }};
    for(size_t i = 0; i < result.layers.size(); ++i)
    {
        const layer_description& layer = result.layers[i];
        uint64_t count = uint64_t(layer.input_channels) *
            layer.output_channels * layer.kernel_size * layer.kernel_size;
        if(layer.input_channels != expected_shapes[i][0] ||
           layer.output_channels != expected_shapes[i][1] ||
           layer.kernel_size != 5 ||
           uint64_t(layer.weight_offset) + count > result.weights.size())
        {
            throw std::runtime_error(
                "WSKP model architecture does not match Tauray's "
                "implementation: " + resolved_path
            );
        }
    }
    return result;
}

void wskp_stage::init_resources(const model_data& model)
{
    const uvec2 size = current_features.get_size();
    const uint32_t layer_count = current_features.get_layer_count();
    auto make_tensor_texture = [&]()
    {
        return std::make_unique<texture>(
            *dev,
            size,
            layer_count,
            vk::Format::eR32G32B32A32Sfloat,
            0,
            nullptr,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eStorage,
            vk::ImageLayout::eGeneral,
            vk::SampleCountFlagBits::e1
        );
    };

    for(size_t i = 0; i < network_input.size(); ++i)
    {
        network_input_textures[i] = make_tensor_texture();
        network_input[i] =
            network_input_textures[i]->get_array_render_target(dev->id);
    }
    for(size_t ping = 0; ping < activations.size(); ++ping)
    for(size_t group = 0; group < activations[ping].size(); ++group)
    {
        activation_textures[ping][group] = make_tensor_texture();
        activations[ping][group] =
            activation_textures[ping][group]->
                get_array_render_target(dev->id);
    }
    for(size_t i = 0; i < history.size(); ++i)
    {
        history_textures[i] = make_tensor_texture();
        history[i] = history_textures[i]->get_array_render_target(dev->id);
    }
    if(!opt.capture_directory.empty())
    {
        const size_t byte_count = capture_pixel_count * sizeof(vec4);
        for(capture_slot& slot: capture_slots)
            slot.buffer = create_download_buffer(*dev, byte_count);
    }

    weight_buffer = create_buffer(
        *dev,
        vk::BufferCreateInfo(
            {},
            model.weights.size() * sizeof(float),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::SharingMode::eExclusive
        ),
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        model.weights.data()
    );
    depth_range_buffer = create_buffer(
        *dev,
        vk::BufferCreateInfo(
            {},
            layer_count * 2 * sizeof(uint32_t),
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::SharingMode::eExclusive
        ),
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
    );
}

void wskp_stage::update(uint32_t frame_index)
{
    if(!opt.capture_directory.empty())
    {
        consume_capture(frame_index);
        capture_slot& slot = capture_slots[frame_index];
        slot.frame_number = dev->ctx->get_displayed_frame_counter();
        slot.pending = dev->ctx->get_displaying() &&
            (opt.capture_frames.empty() ||
             opt.capture_frames.count(slot.frame_number) != 0);
    }

    const bool history_available = history_initialized &&
        dev->ctx->get_displayed_frame_counter() > 0u;
    runtime_data data{
        // Hidden renderer warmup is for ReSTIR reservoirs only. Keep WSKP at
        // logical frame one until the first displayed frame has completed, so
        // displayed frame zero is raw.  Also gate this on stage-local history:
        // a renderer rebuilt mid-run owns newly allocated history images even
        // though the context's displayed-frame counter is already nonzero.
        history_available ? 2u : 1u,
        opt.position_limit_squared,
        opt.normal_limit_squared,
        opt.min_alpha,
        opt.albedo_epsilon
    };
    runtime_buffer.update(frame_index, &data, 0, sizeof(data));
    history_initialized = true;

    if(opt.reconstruct_world_geometry_from_depth)
    {
        const gpu_buffer& camera_data =
            scene_data->get_camera_data_buffer();
        vk::Buffer camera_buffer = camera_data[dev->id];
        if(camera_buffer != bound_camera_buffer)
        {
            bound_camera_buffer = camera_buffer;
            record_command_buffers();
        }
    }
}

void wskp_stage::save_capture_exr(
    const std::filesystem::path& path,
    const float* rgba
) const {
    const char* error = nullptr;
    const int result = SaveEXR(
        rgba,
        int(current_features.get_size().x),
        int(current_features.get_size().y),
        4,
        0,
        path.string().c_str(),
        &error
    );
    if(result != TINYEXR_SUCCESS)
    {
        const std::string detail = error ? error : "unknown TinyEXR error";
        if(error) FreeEXRErrorMessage(error);
        throw std::runtime_error(
            "Unable to write WSKP accumulated-C capture " +
            path.string() + ": " + detail
        );
    }
}

void wskp_stage::consume_capture(uint32_t frame_index)
{
    capture_slot& slot = capture_slots[frame_index];
    if(!slot.pending) return;

    void* mapped = nullptr;
    vmaMapMemory(dev->allocator, slot.buffer.get_allocation(), &mapped);
    vmaInvalidateAllocation(
        dev->allocator, slot.buffer.get_allocation(), 0, VK_WHOLE_SIZE
    );

    std::ostringstream name;
    name << "accumulated-" << slot.frame_number << ".exr";
    save_capture_exr(
        opt.capture_directory / name.str(),
        static_cast<const float*>(mapped)
    );

    vmaUnmapMemory(dev->allocator, slot.buffer.get_allocation());
    slot.pending = false;
}

void wskp_stage::record_command_buffers()
{
    clear_commands();
    const uint32_t layer_count = current_features.get_layer_count();
    const pivec2 size = current_features.get_size();

    for(uint32_t frame_index = 0;
        frame_index < MAX_FRAMES_IN_FLIGHT;
        ++frame_index)
    {
        vk::CommandBuffer cb = begin_compute();
        stage_timer.begin(cb, dev->id, frame_index);

        runtime_buffer.upload(dev->id, frame_index, cb);
        vk::MemoryBarrier upload_barrier{
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead
        };
        cb.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eComputeShader,
            {}, upload_barrier, {}, {}
        );

        depth_comp.bind(cb);
        const render_target& current_depth = opt.screen_space_depth ?
            current_features.depth : current_features.linear_depth;
        vk::Sampler current_depth_sampler = opt.screen_space_depth ?
            nearest_sampler.get_sampler(dev->id) : vk::Sampler{};
        vk::Sampler current_geometry_sampler = opt.screen_space_geometry ?
            nearest_sampler.get_sampler(dev->id) : vk::Sampler{};
        depth_desc.set_image(dev->id, "in_depth", {{
            current_depth_sampler, current_depth.view,
            current_depth.layout
        }});
        depth_desc.set_buffer(dev->id, "depth_ranges", {{
            depth_range_buffer, 0, VK_WHOLE_SIZE
        }});
        depth_comp.push_descriptors(cb, depth_desc, 0);

        depth_push_constants depth_control{size, layer_count, 1};
        depth_comp.push_constants(cb, depth_control);
        cb.dispatch((layer_count + 15u) / 16u, 1, 1);
        compute_barrier(cb);

        depth_control.reset = 0;
        depth_comp.push_constants(cb, depth_control);
        cb.dispatch(
            (uint32_t(size.x) + 15u) / 16u,
            (uint32_t(size.y) + 15u) / 16u,
            layer_count
        );
        compute_barrier(cb);

        preprocess_comp.bind(cb);
        const render_target& current_irradiance =
            opt.strict_irradiance_input ? current_features.irradiance :
            (opt.demodulated_input ? current_features.diffuse :
            (opt.radiance_albedo_input || opt.bmfr_albedo_removed_input ?
                current_features.color : current_features.diffuse));
        preprocess_desc.set_image(dev->id, "in_irradiance", {{
            {}, current_irradiance.view, vk::ImageLayout::eGeneral
        }});
        preprocess_desc.set_image(dev->id, "in_albedo", {{
            {}, current_features.albedo.view, vk::ImageLayout::eGeneral
        }});
        if(!opt.rt_feature_guides)
        {
            preprocess_desc.set_image(dev->id, "in_normal", {{
                {}, current_features.normal.view, vk::ImageLayout::eGeneral
            }});
        }
        const render_target& current_geometry = opt.screen_space_geometry ?
            current_features.depth : current_features.pos;
        const render_target& previous_geometry = opt.screen_space_geometry ?
            previous_features.depth : previous_features.pos;
        preprocess_desc.set_image(dev->id, "in_pos", {{
            current_geometry_sampler, current_geometry.view,
            current_geometry.layout
        }});
        preprocess_desc.set_image(dev->id, "in_screen_motion", {{
            {}, current_features.screen_motion.view,
            vk::ImageLayout::eGeneral
        }});
        if(!opt.rt_feature_guides)
        {
            preprocess_desc.set_image(dev->id, "previous_normal", {{
                {}, previous_features.normal.view, vk::ImageLayout::eGeneral
            }});
        }
        preprocess_desc.set_image(dev->id, "previous_pos", {{
            current_geometry_sampler, previous_geometry.view,
            previous_geometry.layout
        }});
        preprocess_desc.set_image(dev->id, "previous_history", {{
            {}, history[(frame_index + 1) % MAX_FRAMES_IN_FLIGHT].view,
            vk::ImageLayout::eGeneral
        }});
        preprocess_desc.set_image(dev->id, "current_history", {{
            {}, history[frame_index].view, vk::ImageLayout::eGeneral
        }});
        preprocess_desc.set_image(
            dev->id,
            "network_input",
            image_infos(network_input.data(), network_input.size())
        );
        preprocess_desc.set_image(dev->id, "in_depth", {{
            current_depth_sampler, current_depth.view,
            current_depth.layout
        }});
        preprocess_desc.set_buffer(dev->id, "depth_ranges", {{
            depth_range_buffer, 0, VK_WHOLE_SIZE
        }});
        preprocess_desc.set_buffer(dev->id, "runtime", {{
            runtime_buffer[dev->id], 0, VK_WHOLE_SIZE
        }});
        if(opt.rt_feature_guides)
        {
            preprocess_desc.set_image(dev->id, "previous_depth", {{
                {}, previous_features.linear_depth.view,
                vk::ImageLayout::eGeneral
            }});
        }
        if(opt.reconstruct_world_geometry_from_depth)
        {
            preprocess_desc.set_buffer(dev->id, "camera", {{
                bound_camera_buffer, 0, VK_WHOLE_SIZE
            }});
        }
        preprocess_comp.push_descriptors(cb, preprocess_desc, 0);
        preprocess_push_constants preprocess_control{
            size, int32_t(base_camera_index), 0
        };
        preprocess_comp.push_constants(cb, preprocess_control);
        cb.dispatch(
            (uint32_t(size.x) + 15u) / 16u,
            (uint32_t(size.y) + 15u) / 16u,
            layer_count
        );
        compute_barrier(cb);

        const render_target* layer_input = network_input.data();
        for(size_t layer_index = 0;
            layer_index < layers.size();
            ++layer_index)
        {
            size_t output_ping = layer_index % 2;
            render_target* layer_output = activations[output_ping].data();
            conv_comp.bind(cb);
            conv_desc.set_image(
                dev->id,
                "in_features",
                image_infos(layer_input, 4)
            );
            conv_desc.set_image(
                dev->id,
                "out_features",
                image_infos(layer_output, 4)
            );
            conv_desc.set_buffer(dev->id, "weights", {{
                weight_buffer, 0, VK_WHOLE_SIZE
            }});
            conv_comp.push_descriptors(cb, conv_desc, 0);

            const layer_description& layer = layers[layer_index];
            conv_push_constants conv_control{
                size,
                layer.input_channels,
                layer.output_channels,
                layer.weight_offset,
                layer_index + 1 < layers.size() ? 1u : 0u
            };
            conv_comp.push_constants(cb, conv_control);
            cb.dispatch(
                (uint32_t(size.x) + 7u) / 8u,
                (uint32_t(size.y) + 7u) / 8u,
                layer_count * ((layer.output_channels + 3u) / 4u)
            );
            compute_barrier(cb);
            layer_input = layer_output;
        }

        reconstruct_comp.bind(cb);
        reconstruct_desc.set_image(
            dev->id,
            "logits",
            image_infos(activations[1].data(), activations[1].size())
        );
        reconstruct_desc.set_image(
            dev->id,
            "accumulated_irradiance",
            {{
                {}, history[frame_index].view,
                vk::ImageLayout::eGeneral
            }}
        );
        reconstruct_desc.set_image(dev->id, "in_albedo", {{
            {}, current_features.albedo.view, vk::ImageLayout::eGeneral
        }});
        reconstruct_desc.set_image(dev->id, "in_pos", {{
            current_geometry_sampler, current_geometry.view,
            current_geometry.layout
        }});
        reconstruct_desc.set_image(dev->id, "current_irradiance", {{
            {}, current_irradiance.view, vk::ImageLayout::eGeneral
        }});
        reconstruct_desc.set_image(dev->id, "out_color", {{
            {}, current_features.color.view, vk::ImageLayout::eGeneral
        }});
        if(opt.demodulated_input)
        {
            reconstruct_desc.set_image(dev->id, "in_reflection", {{
                {}, current_features.reflection.view,
                vk::ImageLayout::eGeneral
            }});
            reconstruct_desc.set_image(dev->id, "in_material", {{
                {}, current_features.material.view,
                vk::ImageLayout::eGeneral
            }});
        }
        else if(opt.strict_irradiance_input)
        {
            reconstruct_desc.set_image(dev->id, "in_material", {{
                {}, current_features.material.view,
                vk::ImageLayout::eGeneral
            }});
            reconstruct_desc.set_image(dev->id, "in_diffuse_only", {{
                {}, current_features.diffuse_only.view,
                vk::ImageLayout::eGeneral
            }});
        }
        reconstruct_comp.push_descriptors(cb, reconstruct_desc, 0);
        reconstruct_push_constants reconstruct_control{
            size, opt.albedo_epsilon
        };
        reconstruct_comp.push_constants(cb, reconstruct_control);
        cb.dispatch(
            (uint32_t(size.x) + 7u) / 8u,
            (uint32_t(size.y) + 7u) / 8u,
            layer_count
        );

        stage_timer.end(cb, dev->id, frame_index);
        if(!opt.capture_directory.empty())
        {
            compute_barrier(cb);
            capture_comp.bind(cb);
            capture_desc.set_image(dev->id, "in_history", {{
                {}, history[frame_index].view,
                vk::ImageLayout::eGeneral
            }});
            capture_desc.set_buffer(dev->id, "capture", {{
                *capture_slots[frame_index].buffer, 0, VK_WHOLE_SIZE
            }});
            capture_comp.push_descriptors(cb, capture_desc, 0);
            capture_comp.push_constants(cb, capture_push_constants{size});
            cb.dispatch(
                (uint32_t(size.x) + 15u) / 16u,
                (uint32_t(size.y) + 15u) / 16u,
                layer_count
            );
            vk::BufferMemoryBarrier host_read_barrier{
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eHostRead,
                VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED,
                *capture_slots[frame_index].buffer,
                0,
                VK_WHOLE_SIZE
            };
            cb.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eHost,
                {}, {}, host_read_barrier, {}
            );
        }
        end_compute(cb, frame_index);
    }
}

} // namespace tr
