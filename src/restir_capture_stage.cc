#include "restir_capture_stage.hh"

#include "misc.hh"
#include "log.hh"
#include "shader_source.hh"
#include "tinyexr.h"

#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
using namespace tr;

constexpr size_t BASE_CAPTURE_AOV_COUNT = 4;

struct capture_push_constants
{
    pivec2 size;
    float albedo_epsilon;
};

static_assert(sizeof(capture_push_constants) <= 128);

}

namespace tr
{

restir_capture_stage::restir_capture_stage(
    device& dev,
    const gbuffer_target& features,
    const options& opt
): single_device_stage(dev),
   opt(opt),
   size(features.get_size()),
   capture_emission(bool(features.emission)),
   pixel_count(size_t(size.x) * size_t(size.y)),
   byte_count(
       (BASE_CAPTURE_AOV_COUNT + size_t(capture_emission)) *
       pixel_count * sizeof(vec4)
   ),
   nearest_sampler(
       dev, vk::Filter::eNearest, vk::Filter::eNearest,
       vk::SamplerAddressMode::eClampToEdge,
       vk::SamplerAddressMode::eClampToEdge,
       vk::SamplerMipmapMode::eNearest, 0, true, false
   ),
   descriptors(dev),
   pipeline(dev)
{
    TR_LOG(
        "Initializing ReSTIR capture: color=", bool(features.color),
        ", albedo=", bool(features.albedo),
        ", normal=", bool(features.normal),
        ", depth=", bool(features.depth),
        ", emission=", capture_emission,
        ", output=", opt.output_directory.string()
    );
    if(!features.color || !features.albedo || !features.normal ||
       !features.depth)
        throw std::runtime_error(
            "ReSTIR capture requires color, albedo, normal and depth"
        );

    std::vector<const char*> directories = {
        "beauty", "albedo", "shading_normal", "depth"
    };
    if(capture_emission) directories.push_back("emission");
    for(const char* directory: directories)
        std::filesystem::create_directories(opt.output_directory / directory);

    TR_LOG("Compiling ReSTIR capture shader");

    std::map<std::string, std::string> defines;
    if(capture_emission) defines["CAPTURE_EMISSION"];
    shader_source source("shader/restir_capture.comp", defines);
    descriptors.add(source);
    pipeline.init(source, {&descriptors});
    TR_LOG("Allocating ReSTIR capture readback buffers");

    for(uint32_t frame_index = 0;
        frame_index < MAX_FRAMES_IN_FLIGHT;
        ++frame_index)
    {
        slots[frame_index].buffer = create_download_buffer(dev, byte_count);

        vk::CommandBuffer cb = begin_compute();
        descriptors.set_image(dev.id, "in_color", {{
            {}, features.color.view, vk::ImageLayout::eGeneral
        }});
        descriptors.set_image(dev.id, "in_albedo", {{
            {}, features.albedo.view, vk::ImageLayout::eGeneral
        }});
        descriptors.set_image(dev.id, "in_normal", {{
            {}, features.normal.view, vk::ImageLayout::eGeneral
        }});
        descriptors.set_image(dev.id, "in_depth", {{
            nearest_sampler.get_sampler(dev.id), features.depth.view,
            features.depth.layout
        }});
        if(capture_emission)
        {
            descriptors.set_image(dev.id, "in_emission", {{
                {}, features.emission.view, vk::ImageLayout::eGeneral
            }});
        }
        descriptors.set_buffer(dev.id, "capture", {{
            *slots[frame_index].buffer, 0, VK_WHOLE_SIZE
        }});

        pipeline.bind(cb);
        pipeline.push_descriptors(cb, descriptors, 0);
        pipeline.push_constants(cb, capture_push_constants{
            size, opt.albedo_epsilon
        });
        cb.dispatch(
            (uint32_t(size.x) + 15u) / 16u,
            (uint32_t(size.y) + 15u) / 16u,
            1
        );
        vk::BufferMemoryBarrier host_read_barrier{
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eHostRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            *slots[frame_index].buffer,
            0,
            VK_WHOLE_SIZE
        };
        cb.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eHost,
            {}, {}, host_read_barrier, {}
        );
        end_compute(cb, frame_index);
    }
    TR_LOG("Finished initializing ReSTIR capture");
}

restir_capture_stage::~restir_capture_stage()
{
    dev->logical.waitIdle();
    for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) consume(i);
}

void restir_capture_stage::update(uint32_t frame_index)
{
    consume(frame_index);
    // Warm-up renders advance the internal frame counter but are deliberately
    // hidden from normal output. Number captures in the same displayed-frame
    // domain as camera replay/headless output, and never enqueue a hidden
    // warm-up frame. Otherwise warm-up frame 0 is mislabeled as dataset frame
    // 0 and every later selected frame is shifted by the warm-up count.
    slots[frame_index].frame_number =
        dev->ctx->get_displayed_frame_counter();
    slots[frame_index].pending = dev->ctx->get_displaying() &&
        (opt.selected_frames.empty() ||
         opt.selected_frames.count(slots[frame_index].frame_number) != 0);
}

void restir_capture_stage::save_exr(
    const std::filesystem::path& path,
    const float* packed_rgba,
    unsigned channels
) const {
    std::vector<float> pixels(pixel_count * channels);
    for(size_t pixel = 0; pixel < pixel_count; ++pixel)
    for(unsigned channel = 0; channel < channels; ++channel)
        pixels[pixel * channels + channel] =
            packed_rgba[pixel * 4 + channel];
    const char* error = nullptr;
    const int result = SaveEXR(
        pixels.data(), size.x, size.y, int(channels), 0,
        path.string().c_str(), &error
    );
    if(result != TINYEXR_SUCCESS)
    {
        const std::string detail = error ? error : "unknown TinyEXR error";
        if(error) FreeEXRErrorMessage(error);
        throw std::runtime_error(
            "Unable to write ReSTIR capture " + path.string() + ": " + detail
        );
    }
}

void restir_capture_stage::consume(uint32_t frame_index)
{
    slot& current = slots[frame_index];
    if(!current.pending) return;

    void* mapped = nullptr;
    vmaMapMemory(dev->allocator, current.buffer.get_allocation(), &mapped);
    vmaInvalidateAllocation(
        dev->allocator, current.buffer.get_allocation(), 0, VK_WHOLE_SIZE
    );
    const float* values = static_cast<const float*>(mapped);

    std::ostringstream index;
    index << std::setfill('0') << std::setw(6) << current.frame_number;
    const std::string suffix = index.str() + ".exr";
    const struct output_description
    {
        const char* directory;
        const char* prefix;
        unsigned channels;
    } base_outputs[BASE_CAPTURE_AOV_COUNT] = {
        {"beauty", "beauty", 3},
        {"albedo", "albedo", 3},
        {"shading_normal", "shading_normal", 3},
        {"depth", "depth", 1}
    };
    std::vector<output_description> outputs(
        std::begin(base_outputs), std::end(base_outputs)
    );
    if(capture_emission)
        outputs.push_back({"emission", "emission", 3});
    for(size_t aov = 0; aov < outputs.size(); ++aov)
    {
        const float* aov_data = values + aov * pixel_count * 4;
        save_exr(
            opt.output_directory / outputs[aov].directory /
                (std::string(outputs[aov].prefix) + suffix),
            aov_data, outputs[aov].channels
        );
    }

    vmaUnmapMemory(dev->allocator, current.buffer.get_allocation());
    current.pending = false;
}

}
