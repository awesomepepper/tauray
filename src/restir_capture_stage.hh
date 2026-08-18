#ifndef TAURAY_RESTIR_CAPTURE_STAGE_HH
#define TAURAY_RESTIR_CAPTURE_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "sampler.hh"
#include "stage.hh"

#include <array>
#include <filesystem>
#include <set>

namespace tr
{

// Captures the exact ReSTIR G-buffer consumed by WSKP. Each frame is packed
// into one host-visible FP32 buffer on the GPU, then written after the owning
// in-flight frame fence has completed.
class restir_capture_stage: public single_device_stage
{
public:
    struct options
    {
        std::filesystem::path output_directory;
        float albedo_epsilon = 0.001f;
        std::set<uint32_t> selected_frames;
    };

    restir_capture_stage(
        device& dev,
        const gbuffer_target& features,
        const options& opt
    );
    ~restir_capture_stage();

    void update(uint32_t frame_index) override;

private:
    struct slot
    {
        vkm<vk::Buffer> buffer;
        uint32_t frame_number = 0;
        bool pending = false;
    };

    void consume(uint32_t frame_index);
    void save_exr(
        const std::filesystem::path& path,
        const float* packed_rgba,
        unsigned channels
    ) const;

    options opt;
    pivec2 size;
    bool capture_emission;
    size_t pixel_count;
    size_t byte_count;
    sampler nearest_sampler;
    push_descriptor_set descriptors;
    compute_pipeline pipeline;
    std::array<slot, MAX_FRAMES_IN_FLIGHT> slots;
};

}

#endif
