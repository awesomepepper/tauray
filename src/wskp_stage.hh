#ifndef TAURAY_WSKP_STAGE_HH
#define TAURAY_WSKP_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "gpu_buffer.hh"
#include "sampler.hh"
#include "stage.hh"
#include "timer.hh"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace tr
{

class wskp_stage: public single_device_stage
{
public:
    enum class output_mode
    {
        FULL = 0,
        FILTERED_DIFFUSE,
        RESIDUAL
    };

    struct options
    {
        std::string model_path = "data/wskp/classroom.wskp";
        float position_limit_squared = 0.01f;
        float normal_limit_squared = 1.0f;
        float min_alpha = 0.2f;
        float albedo_epsilon = 0.001f;

        // Use screen-space depth as the temporal position guide instead of
        // world position. This remains an internal renderer choice.
        bool screen_space_geometry = false;

        // Normalize NDC z/w depth instead of linear view-space depth for the
        // network's scalar depth channel. BMFR-contract data uses NDC depth.
        bool screen_space_depth = false;

        // The path tracer stores BMFR-compatible NDC depth and an uncompressed
        // first-hit normal together in the linear-depth target. This avoids
        // raster/RT feature disagreement and octahedral normal quantization.
        bool rt_feature_guides = false;

        // Divide full linear radiance by first-hit albedo before temporal and
        // spatial filtering, then remodulate it during reconstruction.
        bool radiance_albedo_input = false;

        // Remove first-bounce albedo from full Path Tracer radiance, filter the
        // HDR signal, and multiply albedo back exactly as in the WSKP
        // paper/reference implementation; do not preserve a beauty residual.
        bool bmfr_albedo_removed_input = false;

        // ReSTIR can provide separate demodulated diffuse and reflection
        // buffers. WSKP filters only diffuse and remodulates/recombines both.
        bool demodulated_input = false;

        // Diagnostic selection for non-demodulated reconstruction.
        output_mode output = output_mode::FULL;
    };

    wskp_stage(
        device& dev,
        gbuffer_target& current_features,
        gbuffer_target& previous_features,
        const options& opt
    );
    wskp_stage(const wskp_stage& other) = delete;
    wskp_stage(wskp_stage&& other) = delete;

    virtual void update(uint32_t frame_index) override;

private:
    struct layer_description
    {
        uint32_t input_channels;
        uint32_t output_channels;
        uint32_t kernel_size;
        uint32_t weight_offset;
    };

    struct model_data
    {
        std::array<layer_description, 6> layers;
        std::vector<float> weights;
    };

    static model_data load_model(const std::string& path);
    void init_resources(const model_data& model);
    void record_command_buffers();

    sampler nearest_sampler;
    push_descriptor_set depth_desc;
    compute_pipeline depth_comp;
    push_descriptor_set preprocess_desc;
    compute_pipeline preprocess_comp;
    push_descriptor_set conv_desc;
    compute_pipeline conv_comp;
    push_descriptor_set reconstruct_desc;
    compute_pipeline reconstruct_comp;

    gbuffer_target current_features;
    gbuffer_target previous_features;
    options opt;
    std::array<layer_description, 6> layers;

    std::array<std::unique_ptr<texture>, 4> network_input_textures;
    std::array<render_target, 4> network_input;
    std::array<std::array<std::unique_ptr<texture>, 4>, 2> activation_textures;
    std::array<std::array<render_target, 4>, 2> activations;
    std::array<std::unique_ptr<texture>, 2> history_textures;
    std::array<render_target, 2> history;

    vkm<vk::Buffer> weight_buffer;
    vkm<vk::Buffer> depth_range_buffer;
    gpu_buffer runtime_buffer;
    timer stage_timer;
};

} // namespace tr

#endif // TAURAY_WSKP_STAGE_HH
