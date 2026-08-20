#ifndef TAURAY_MRWSKP_STAGE_HH
#define TAURAY_MRWSKP_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "mrwskp_model.hh"
#include "sampler.hh"
#include "stage.hh"
#include "timer.hh"

#include <array>
#include <memory>
#include <string>

namespace tr
{

// Spatial three-resolution U-Net denoiser used by the paper's 64-spp Tungsten
// experiments. The network runs entirely in Vulkan compute and writes the
// denoised full-linear-HDR result back to features.color.
class mrwskp_stage: public single_device_stage
{
public:
    struct options
    {
        std::string model_path =
            "data/mrwskp/kitchen-restir-1spp-overfit.mrwskp";
        float albedo_epsilon = 0.01f;
        float effective_albedo_threshold = 0.001f;
    };

    mrwskp_stage(
        device& dev,
        gbuffer_target& features,
        const options& opt
    );
    mrwskp_stage(const mrwskp_stage&) = delete;
    mrwskp_stage(mrwskp_stage&&) = delete;

private:
    struct tensor
    {
        std::unique_ptr<texture> image;
        render_target target;
        uvec2 size = uvec2(0);
        uint32_t groups = 0;
    };

    void init_tensor(tensor& value, uvec2 size, uint32_t groups);
    void init_resources(const mrwskp_model_data& model);
    void record_command_buffers();

    sampler nearest_sampler;
    push_descriptor_set depth_desc;
    compute_pipeline depth_comp;
    push_descriptor_set preprocess_desc;
    compute_pipeline preprocess_comp;
    push_descriptor_set conv_desc;
    compute_pipeline conv_comp;
    push_descriptor_set pool_desc;
    compute_pipeline pool_comp;
    push_descriptor_set deconv_desc;
    compute_pipeline deconv_comp;
    push_descriptor_set filter_desc;
    compute_pipeline filter_comp;
    push_descriptor_set blend_desc;
    compute_pipeline blend_comp;
    push_descriptor_set output_desc;
    compute_pipeline output_comp;

    gbuffer_target features;
    options opt;
    std::array<mrwskp_layer_description, MRWSKP_LAYER_COUNT> layers;

    tensor predictor;
    std::array<tensor, 5> encoder;
    std::array<tensor, 5> pooled;
    std::array<tensor, 5> decoder;
    // Indexed by signal scale: 0 = full, 1 = half, 2 = quarter.
    std::array<tensor, 3> heads;
    // Full, half, quarter, and eighth-resolution irradiance.
    std::array<tensor, 4> irradiance;
    std::array<tensor, 3> filtered;
    std::array<tensor, 3> blended;
    tensor modulation;

    vkm<vk::Buffer> parameter_buffer;
    vkm<vk::Buffer> depth_range_buffer;
    timer stage_timer;
};

} // namespace tr

#endif // TAURAY_MRWSKP_STAGE_HH
