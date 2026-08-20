#ifndef TAURAY_MRWSKP_MODEL_HH
#define TAURAY_MRWSKP_MODEL_HH

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace tr
{

constexpr uint32_t MRWSKP_MODEL_VERSION = 1;
constexpr uint32_t MRWSKP_PREDICTOR_CHANNELS = 10;
constexpr uint32_t MRWSKP_FEATURE_CHANNELS = 48;
constexpr uint32_t MRWSKP_KERNEL_COUNT = 2;
constexpr uint32_t MRWSKP_LAYER_COUNT = 13;
constexpr std::array<char, 8> MRWSKP_MODEL_MAGIC = {
    'T', 'R', 'M', 'R', 'W', 'S', 'K', 'P'
};

enum class mrwskp_layer_kind: uint32_t
{
    CONVOLUTION = 0,
    TRANSPOSED_CONVOLUTION = 1
};

struct mrwskp_layer_description
{
    mrwskp_layer_kind kind;
    uint32_t input_channels;
    uint32_t output_channels;
    uint32_t kernel_size;
    uint32_t weight_offset;
    uint32_t bias_offset;
};

struct mrwskp_model_data
{
    std::array<mrwskp_layer_description, MRWSKP_LAYER_COUNT> layers;
    std::vector<float> parameters;
};

// Loads the fixed 64-spp Tungsten architecture exported by
// tools/export_mrwskp.py. Relative paths are resolved through Tauray's normal
// resource search path.
mrwskp_model_data load_mrwskp_model(const std::string& path);

} // namespace tr

#endif // TAURAY_MRWSKP_MODEL_HH
