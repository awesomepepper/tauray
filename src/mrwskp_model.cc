#include "mrwskp_model.hh"

#include "misc.hh"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace
{

using namespace tr;

struct expected_layer
{
    mrwskp_layer_kind kind;
    uint32_t input_channels;
    uint32_t output_channels;
};

constexpr std::array<expected_layer, MRWSKP_LAYER_COUNT> EXPECTED_LAYERS = {{
    {mrwskp_layer_kind::CONVOLUTION, 10, 48},
    {mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 48, 48},
    {mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    // Quarter-, half-, then full-resolution prediction heads.
    {mrwskp_layer_kind::CONVOLUTION, 96, 5},
    {mrwskp_layer_kind::CONVOLUTION, 96, 5},
    {mrwskp_layer_kind::CONVOLUTION, 96, 5}
}};

} // namespace

namespace tr
{

mrwskp_model_data load_mrwskp_model(const std::string& path)
{
    const std::string resolved_path = get_resource_path(path);
    std::ifstream input(resolved_path, std::ios::binary | std::ios::ate);
    if(!input)
    {
        throw std::runtime_error(
            "Unable to open MR-WSKP model " + resolved_path +
            ". Export a trained TungstenMRWSKP checkpoint with "
            "tools/export_mrwskp.py."
        );
    }

    const std::streamsize file_size = input.tellg();
    input.seekg(0, std::ios::beg);
    if(file_size < 8 + 6 * std::streamsize(sizeof(uint32_t)))
        throw std::runtime_error("MR-WSKP model is truncated: " + resolved_path);

    std::vector<char> bytes(static_cast<size_t>(file_size));
    if(!input.read(bytes.data(), file_size))
        throw std::runtime_error("Unable to read MR-WSKP model " + resolved_path);

    size_t cursor = 0;
    auto read_u32 = [&]()
    {
        if(cursor + sizeof(uint32_t) > bytes.size())
        {
            throw std::runtime_error(
                "MR-WSKP model header is truncated: " + resolved_path
            );
        }
        uint32_t value = 0;
        std::memcpy(&value, bytes.data() + cursor, sizeof(value));
        cursor += sizeof(value);
        return value;
    };

    if(!std::equal(
        MRWSKP_MODEL_MAGIC.begin(), MRWSKP_MODEL_MAGIC.end(), bytes.begin()
    ))
        throw std::runtime_error("Invalid MR-WSKP model magic: " + resolved_path);
    cursor += MRWSKP_MODEL_MAGIC.size();

    const uint32_t version = read_u32();
    const uint32_t layer_count = read_u32();
    const uint32_t predictor_channels = read_u32();
    const uint32_t feature_channels = read_u32();
    const uint32_t kernel_count = read_u32();
    const uint32_t contract = read_u32();
    if(version != MRWSKP_MODEL_VERSION ||
       layer_count != MRWSKP_LAYER_COUNT ||
       predictor_channels != MRWSKP_PREDICTOR_CHANNELS ||
       feature_channels != MRWSKP_FEATURE_CHANNELS ||
       kernel_count != MRWSKP_KERNEL_COUNT ||
       contract != 0)
    {
        throw std::runtime_error(
            "Unsupported MR-WSKP model metadata: " + resolved_path
        );
    }

    mrwskp_model_data result;
    for(mrwskp_layer_description& layer: result.layers)
    {
        const uint32_t kind = read_u32();
        if(kind > uint32_t(mrwskp_layer_kind::TRANSPOSED_CONVOLUTION))
            throw std::runtime_error("Invalid MR-WSKP layer kind: " + resolved_path);
        layer.kind = mrwskp_layer_kind(kind);
        layer.input_channels = read_u32();
        layer.output_channels = read_u32();
        layer.kernel_size = read_u32();
        layer.weight_offset = read_u32();
        layer.bias_offset = read_u32();
    }

    if((bytes.size() - cursor) % sizeof(float) != 0)
    {
        throw std::runtime_error(
            "Invalid MR-WSKP parameter payload size: " + resolved_path
        );
    }
    result.parameters.resize((bytes.size() - cursor) / sizeof(float));
    std::memcpy(
        result.parameters.data(), bytes.data() + cursor,
        result.parameters.size() * sizeof(float)
    );

    uint64_t expected_offset = 0;
    for(size_t i = 0; i < result.layers.size(); ++i)
    {
        const mrwskp_layer_description& layer = result.layers[i];
        const expected_layer& expected = EXPECTED_LAYERS[i];
        const uint64_t weight_count = uint64_t(layer.input_channels) *
            uint64_t(layer.output_channels) * uint64_t(layer.kernel_size) *
            uint64_t(layer.kernel_size);
        const uint64_t end_offset = uint64_t(layer.bias_offset) +
            uint64_t(layer.output_channels);
        if(layer.kind != expected.kind ||
           layer.input_channels != expected.input_channels ||
           layer.output_channels != expected.output_channels ||
           layer.kernel_size != 3 ||
           uint64_t(layer.weight_offset) != expected_offset ||
           uint64_t(layer.bias_offset) != expected_offset + weight_count ||
           end_offset > result.parameters.size())
        {
            throw std::runtime_error(
                "MR-WSKP model architecture or offsets do not match the "
                "Tungsten 64-spp network: " + resolved_path
            );
        }
        expected_offset = end_offset;
    }
    if(expected_offset != result.parameters.size())
    {
        throw std::runtime_error(
            "MR-WSKP model has trailing or missing parameters: " + resolved_path
        );
    }

    return result;
}

} // namespace tr
