#include "mrwskp_model.hh"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{

struct test_layer
{
    tr::mrwskp_layer_kind kind;
    uint32_t input_channels;
    uint32_t output_channels;
};

constexpr std::array<test_layer, tr::MRWSKP_LAYER_COUNT> LAYERS = {{
    {tr::mrwskp_layer_kind::CONVOLUTION, 10, 48},
    {tr::mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {tr::mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {tr::mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {tr::mrwskp_layer_kind::CONVOLUTION, 48, 48},
    {tr::mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 48, 48},
    {tr::mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {tr::mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {tr::mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {tr::mrwskp_layer_kind::TRANSPOSED_CONVOLUTION, 96, 48},
    {tr::mrwskp_layer_kind::CONVOLUTION, 96, 5},
    {tr::mrwskp_layer_kind::CONVOLUTION, 96, 5},
    {tr::mrwskp_layer_kind::CONVOLUTION, 96, 5}
}};

void write_u32(std::ofstream& output, uint32_t value)
{
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

size_t write_valid_model(const std::filesystem::path& path)
{
    std::ofstream output(path, std::ios::binary);
    output.write(
        tr::MRWSKP_MODEL_MAGIC.data(), tr::MRWSKP_MODEL_MAGIC.size()
    );
    write_u32(output, tr::MRWSKP_MODEL_VERSION);
    write_u32(output, tr::MRWSKP_LAYER_COUNT);
    write_u32(output, tr::MRWSKP_PREDICTOR_CHANNELS);
    write_u32(output, tr::MRWSKP_FEATURE_CHANNELS);
    write_u32(output, tr::MRWSKP_KERNEL_COUNT);
    write_u32(output, 0);

    uint32_t offset = 0;
    for(const test_layer& layer: LAYERS)
    {
        const uint32_t weight_count = layer.input_channels *
            layer.output_channels * 9u;
        write_u32(output, uint32_t(layer.kind));
        write_u32(output, layer.input_channels);
        write_u32(output, layer.output_channels);
        write_u32(output, 3);
        write_u32(output, offset);
        write_u32(output, offset + weight_count);
        offset += weight_count + layer.output_channels;
    }

    std::vector<float> zeros(offset, 0.0f);
    output.write(
        reinterpret_cast<const char*>(zeros.data()),
        std::streamsize(zeros.size() * sizeof(float))
    );
    return zeros.size();
}

} // namespace

int main()
{
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        "tauray-mrwskp-model-cpu-test.mrwskp";
    try
    {
        const size_t expected_parameters = write_valid_model(path);
        const tr::mrwskp_model_data model =
            tr::load_mrwskp_model(path.string());
        if(model.parameters.size() != expected_parameters ||
           expected_parameters != 287343)
        {
            throw std::runtime_error("unexpected MR-WSKP parameter count");
        }
        if(model.layers.front().input_channels != 10 ||
           model.layers.back().output_channels != 5)
        {
            throw std::runtime_error("unexpected MR-WSKP layer metadata");
        }

        {
            std::fstream corrupt(path, std::ios::binary | std::ios::in |
                std::ios::out);
            corrupt.put('X');
        }
        bool rejected = false;
        try
        {
            (void)tr::load_mrwskp_model(path.string());
        }
        catch(const std::runtime_error&)
        {
            rejected = true;
        }
        if(!rejected)
            throw std::runtime_error("invalid MR-WSKP magic was accepted");
    }
    catch(const std::exception& error)
    {
        std::filesystem::remove(path);
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::filesystem::remove(path);
    return 0;
}
