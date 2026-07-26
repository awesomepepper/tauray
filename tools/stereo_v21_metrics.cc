#include "json.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace
{

constexpr char GEOMETRY_MAGIC[8] = {'T','V','2','1','G','0','1','\0'};
constexpr uint32_t MAP_VALID = 1u << 0;
constexpr uint32_t MAP_INTERIOR = 1u << 1;
constexpr uint32_t MAP_BOUNDARY = 1u << 2;
constexpr uint32_t MAP_NEAR = 1u << 3;
constexpr uint32_t MAP_ZERO = 1u << 4;
constexpr uint32_t MAP_FAR = 1u << 5;
constexpr uint32_t MAP_DIFFUSE = 1u << 6;
constexpr uint32_t MAP_GLOSSY = 1u << 7;

constexpr uint32_t STATUS_ATTEMPTED = 1u << 0;
constexpr uint32_t STATUS_PROJECTION_VALID = 1u << 1;
constexpr uint32_t STATUS_SURFACE_VALID = 1u << 2;
constexpr uint32_t STATUS_SHIFT_SUCCESS = 1u << 3;
constexpr uint32_t STATUS_FUSION_VALID = 1u << 4;
constexpr uint32_t STATUS_SOURCE_SELECTED = 1u << 5;
constexpr uint32_t STATUS_RECIPROCAL = 1u << 6;
constexpr uint32_t STATUS_REJECT_SHIFT = 8u;

constexpr uint32_t REJECT_NONE = 0u;
constexpr uint32_t REJECT_PROJECTION = 1u;
constexpr uint32_t REJECT_SURFACE = 2u;
constexpr uint32_t REJECT_EMPTY_RESERVOIR = 3u;
constexpr uint32_t REJECT_SHIFT = 4u;
constexpr uint32_t REJECT_WEIGHT = 5u;

struct pixel
{
    float c[4] = {};
};
static_assert(sizeof(pixel) == 4u * sizeof(float));

struct map_record
{
    float source_x = 0.0f;
    float source_y = 0.0f;
    float view_depth = 0.0f;
    uint32_t flags = 0;
};
static_assert(sizeof(map_record) == 16);

struct image
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<pixel> pixels;

    const pixel& at(uint32_t x, uint32_t y) const
    {
        return pixels[size_t(y) * width + x];
    }
};

struct camera_data
{
    glm::dmat4 projection{1.0};
    glm::dmat4 view{1.0};
    glm::dmat4 projection_inverse{1.0};
    glm::dmat4 view_inverse{1.0};
};

struct geometry_cache
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::array<std::vector<map_record>, 2> directions;
};

struct online_correlation
{
    uint64_t count = 0;
    double mean_x = 0.0;
    double mean_y = 0.0;
    double m2_x = 0.0;
    double m2_y = 0.0;
    double covariance = 0.0;

    void add(double x, double y)
    {
        ++count;
        const double dx = x - mean_x;
        mean_x += dx / double(count);
        const double dy = y - mean_y;
        mean_y += dy / double(count);
        m2_x += dx * (x - mean_x);
        m2_y += dy * (y - mean_y);
        covariance += dx * (y - mean_y);
    }

    std::optional<double> rho() const
    {
        const double denominator = std::sqrt(m2_x * m2_y);
        if(count < 2 || !(denominator > 0.0))
            return std::nullopt;
        return covariance / denominator;
    }
};

struct binocular_accumulator
{
    uint64_t count = 0;
    double asinh_bce = 0.0;
    double asinh_energy = 0.0;
    double asinh_common = 0.0;
    double linear_bce = 0.0;
    double linear_energy = 0.0;
    online_correlation correlation;

    void add(
        double target_error,
        double source_error,
        const std::array<double, 3>& target_linear,
        const std::array<double, 3>& source_linear
    ){
        ++count;
        const double difference = target_error - source_error;
        asinh_bce += difference * difference;
        asinh_energy +=
            target_error * target_error + source_error * source_error;
        const double common = target_error + source_error;
        asinh_common += common * common;
        correlation.add(target_error, source_error);
        for(unsigned channel = 0; channel < 3; ++channel)
        {
            const double linear_difference =
                target_linear[channel] - source_linear[channel];
            linear_bce += linear_difference * linear_difference;
            linear_energy +=
                target_linear[channel] * target_linear[channel] +
                source_linear[channel] * source_linear[channel];
        }
    }

    json finish() const
    {
        if(count == 0)
            return {
                {"count", 0},
                {"bce_asinh", nullptr},
                {"nbi_asinh", nullptr},
                {"rho_asinh", nullptr},
                {"bce_linear_rgb", nullptr},
                {"nbi_linear_rgb", nullptr},
                {"common_mode_asinh", nullptr}
            };

        const std::optional<double> correlation_value = correlation.rho();
        return {
            {"count", count},
            {"bce_asinh", asinh_bce / double(count)},
            {"nbi_asinh",
                asinh_energy > 0.0 ? json(asinh_bce / asinh_energy) :
                json(nullptr)},
            {"rho_asinh",
                correlation_value ? json(*correlation_value) : json(nullptr)},
            {"bce_linear_rgb", linear_bce / (3.0 * double(count))},
            {"nbi_linear_rgb",
                linear_energy > 0.0 ? json(linear_bce / linear_energy) :
                json(nullptr)},
            {"common_mode_asinh", asinh_common / double(count)}
        };
    }
};

struct quality_accumulator
{
    uint64_t pixel_count = 0;
    double linear_sse = 0.0;
    double reference_linear_energy = 0.0;
    double asinh_sse = 0.0;
    double bias = 0.0;
    uint64_t gradient_count = 0;
    double gradient_sse = 0.0;
    uint64_t laplacian_count = 0;
    double laplacian_sse = 0.0;
    uint64_t flicker_count = 0;
    double flicker_sse = 0.0;

    json finish(double transformed_range) const
    {
        const double linear_mse = pixel_count ?
            linear_sse / (3.0 * double(pixel_count)) :
            std::numeric_limits<double>::quiet_NaN();
        const double asinh_mse = pixel_count ?
            asinh_sse / double(pixel_count) :
            std::numeric_limits<double>::quiet_NaN();
        json output = {
            {"count", pixel_count},
            {"mse_linear_rgb", pixel_count ? json(linear_mse) : json(nullptr)},
            {"relative_mse_linear_rgb",
                pixel_count && reference_linear_energy > 0.0 ?
                    json(linear_sse / reference_linear_energy) : json(nullptr)},
            {"mse_asinh_luminance",
                pixel_count ? json(asinh_mse) : json(nullptr)},
            {"psnr_asinh",
                pixel_count && asinh_mse > 0.0 && transformed_range > 0.0 ?
                    json(10.0 * std::log10(
                        transformed_range * transformed_range / asinh_mse
                    )) : json(nullptr)},
            {"bias_asinh_luminance",
                pixel_count ? json(bias / double(pixel_count)) : json(nullptr)},
            {"gradient_mse",
                gradient_count ?
                    json(gradient_sse / double(gradient_count)) : json(nullptr)},
            {"laplacian_mse",
                laplacian_count ?
                    json(laplacian_sse / double(laplacian_count)) : json(nullptr)},
            {"temporal_flicker_mse",
                flicker_count ?
                    json(flicker_sse / double(flicker_count)) : json(nullptr)}
        };
        return output;
    }
};

struct algorithm_accumulators
{
    std::map<std::string, binocular_accumulator> regions;
    std::array<quality_accumulator, 2> eyes;
    std::array<std::vector<double>, 2> previous_error;
    bool has_previous = false;
};

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

json read_json(const fs::path& path)
{
    std::ifstream input(path);
    if(!input)
        fail("Unable to open JSON file: " + path.string());
    json value;
    input >> value;
    return value;
}

void write_json(const fs::path& path, const json& value)
{
    if(path.has_parent_path())
        fs::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if(!output)
        fail("Unable to write JSON file: " + path.string());
    output << std::setw(2) << value << '\n';
    if(!output)
        fail("Short JSON write: " + path.string());
}

template<typename T>
void read_exact(std::ifstream& input, T* data, size_t count, const fs::path& path)
{
    const size_t bytes = count * sizeof(T);
    input.read(reinterpret_cast<char*>(data), std::streamsize(bytes));
    if(size_t(input.gcount()) != bytes)
        fail("Short read from " + path.string());
}

image load_raw(
    const fs::path& path,
    uint32_t width,
    uint32_t height,
    bool require_finite
){
    const uintmax_t expected =
        uintmax_t(width) * uintmax_t(height) * sizeof(pixel);
    std::error_code error;
    const uintmax_t actual = fs::file_size(path, error);
    if(error || actual != expected)
    {
        std::ostringstream message;
        message << "RAW size mismatch for " << path.string()
                << ": expected " << expected << ", got ";
        if(error) message << error.message();
        else message << actual;
        fail(message.str());
    }
    image result;
    result.width = width;
    result.height = height;
    result.pixels.resize(size_t(width) * height);
    std::ifstream input(path, std::ios::in | std::ios::binary);
    if(!input)
        fail("Unable to open RAW file: " + path.string());
    read_exact(input, result.pixels.data(), result.pixels.size(), path);
    if(require_finite)
    {
        for(size_t index = 0; index < result.pixels.size(); ++index)
        for(unsigned channel = 0; channel < 4; ++channel)
        {
            if(!std::isfinite(result.pixels[index].c[channel]))
            {
                std::ostringstream message;
                message << "Non-finite RAW value in " << path.string()
                        << " at pixel " << index << ", channel " << channel;
                fail(message.str());
            }
        }
    }
    return result;
}

std::vector<uint32_t> load_status(
    const fs::path& path,
    uint32_t width,
    uint32_t height
){
    const size_t count = size_t(width) * height;
    const uintmax_t expected = count * sizeof(uint32_t);
    std::error_code error;
    const uintmax_t actual = fs::file_size(path, error);
    if(error || actual != expected)
        fail("Status size mismatch for " + path.string());
    std::vector<uint32_t> values(count);
    std::ifstream input(path, std::ios::in | std::ios::binary);
    if(!input)
        fail("Unable to open status file: " + path.string());
    read_exact(input, values.data(), count, path);
    return values;
}

glm::dmat4 parse_matrix(const json& value)
{
    if(!value.is_array() || value.size() != 16)
        fail("Camera matrix must contain 16 column-major values");
    glm::dmat4 matrix(1.0);
    for(unsigned column = 0; column < 4; ++column)
    for(unsigned row = 0; row < 4; ++row)
        matrix[column][row] = value[column * 4 + row].get<double>();
    return matrix;
}

camera_data load_camera(const fs::path& path)
{
    const json value = read_json(path);
    if(!value.contains("projection") ||
       !value.contains("frames") ||
       value["frames"].empty())
    {
        fail("Incomplete camera log: " + path.string());
    }
    camera_data camera;
    camera.projection = parse_matrix(value["projection"]);
    camera.view = parse_matrix(value["frames"][0]["view"]);
    camera.projection_inverse = glm::inverse(camera.projection);
    camera.view_inverse = glm::inverse(camera.view);
    return camera;
}

bool finite3(const pixel& value)
{
    return std::isfinite(value.c[0]) &&
           std::isfinite(value.c[1]) &&
           std::isfinite(value.c[2]);
}

glm::dvec3 vector3(const pixel& value)
{
    return glm::dvec3(value.c[0], value.c[1], value.c[2]);
}

std::optional<std::array<uint32_t, 2>> decode_surface_key(const pixel& value)
{
    std::array<uint32_t, 4> words{};
    for(unsigned channel = 0; channel < 4; ++channel)
    {
        const double component = value.c[channel];
        if(!std::isfinite(component) || component < 0.0 ||
           component > 65535.0 || std::round(component) != component)
        {
            return std::nullopt;
        }
        words[channel] = uint32_t(component);
    }
    return std::array<uint32_t, 2>{
        words[0] | (words[1] << 16u),
        words[2] | (words[3] << 16u)
    };
}

bool same_key(
    const std::array<uint32_t, 2>& a,
    const std::array<uint32_t, 2>& b
){
    return a[0] == b[0] && a[1] == b[1];
}

pixel bilinear(
    const image& source,
    int base_x,
    int base_y,
    double fraction_x,
    double fraction_y
){
    const double weights[4] = {
        (1.0 - fraction_x) * (1.0 - fraction_y),
        fraction_x * (1.0 - fraction_y),
        (1.0 - fraction_x) * fraction_y,
        fraction_x * fraction_y
    };
    const pixel* samples[4] = {
        &source.at(uint32_t(base_x), uint32_t(base_y)),
        &source.at(uint32_t(base_x + 1), uint32_t(base_y)),
        &source.at(uint32_t(base_x), uint32_t(base_y + 1)),
        &source.at(uint32_t(base_x + 1), uint32_t(base_y + 1))
    };
    pixel result{};
    for(unsigned channel = 0; channel < 4; ++channel)
    for(unsigned sample = 0; sample < 4; ++sample)
        result.c[channel] += float(weights[sample] * samples[sample]->c[channel]);
    return result;
}

std::optional<glm::dvec3> project_world(
    const camera_data& camera,
    const glm::dvec3& world,
    uint32_t width,
    uint32_t height
){
    const glm::dvec4 clip =
        camera.projection * camera.view * glm::dvec4(world, 1.0);
    if(!std::isfinite(clip.x) || !std::isfinite(clip.y) ||
       !std::isfinite(clip.z) || !std::isfinite(clip.w) ||
       clip.w <= 0.0)
    {
        return std::nullopt;
    }
    const glm::dvec3 ndc = glm::dvec3(clip) / clip.w;
    if(ndc.x < -1.0 || ndc.x > 1.0 ||
       ndc.y < -1.0 || ndc.y > 1.0 ||
       ndc.z < 0.0 || ndc.z > 1.0)
    {
        return std::nullopt;
    }
    return glm::dvec3(
        (ndc.x * 0.5 + 0.5) * double(width),
        (1.0 - (ndc.y * 0.5 + 0.5)) * double(height),
        ndc.z
    );
}

glm::dvec3 unproject_pixel(
    const camera_data& camera,
    double pixel_x,
    double pixel_y,
    double ndc_z,
    uint32_t width,
    uint32_t height
){
    const glm::dvec2 ndc(
        pixel_x / double(width) * 2.0 - 1.0,
        (1.0 - pixel_y / double(height)) * 2.0 - 1.0
    );
    glm::dvec4 view =
        camera.projection_inverse * glm::dvec4(ndc, ndc_z, 1.0);
    view /= view.w;
    glm::dvec4 world = camera.view_inverse * view;
    return glm::dvec3(world) / world.w;
}

std::array<image, 2> load_pair(
    const json& paths,
    uint32_t width,
    uint32_t height,
    bool finite
){
    if(!paths.is_array() || paths.size() != 2)
        fail("Image pair must contain left and right paths");
    return {
        load_raw(paths[0].get<std::string>(), width, height, finite),
        load_raw(paths[1].get<std::string>(), width, height, finite)
    };
}

geometry_cache build_geometry(const json& job)
{
    geometry_cache cache;
    cache.width = job.at("width").get<uint32_t>();
    cache.height = job.at("height").get<uint32_t>();
    const double zero_distance =
        job.at("zero_disparity_distance").get<double>();

    const auto positions = load_pair(
        job.at("aov").at("world-pos"), cache.width, cache.height, false
    );
    const auto normals = load_pair(
        job.at("aov").at("world-normal"), cache.width, cache.height, false
    );
    const auto materials = load_pair(
        job.at("aov").at("material"), cache.width, cache.height, false
    );
    const auto keys = load_pair(
        job.at("aov").at("surface-key"), cache.width, cache.height, false
    );
    const json camera_paths = job.at("camera");
    if(!camera_paths.is_array() || camera_paths.size() != 2)
        fail("Geometry job needs two camera logs");
    const camera_data cameras[2] = {
        load_camera(camera_paths[0].get<std::string>()),
        load_camera(camera_paths[1].get<std::string>())
    };

    const size_t pixel_count = size_t(cache.width) * cache.height;
    for(unsigned target_eye = 0; target_eye < 2; ++target_eye)
    {
        const unsigned source_eye = 1u - target_eye;
        std::vector<map_record>& records = cache.directions[target_eye];
        records.resize(pixel_count);
        for(uint32_t y = 0; y < cache.height; ++y)
        for(uint32_t x = 0; x < cache.width; ++x)
        {
            const size_t index = size_t(y) * cache.width + x;
            const pixel& target_position = positions[target_eye].pixels[index];
            const pixel& target_normal_pixel = normals[target_eye].pixels[index];
            const pixel& target_material = materials[target_eye].pixels[index];
            const auto target_key = decode_surface_key(
                keys[target_eye].pixels[index]
            );
            if(!target_key || !finite3(target_position) ||
               !finite3(target_normal_pixel) ||
               !std::isfinite(target_material.c[0]) ||
               !std::isfinite(target_material.c[1]) ||
               !std::isfinite(target_material.c[2]))
            {
                continue;
            }

            const glm::dvec3 world = vector3(target_position);
            const auto projected = project_world(
                cameras[source_eye], world, cache.width, cache.height
            );
            if(!projected)
                continue;
            const int base_x = int(std::floor(projected->x - 0.5));
            const int base_y = int(std::floor(projected->y - 0.5));
            if(base_x < 0 || base_y < 0 ||
               base_x + 1 >= int(cache.width) ||
               base_y + 1 >= int(cache.height))
            {
                continue;
            }
            const int offsets[4][2] = {{0,0},{1,0},{0,1},{1,1}};
            bool keys_match = true;
            for(const auto& offset: offsets)
            {
                const auto source_key = decode_surface_key(
                    keys[source_eye].at(
                        uint32_t(base_x + offset[0]),
                        uint32_t(base_y + offset[1])
                    )
                );
                if(!source_key || !same_key(*target_key, *source_key))
                {
                    keys_match = false;
                    break;
                }
            }
            if(!keys_match)
                continue;

            const double fraction_x = projected->x - (double(base_x) + 0.5);
            const double fraction_y = projected->y - (double(base_y) + 0.5);
            const pixel source_position = bilinear(
                positions[source_eye], base_x, base_y, fraction_x, fraction_y
            );
            const pixel source_normal_pixel = bilinear(
                normals[source_eye], base_x, base_y, fraction_x, fraction_y
            );
            const pixel source_material = bilinear(
                materials[source_eye], base_x, base_y, fraction_x, fraction_y
            );
            if(!finite3(source_position) || !finite3(source_normal_pixel))
                continue;

            glm::dvec3 target_normal = vector3(target_normal_pixel);
            glm::dvec3 source_normal = vector3(source_normal_pixel);
            const double target_normal_length = glm::length(target_normal);
            const double source_normal_length = glm::length(source_normal);
            if(!(target_normal_length > 1e-8) ||
               !(source_normal_length > 1e-8))
            {
                continue;
            }
            target_normal /= target_normal_length;
            source_normal /= source_normal_length;
            if(glm::dot(target_normal, source_normal) < 0.95)
                continue;
            if(std::abs(
                double(target_material.c[1]) -
                double(source_material.c[1])
            ) > 0.10)
            {
                continue;
            }

            const auto target_projection = project_world(
                cameras[target_eye], world, cache.width, cache.height
            );
            if(!target_projection)
                continue;
            const glm::dvec3 pixel_x_world = unproject_pixel(
                cameras[target_eye], double(x) + 1.5, double(y) + 0.5,
                target_projection->z, cache.width, cache.height
            );
            const glm::dvec3 pixel_y_world = unproject_pixel(
                cameras[target_eye], double(x) + 0.5, double(y) + 1.5,
                target_projection->z, cache.width, cache.height
            );
            const double footprint = std::max(
                glm::length(pixel_x_world - world),
                glm::length(pixel_y_world - world)
            );
            if(!std::isfinite(footprint) || !(footprint > 0.0))
                continue;
            const glm::dvec3 interpolated_source = vector3(source_position);
            if(glm::length(interpolated_source - world) > 1.5 * footprint)
                continue;

            const auto reciprocal = project_world(
                cameras[target_eye], interpolated_source,
                cache.width, cache.height
            );
            if(!reciprocal)
                continue;
            const double reciprocal_error = glm::length(glm::dvec2(
                reciprocal->x - (double(x) + 0.5),
                reciprocal->y - (double(y) + 0.5)
            ));
            if(reciprocal_error > 0.5)
                continue;

            // The cache stores coordinates as float. A valid double-precision
            // coordinate just inside the last bilinear footprint can round to
            // width-0.5/height-0.5, which would move the reconstructed base
            // texel out of bounds during analysis. Validate the serialized
            // representation, not only the original projection.
            const float stored_source_x = float(projected->x);
            const float stored_source_y = float(projected->y);
            const int stored_base_x =
                int(std::floor(double(stored_source_x) - 0.5));
            const int stored_base_y =
                int(std::floor(double(stored_source_y) - 0.5));
            if(stored_base_x < 0 || stored_base_y < 0 ||
               stored_base_x + 1 >= int(cache.width) ||
               stored_base_y + 1 >= int(cache.height))
            {
                continue;
            }

            map_record& record = records[index];
            record.source_x = stored_source_x;
            record.source_y = stored_source_y;
            const glm::dvec4 target_view =
                cameras[target_eye].view * glm::dvec4(world, 1.0);
            record.view_depth = float(-target_view.z / target_view.w);
            record.flags = MAP_VALID;
            if(record.view_depth < zero_distance * 0.99)
                record.flags |= MAP_NEAR;
            else if(record.view_depth > zero_distance * 1.01)
                record.flags |= MAP_FAR;
            else
                record.flags |= MAP_ZERO;

            const double metallic = target_material.c[0];
            const double roughness = target_material.c[1];
            const double transmittance = target_material.c[2];
            if(roughness >= 0.60 && metallic < 0.50 && transmittance < 0.50)
                record.flags |= MAP_DIFFUSE;
            if(roughness <= 0.25 || metallic >= 0.50)
                record.flags |= MAP_GLOSSY;
        }

        const std::vector<map_record> unclassified = records;
        for(uint32_t y = 0; y < cache.height; ++y)
        for(uint32_t x = 0; x < cache.width; ++x)
        {
            map_record& record = records[size_t(y) * cache.width + x];
            if((record.flags & MAP_VALID) == 0u)
                continue;
            bool boundary = false;
            for(int dy = -2; dy <= 2 && !boundary; ++dy)
            for(int dx = -2; dx <= 2; ++dx)
            {
                const int nx = int(x) + dx;
                const int ny = int(y) + dy;
                if(nx < 0 || ny < 0 ||
                   nx >= int(cache.width) || ny >= int(cache.height) ||
                   (unclassified[
                       size_t(ny) * cache.width + size_t(nx)
                   ].flags & MAP_VALID) == 0u)
                {
                    boundary = true;
                    break;
                }
            }
            record.flags |= boundary ? MAP_BOUNDARY : MAP_INTERIOR;
        }
    }
    return cache;
}

void save_geometry(const fs::path& path, const geometry_cache& cache)
{
    if(path.has_parent_path())
        fs::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::out | std::ios::binary);
    if(!output)
        fail("Unable to write geometry cache: " + path.string());
    output.write(GEOMETRY_MAGIC, sizeof(GEOMETRY_MAGIC));
    output.write(reinterpret_cast<const char*>(&cache.width), sizeof(cache.width));
    output.write(reinterpret_cast<const char*>(&cache.height), sizeof(cache.height));
    for(const auto& direction: cache.directions)
    {
        output.write(
            reinterpret_cast<const char*>(direction.data()),
            std::streamsize(direction.size() * sizeof(map_record))
        );
    }
    if(!output)
        fail("Short geometry cache write: " + path.string());
}

geometry_cache load_geometry(const fs::path& path)
{
    std::ifstream input(path, std::ios::in | std::ios::binary);
    if(!input)
        fail("Unable to open geometry cache: " + path.string());
    char magic[sizeof(GEOMETRY_MAGIC)] = {};
    read_exact(input, magic, sizeof(magic), path);
    if(std::memcmp(magic, GEOMETRY_MAGIC, sizeof(magic)) != 0)
        fail("Unsupported geometry cache: " + path.string());
    geometry_cache cache;
    read_exact(input, &cache.width, 1, path);
    read_exact(input, &cache.height, 1, path);
    const size_t count = size_t(cache.width) * cache.height;
    for(auto& direction: cache.directions)
    {
        direction.resize(count);
        read_exact(input, direction.data(), count, path);
    }
    return cache;
}

double luminance(const pixel& value)
{
    return 0.2126 * double(value.c[0]) +
           0.7152 * double(value.c[1]) +
           0.0722 * double(value.c[2]);
}

double transform_luminance(const pixel& value, double scale)
{
    return std::asinh(luminance(value) / scale);
}

pixel average(const pixel& a, const pixel& b)
{
    pixel result;
    for(unsigned channel = 0; channel < 4; ++channel)
        result.c[channel] = 0.5f * (a.c[channel] + b.c[channel]);
    return result;
}

std::array<double, 3> linear_error(const pixel& estimate, const pixel& reference)
{
    return {
        double(estimate.c[0]) - reference.c[0],
        double(estimate.c[1]) - reference.c[1],
        double(estimate.c[2]) - reference.c[2]
    };
}

bool region_matches(
    const std::string& name,
    uint32_t map_flags,
    uint32_t status
){
    if((map_flags & MAP_VALID) == 0u)
        return false;
    if(name == "all") return true;
    if(name == "interior") return (map_flags & MAP_INTERIOR) != 0u;
    if(name == "boundary") return (map_flags & MAP_BOUNDARY) != 0u;
    if(name == "z_lt_d") return (map_flags & MAP_NEAR) != 0u;
    if(name == "z_eq_d") return (map_flags & MAP_ZERO) != 0u;
    if(name == "z_gt_d") return (map_flags & MAP_FAR) != 0u;
    if(name == "diffuse") return (map_flags & MAP_DIFFUSE) != 0u;
    if(name == "glossy") return (map_flags & MAP_GLOSSY) != 0u;
    if(name == "fusion_valid")
        return (status & STATUS_FUSION_VALID) != 0u;
    if(name == "source_selected")
        return (status & STATUS_SOURCE_SELECTED) != 0u;
    if(name == "reciprocal")
        return (status & STATUS_RECIPROCAL) != 0u;
    if(name == "fallback")
    {
        return (status & STATUS_ATTEMPTED) != 0u &&
               (status & STATUS_FUSION_VALID) == 0u;
    }
    fail("Unknown region: " + name);
}

fs::path sequence_path(
    const json& sequence,
    unsigned eye,
    uint32_t frame
){
    const fs::path directory = sequence.at("directory").get<std::string>();
    const std::string prefix = sequence.value("prefix", "eye_");
    return directory / (
        prefix + std::to_string(eye) + "_" + std::to_string(frame) + ".raw"
    );
}

fs::path status_path(
    const fs::path& directory,
    unsigned eye,
    uint32_t frame
){
    std::ostringstream filename;
    filename << "status_" << (eye == 0 ? "left" : "right") << '_'
             << std::setfill('0') << std::setw(6) << frame << ".u32";
    return directory / filename.str();
}

double transformed_scale(
    const geometry_cache& geometry,
    const std::array<image, 2>& reference
){
    std::vector<double> positive;
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        const auto& records = geometry.directions[eye];
        for(size_t index = 0; index < records.size(); ++index)
        {
            if((records[index].flags & MAP_VALID) == 0u)
                continue;
            const double value = luminance(reference[eye].pixels[index]);
            if(std::isfinite(value) && value > 0.0)
                positive.push_back(value);
        }
    }
    if(positive.empty())
        return 1e-6;
    const size_t middle = positive.size() / 2;
    std::nth_element(
        positive.begin(), positive.begin() + middle, positive.end()
    );
    return std::max(positive[middle], 1e-6);
}

std::map<std::string, uint64_t> geometry_counts(
    const geometry_cache& geometry
){
    const std::vector<std::string> regions = {
        "all", "interior", "boundary", "z_lt_d", "z_eq_d", "z_gt_d",
        "diffuse", "glossy"
    };
    std::map<std::string, uint64_t> counts;
    for(const std::string& region: regions)
    for(const auto& direction: geometry.directions)
    for(const map_record& record: direction)
    {
        if(region_matches(region, record.flags, 0u))
            ++counts[region];
    }
    return counts;
}

void accumulate_quality(
    quality_accumulator& accumulator,
    const image& estimate,
    const image& reference,
    const std::vector<map_record>& map,
    double scale,
    double transformed_range,
    std::vector<double>& current_error,
    const std::vector<double>* previous_error
){
    (void)transformed_range;
    (void)map;
    const uint32_t width = estimate.width;
    const uint32_t height = estimate.height;
    const size_t count = size_t(width) * height;
    current_error.assign(count, std::numeric_limits<double>::quiet_NaN());
    for(size_t index = 0; index < count; ++index)
    {
        const pixel& value = estimate.pixels[index];
        const pixel& truth = reference.pixels[index];
        const auto linear = linear_error(value, truth);
        for(unsigned channel = 0; channel < 3; ++channel)
        {
            accumulator.linear_sse += linear[channel] * linear[channel];
            accumulator.reference_linear_energy +=
                double(truth.c[channel]) * truth.c[channel];
        }
        const double error =
            transform_luminance(value, scale) -
            transform_luminance(truth, scale);
        current_error[index] = error;
        accumulator.asinh_sse += error * error;
        accumulator.bias += error;
        ++accumulator.pixel_count;
        if(previous_error && std::isfinite((*previous_error)[index]))
        {
            const double delta = error - (*previous_error)[index];
            accumulator.flicker_sse += delta * delta;
            ++accumulator.flicker_count;
        }
    }

    auto valid_error = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < int(width) && y < int(height) &&
            std::isfinite(current_error[size_t(y) * width + size_t(x)]);
    };
    for(uint32_t y = 0; y < height; ++y)
    for(uint32_t x = 0; x < width; ++x)
    {
        const size_t index = size_t(y) * width + x;
        if(!std::isfinite(current_error[index]))
            continue;
        if(x + 1 < width && valid_error(int(x + 1), int(y)))
        {
            const double gradient =
                current_error[index + 1] - current_error[index];
            accumulator.gradient_sse += gradient * gradient;
            ++accumulator.gradient_count;
        }
        if(y + 1 < height && valid_error(int(x), int(y + 1)))
        {
            const double gradient =
                current_error[index + width] - current_error[index];
            accumulator.gradient_sse += gradient * gradient;
            ++accumulator.gradient_count;
        }
        if(valid_error(int(x) - 1, int(y)) &&
           valid_error(int(x) + 1, int(y)) &&
           valid_error(int(x), int(y) - 1) &&
           valid_error(int(x), int(y) + 1))
        {
            const double laplacian =
                4.0 * current_error[index] -
                current_error[index - 1] -
                current_error[index + 1] -
                current_error[index - width] -
                current_error[index + width];
            accumulator.laplacian_sse += laplacian * laplacian;
            ++accumulator.laplacian_count;
        }
    }
}

json analyze(const json& job)
{
    const geometry_cache geometry = load_geometry(
        job.at("geometry").get<std::string>()
    );
    const uint32_t width = job.at("width").get<uint32_t>();
    const uint32_t height = job.at("height").get<uint32_t>();
    if(width != geometry.width || height != geometry.height)
        fail("Analysis dimensions do not match geometry cache");

    const json reference_paths = job.at("references");
    if(!reference_paths.is_array() || reference_paths.size() != 2)
        fail("Analysis needs two split references");
    const auto split0 = load_pair(reference_paths[0], width, height, true);
    const auto split1 = load_pair(reference_paths[1], width, height, true);
    std::array<image, 2> reference;
    for(unsigned eye = 0; eye < 2; ++eye)
    {
        reference[eye].width = width;
        reference[eye].height = height;
        reference[eye].pixels.resize(size_t(width) * height);
        for(size_t index = 0; index < reference[eye].pixels.size(); ++index)
        {
            reference[eye].pixels[index] =
                average(split0[eye].pixels[index], split1[eye].pixels[index]);
        }
    }
    const double scale = transformed_scale(geometry, reference);
    double transformed_min = std::numeric_limits<double>::infinity();
    double transformed_max = -std::numeric_limits<double>::infinity();
    for(unsigned eye = 0; eye < 2; ++eye)
    for(size_t index = 0; index < reference[eye].pixels.size(); ++index)
    {
        if((geometry.directions[eye][index].flags & MAP_VALID) == 0u)
            continue;
        const double value = transform_luminance(
            reference[eye].pixels[index], scale
        );
        transformed_min = std::min(transformed_min, value);
        transformed_max = std::max(transformed_max, value);
    }
    const double transformed_range =
        std::isfinite(transformed_min) && std::isfinite(transformed_max) ?
            transformed_max - transformed_min : 0.0;

    const std::vector<std::string> regions = {
        "all", "interior", "boundary", "z_lt_d", "z_eq_d", "z_gt_d",
        "diffuse", "glossy", "fusion_valid", "source_selected",
        "reciprocal", "fallback"
    };
    const json algorithms = job.at("algorithms");
    std::map<std::string, algorithm_accumulators> accumulated;
    for(auto iterator = algorithms.begin(); iterator != algorithms.end(); ++iterator)
    {
        for(const std::string& region: regions)
            accumulated[iterator.key()].regions.emplace(
                region, binocular_accumulator{}
            );
    }

    const uint32_t warmup = job.at("warmup_frames").get<uint32_t>();
    const uint32_t measurement =
        job.at("measurement_frames").get<uint32_t>();
    const bool has_status = job.contains("status_directory") &&
        !job.at("status_directory").get<std::string>().empty();
    const fs::path status_directory = has_status ?
        fs::path(job.at("status_directory").get<std::string>()) : fs::path();
    std::map<std::string, uint64_t> status_counts;

    for(uint32_t measured = 0; measured < measurement; ++measured)
    {
        const uint32_t frame = warmup + measured;
        std::array<std::vector<uint32_t>, 2> statuses;
        if(has_status)
        {
            for(unsigned eye = 0; eye < 2; ++eye)
            {
                statuses[eye] = load_status(
                    status_path(status_directory, eye, frame), width, height
                );
                for(uint32_t value: statuses[eye])
                {
                    if((value & STATUS_ATTEMPTED) != 0u)
                        ++status_counts["attempted"];
                    if((value & STATUS_PROJECTION_VALID) != 0u)
                        ++status_counts["projection_valid"];
                    if((value & STATUS_SURFACE_VALID) != 0u)
                        ++status_counts["surface_valid"];
                    if((value & STATUS_SHIFT_SUCCESS) != 0u)
                        ++status_counts["shift_success"];
                    if((value & STATUS_FUSION_VALID) != 0u)
                        ++status_counts["fusion_valid"];
                    if((value & STATUS_SOURCE_SELECTED) != 0u)
                        ++status_counts["source_selected"];
                    if((value & STATUS_RECIPROCAL) != 0u)
                        ++status_counts["reciprocal"];
                    if((value & STATUS_ATTEMPTED) != 0u &&
                       (value & STATUS_FUSION_VALID) == 0u)
                    {
                        ++status_counts["fallback"];
                    }
                    const uint32_t rejection =
                        value >> STATUS_REJECT_SHIFT;
                    switch(rejection)
                    {
                    case REJECT_NONE:
                        break;
                    case REJECT_PROJECTION:
                        ++status_counts["rejected_projection"];
                        break;
                    case REJECT_SURFACE:
                        ++status_counts["rejected_surface"];
                        break;
                    case REJECT_EMPTY_RESERVOIR:
                        ++status_counts["rejected_empty_reservoir"];
                        break;
                    case REJECT_SHIFT:
                        ++status_counts["rejected_shift"];
                        break;
                    case REJECT_WEIGHT:
                        ++status_counts["rejected_weight"];
                        break;
                    default:
                        fail("Unknown rejection code in " +
                             status_path(
                                 status_directory, eye, frame
                             ).string());
                    }
                }
            }
        }

        for(auto iterator = algorithms.begin();
            iterator != algorithms.end(); ++iterator)
        {
            const std::string name = iterator.key();
            const auto estimate = std::array<image, 2>{
                load_raw(
                    sequence_path(iterator.value(), 0, frame),
                    width, height, true
                ),
                load_raw(
                    sequence_path(iterator.value(), 1, frame),
                    width, height, true
                )
            };
            algorithm_accumulators& algorithm = accumulated[name];

            for(unsigned eye = 0; eye < 2; ++eye)
            {
                std::vector<double> current;
                accumulate_quality(
                    algorithm.eyes[eye], estimate[eye], reference[eye],
                    geometry.directions[eye], scale, transformed_range,
                    current,
                    algorithm.has_previous ?
                        &algorithm.previous_error[eye] : nullptr
                );
                algorithm.previous_error[eye] = std::move(current);
            }
            algorithm.has_previous = true;

            for(unsigned target_eye = 0; target_eye < 2; ++target_eye)
            {
                const unsigned source_eye = 1u - target_eye;
                const auto& direction = geometry.directions[target_eye];
                for(size_t index = 0; index < direction.size(); ++index)
                {
                    const map_record& mapping = direction[index];
                    if((mapping.flags & MAP_VALID) == 0u)
                        continue;
                    const int base_x =
                        int(std::floor(double(mapping.source_x) - 0.5));
                    const int base_y =
                        int(std::floor(double(mapping.source_y) - 0.5));
                    if(base_x < 0 || base_y < 0 ||
                       base_x + 1 >= int(width) ||
                       base_y + 1 >= int(height))
                    {
                        fail(
                            "Geometry cache contains an out-of-bounds "
                            "bilinear footprint"
                        );
                    }
                    const double fraction_x =
                        double(mapping.source_x) - (double(base_x) + 0.5);
                    const double fraction_y =
                        double(mapping.source_y) - (double(base_y) + 0.5);
                    const pixel warped_estimate = bilinear(
                        estimate[source_eye], base_x, base_y,
                        fraction_x, fraction_y
                    );
                    const pixel warped_reference = bilinear(
                        reference[source_eye], base_x, base_y,
                        fraction_x, fraction_y
                    );
                    const pixel& target_estimate =
                        estimate[target_eye].pixels[index];
                    const pixel& target_reference =
                        reference[target_eye].pixels[index];
                    const double target_error =
                        transform_luminance(target_estimate, scale) -
                        transform_luminance(target_reference, scale);
                    const double source_error =
                        transform_luminance(warped_estimate, scale) -
                        transform_luminance(warped_reference, scale);
                    const auto target_linear =
                        linear_error(target_estimate, target_reference);
                    const auto source_linear =
                        linear_error(warped_estimate, warped_reference);
                    const uint32_t status =
                        has_status ? statuses[target_eye][index] : 0u;
                    for(const std::string& region: regions)
                    {
                        if(region_matches(region, mapping.flags, status))
                        {
                            algorithm.regions[region].add(
                                target_error, source_error,
                                target_linear, source_linear
                            );
                        }
                    }
                }
            }
        }
    }

    binocular_accumulator reference_noise;
    for(unsigned target_eye = 0; target_eye < 2; ++target_eye)
    {
        const unsigned source_eye = 1u - target_eye;
        const auto& direction = geometry.directions[target_eye];
        for(size_t index = 0; index < direction.size(); ++index)
        {
            const map_record& mapping = direction[index];
            if((mapping.flags & MAP_VALID) == 0u)
                continue;
            const int base_x =
                int(std::floor(double(mapping.source_x) - 0.5));
            const int base_y =
                int(std::floor(double(mapping.source_y) - 0.5));
            if(base_x < 0 || base_y < 0 ||
               base_x + 1 >= int(width) ||
               base_y + 1 >= int(height))
            {
                fail(
                    "Geometry cache contains an out-of-bounds "
                    "bilinear footprint"
                );
            }
            const double fraction_x =
                double(mapping.source_x) - (double(base_x) + 0.5);
            const double fraction_y =
                double(mapping.source_y) - (double(base_y) + 0.5);
            const pixel source0 = bilinear(
                split0[source_eye], base_x, base_y, fraction_x, fraction_y
            );
            const pixel source1 = bilinear(
                split1[source_eye], base_x, base_y, fraction_x, fraction_y
            );
            const pixel& target0 = split0[target_eye].pixels[index];
            const pixel& target1 = split1[target_eye].pixels[index];
            const double target_half =
                0.5 * (
                    transform_luminance(target0, scale) -
                    transform_luminance(target1, scale)
                );
            const double source_half =
                0.5 * (
                    transform_luminance(source0, scale) -
                    transform_luminance(source1, scale)
                );
            std::array<double, 3> target_linear{};
            std::array<double, 3> source_linear{};
            for(unsigned channel = 0; channel < 3; ++channel)
            {
                target_linear[channel] =
                    0.5 * (target0.c[channel] - target1.c[channel]);
                source_linear[channel] =
                    0.5 * (source0.c[channel] - source1.c[channel]);
            }
            reference_noise.add(
                target_half, source_half, target_linear, source_linear
            );
        }
    }

    json output = {
        {"schema", "tauray.stereo-v21-experiment.metrics.v1"},
        {"scene", job.value("scene", "")},
        {"width", width},
        {"height", height},
        {"warmup_frames", warmup},
        {"measurement_frames", measurement},
        {"asinh_scale", scale},
        {"asinh_reference_range", transformed_range},
        {"geometry_counts", geometry_counts(geometry)},
        {"status_counts", status_counts},
        {"reference_noise", reference_noise.finish()}
    };
    for(auto& [name, algorithm]: accumulated)
    {
        json result;
        for(const auto& [region, values]: algorithm.regions)
            result["regions"][region] = values.finish();
        result["per_eye"]["left"] =
            algorithm.eyes[0].finish(transformed_range);
        result["per_eye"]["right"] =
            algorithm.eyes[1].finish(transformed_range);
        output["algorithms"][name] = std::move(result);
    }
    if(output["algorithms"].contains("C"))
    {
        for(const std::string& baseline: {"A", "B"})
        {
            if(!output["algorithms"].contains(baseline))
                continue;
            for(const std::string& region: regions)
            {
                const json& c =
                    output["algorithms"]["C"]["regions"][region];
                const json& b =
                    output["algorithms"][baseline]["regions"][region];
                json ratios;
                for(const std::string& metric: {
                    "bce_asinh", "nbi_asinh", "bce_linear_rgb",
                    "nbi_linear_rgb"
                }){
                    if(c[metric].is_number() && b[metric].is_number() &&
                       b[metric].get<double>() > 0.0)
                    {
                        ratios[metric] =
                            c[metric].get<double>() / b[metric].get<double>();
                    }
                    else ratios[metric] = nullptr;
                }
                output["contrasts"]["C/" + baseline][region] =
                    std::move(ratios);
            }
        }
    }
    return output;
}

bool almost_equal(double a, double b, double tolerance = 1e-12)
{
    return std::abs(a - b) <= tolerance;
}

void require_test(bool condition, const char* message)
{
    if(!condition)
        fail(std::string("self-test failed: ") + message);
}

void run_self_test()
{
    auto evaluate = [](const std::vector<double>& x, const std::vector<double>& y) {
        binocular_accumulator values;
        for(size_t index = 0; index < x.size(); ++index)
        {
            values.add(
                x[index], y[index],
                {x[index], 0.0, 0.0},
                {y[index], 0.0, 0.0}
            );
        }
        return values.finish();
    };
    const std::vector<double> x = {1.0, -1.0, 1.0, -1.0};
    json same = evaluate(x, x);
    require_test(almost_equal(same["nbi_asinh"], 0.0), "same-error NBI");
    require_test(almost_equal(same["rho_asinh"], 1.0), "same-error rho");
    const std::vector<double> orthogonal = {1.0, 1.0, -1.0, -1.0};
    json independent = evaluate(x, orthogonal);
    require_test(
        almost_equal(independent["nbi_asinh"], 1.0),
        "orthogonal-error NBI"
    );
    require_test(
        almost_equal(independent["rho_asinh"], 0.0),
        "orthogonal-error rho"
    );
    std::vector<double> negative(x.size());
    std::transform(x.begin(), x.end(), negative.begin(), [](double v) {
        return -v;
    });
    json opposite = evaluate(x, negative);
    require_test(
        almost_equal(opposite["nbi_asinh"], 2.0),
        "anti-correlated NBI"
    );
    require_test(
        almost_equal(opposite["rho_asinh"], -1.0),
        "anti-correlated rho"
    );

    pixel encoded{{65535.0f, 1.0f, 2.0f, 3.0f}};
    const auto key = decode_surface_key(encoded);
    require_test(bool(key), "surface-key decode");
    require_test(
        (*key)[0] == 0x0001ffffu && (*key)[1] == 0x00030002u,
        "surface-key reconstruction"
    );
    require_test(
        !same_key(*key, std::array<uint32_t, 2>{0x0001ffffu, 7u}),
        "surface-key mismatch rejection"
    );
    pixel invalid_key{{65535.5f, 1.0f, 2.0f, 3.0f}};
    require_test(
        !decode_surface_key(invalid_key),
        "non-integral surface-key rejection"
    );

    image sample;
    sample.width = sample.height = 2;
    sample.pixels = {
        pixel{{0,0,0,0}}, pixel{{2,0,0,0}},
        pixel{{4,0,0,0}}, pixel{{6,0,0,0}}
    };
    require_test(
        almost_equal(bilinear(sample, 0, 0, 0.5, 0.5).c[0], 3.0),
        "bilinear interpolation"
    );

    camera_data camera;
    camera.projection = glm::dmat4(1.0);
    camera.view = glm::dmat4(1.0);
    camera.projection_inverse = glm::dmat4(1.0);
    camera.view_inverse = glm::dmat4(1.0);
    const auto projected = project_world(camera, {0.0, 0.0, 0.5}, 100, 80);
    require_test(bool(projected), "identity projection");
    const glm::dvec3 reconstructed = unproject_pixel(
        camera, projected->x, projected->y, projected->z, 100, 80
    );
    require_test(
        glm::length(reconstructed - glm::dvec3(0.0, 0.0, 0.5)) < 1e-12,
        "projection round-trip"
    );
    require_test(
        !project_world(camera, {2.0, 0.0, 0.5}, 100, 80),
        "out-of-view projection rejection"
    );

    json column_major = json::array();
    for(unsigned value = 0; value < 16; ++value)
        column_major.push_back(value);
    const glm::dmat4 parsed = parse_matrix(column_major);
    require_test(
        parsed[2][1] == 9.0 && parsed[3][2] == 14.0,
        "column-major camera matrix parsing"
    );

    const fs::path temporary = fs::temp_directory_path() / (
        "tauray-stereo-v21-metrics-self-test-" +
        std::to_string(
            std::chrono::high_resolution_clock::now()
                .time_since_epoch().count()
        )
    );
    fs::create_directories(temporary);
    const fs::path valid_raw = temporary / "valid.raw";
    const fs::path short_raw = temporary / "short.raw";
    const fs::path nonfinite_raw = temporary / "nonfinite.raw";
    std::array<pixel, 4> raw_pixels{};
    {
        std::ofstream output(valid_raw, std::ios::out | std::ios::binary);
        output.write(
            reinterpret_cast<const char*>(raw_pixels.data()),
            std::streamsize(sizeof(raw_pixels))
        );
    }
    require_test(
        load_raw(valid_raw, 2, 2, true).pixels.size() == 4,
        "finite RAW loading"
    );
    {
        std::ofstream output(short_raw, std::ios::out | std::ios::binary);
        output.write(
            reinterpret_cast<const char*>(raw_pixels.data()),
            std::streamsize(sizeof(raw_pixels) - sizeof(pixel))
        );
    }
    bool rejected_short_raw = false;
    try
    {
        (void)load_raw(short_raw, 2, 2, true);
    }
    catch(const std::runtime_error&)
    {
        rejected_short_raw = true;
    }
    require_test(rejected_short_raw, "short RAW rejection");
    raw_pixels[1].c[2] = std::numeric_limits<float>::quiet_NaN();
    {
        std::ofstream output(
            nonfinite_raw, std::ios::out | std::ios::binary
        );
        output.write(
            reinterpret_cast<const char*>(raw_pixels.data()),
            std::streamsize(sizeof(raw_pixels))
        );
    }
    bool rejected_nonfinite_raw = false;
    try
    {
        (void)load_raw(nonfinite_raw, 2, 2, true);
    }
    catch(const std::runtime_error&)
    {
        rejected_nonfinite_raw = true;
    }
    require_test(rejected_nonfinite_raw, "non-finite RAW rejection");
    std::error_code cleanup_error;
    fs::remove_all(temporary, cleanup_error);
}

void print_usage()
{
    std::cerr
        << "Usage:\n"
        << "  stereo-v21-metrics geometry <job.json> <geometry.bin>\n"
        << "  stereo-v21-metrics analyze <job.json> <metrics.json>\n"
        << "  stereo-v21-metrics self-test\n";
}

}

int main(int argc, char** argv)
{
    try
    {
        if(argc == 2 && std::string(argv[1]) == "self-test")
        {
            run_self_test();
            std::cout << "Stereo v2.1 metrics self-test passed\n";
            return 0;
        }
        if(argc != 4)
        {
            print_usage();
            return 2;
        }
        const std::string command = argv[1];
        const fs::path job_path = argv[2];
        const fs::path output_path = argv[3];
        const json job = read_json(job_path);
        if(command == "geometry")
        {
            save_geometry(output_path, build_geometry(job));
        }
        else if(command == "analyze")
        {
            write_json(output_path, analyze(job));
        }
        else
        {
            print_usage();
            return 2;
        }
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << "stereo-v21-metrics failed: " << error.what() << '\n';
        return 1;
    }
}
