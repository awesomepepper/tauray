#include "stereo_oidn_capture_stage.hh"

#include "camera.hh"
#include "json.hpp"
#include "log.hh"
#include "misc.hh"
#include "shader_source.hh"
#include "tinyexr.h"
#include "transformable.hh"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifndef TAURAY_CAPTURE_GIT_COMMIT
#define TAURAY_CAPTURE_GIT_COMMIT "unknown"
#endif
#ifndef TAURAY_CAPTURE_GIT_DIRTY
#define TAURAY_CAPTURE_GIT_DIRTY 1
#endif

namespace
{
using namespace tr;
using namespace tr::stereo_oidn_capture_file;

struct capture_push_constants
{
    pivec2 size;
};

static_assert(sizeof(capture_push_constants) <= 128);

void store_u32_le(uint8_t* destination, uint32_t value)
{
    destination[0] = uint8_t(value & 0xffu);
    destination[1] = uint8_t((value >> 8u) & 0xffu);
    destination[2] = uint8_t((value >> 16u) & 0xffu);
    destination[3] = uint8_t((value >> 24u) & 0xffu);
}

nlohmann::json matrix_to_json(const mat4& matrix)
{
    return {
        matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
        matrix[1][0], matrix[1][1], matrix[1][2], matrix[1][3],
        matrix[2][0], matrix[2][1], matrix[2][2], matrix[2][3],
        matrix[3][0], matrix[3][1], matrix[3][2], matrix[3][3]
    };
}

nlohmann::json vector_to_json(const vec3& value)
{
    return {value.x, value.y, value.z};
}

nlohmann::json vector_to_json(const vec2& value)
{
    return {value.x, value.y};
}

void require_target(
    const render_target& target,
    const char* name,
    vk::Format format
){
    if(!target)
        throw std::runtime_error(
            std::string("Stereo OIDN capture requires ") + name
        );
    if(target.layer_count != EYE_COUNT)
        throw std::runtime_error(
            std::string("Stereo OIDN capture requires two layers for ") + name
        );
    if(target.format != format)
        throw std::runtime_error(
            std::string("Stereo OIDN capture received an unexpected format for ") +
            name
        );
}

[[noreturn]] void manifest_contract_error(const std::string& detail)
{
    throw std::runtime_error(
        "Invalid Stereo OIDN capture manifest: " + detail
    );
}

const nlohmann::json& require_member(
    const nlohmann::json& object,
    const char* name,
    const std::string& path
){
    if(!object.is_object())
        manifest_contract_error(path + " must be an object");
    if(!object.contains(name))
        manifest_contract_error(path + "." + name + " is required");
    return object.at(name);
}

void require_exact_string(
    const nlohmann::json& value,
    const std::string& expected,
    const std::string& path
){
    if(!value.is_string() || value.get<std::string>() != expected)
        manifest_contract_error(
            path + " must equal \"" + expected + "\""
        );
}

void require_nonempty_string(
    const nlohmann::json& value,
    const std::string& path
){
    if(!value.is_string() || value.get<std::string>().empty())
        manifest_contract_error(path + " must be a non-empty string");
}

void require_bool(const nlohmann::json& value, const std::string& path)
{
    if(!value.is_boolean())
        manifest_contract_error(path + " must be a boolean");
}

bool is_nonnegative_integer(const nlohmann::json& value)
{
    if(value.is_number_unsigned()) return true;
    return value.is_number_integer() && value.get<int64_t>() >= 0;
}

void require_nonnegative_integer(
    const nlohmann::json& value,
    const std::string& path
){
    if(!is_nonnegative_integer(value))
        manifest_contract_error(path + " must be a non-negative integer");
}

void require_positive_integer(
    const nlohmann::json& value,
    const std::string& path
){
    require_nonnegative_integer(value, path);
    const bool positive = value.is_number_unsigned() ?
        value.get<uint64_t>() > 0 : value.get<int64_t>() > 0;
    if(!positive)
        manifest_contract_error(path + " must be positive");
}

void require_finite_number(
    const nlohmann::json& value,
    const std::string& path,
    bool nonnegative = false
){
    if(!value.is_number())
        manifest_contract_error(path + " must be a number");
    const double number = value.get<double>();
    if(!std::isfinite(number) || (nonnegative && number < 0.0))
        manifest_contract_error(
            path + (nonnegative ?
                " must be a finite non-negative number" :
                " must be a finite number")
        );
}

void require_numeric_array(
    const nlohmann::json& value,
    size_t expected_size,
    const std::string& path
){
    if(!value.is_array() || value.size() != expected_size)
        manifest_contract_error(
            path + " must contain exactly " +
            std::to_string(expected_size) + " values"
        );
    for(size_t i = 0; i < value.size(); ++i)
        require_finite_number(value[i], path + "[" + std::to_string(i) + "]");
}

}

namespace tr
{

namespace stereo_oidn_capture_file
{

std::filesystem::path aov_relative_path(
    uint32_t eye,
    aov feature,
    uint32_t frame
){
    if(eye >= EYE_COUNT || uint32_t(feature) >= AOV_COUNT)
        throw std::out_of_range("Stereo OIDN AOV path index is out of range");

    std::ostringstream number;
    number << std::setfill('0') << std::setw(6) << frame;
    const char* extension = feature == SURFACE_KEY ? ".u32" : ".exr";
    return std::filesystem::path(EYE_NAMES[eye]) / AOV_NAMES[feature] /
        (std::string(AOV_NAMES[feature]) + "_" + number.str() + extension);
}

std::array<uint8_t, SURFACE_KEY_HEADER_BYTES> make_surface_key_header(
    uint32_t width,
    uint32_t height,
    uint32_t frame,
    uint32_t eye
){
    std::array<uint8_t, SURFACE_KEY_HEADER_BYTES> result{};
    const char magic[8] = {'T', 'R', 'S', 'K', 'E', 'Y', '1', '\0'};
    std::memcpy(result.data(), magic, sizeof(magic));
    store_u32_le(result.data() + 8, 1); // format version
    store_u32_le(result.data() + 12, uint32_t(SURFACE_KEY_HEADER_BYTES));
    store_u32_le(result.data() + 16, width);
    store_u32_le(result.data() + 20, height);
    store_u32_le(result.data() + 24, 2); // channel count
    store_u32_le(result.data() + 28, 1); // scalar type: uint32
    store_u32_le(result.data() + 32, frame);
    store_u32_le(result.data() + 36, eye);
    std::memcpy(result.data() + 48, "instance_id", 11);
    std::memcpy(result.data() + 64, "primitive_id", 12);
    std::memcpy(result.data() + 80, "little_endian", 13);
    return result;
}

void validate_manifest_contract(const nlohmann::json& manifest)
{
    require_exact_string(
        require_member(manifest, "schema", "manifest"),
        MANIFEST_SCHEMA,
        "manifest.schema"
    );
    require_nonempty_string(
        require_member(manifest, "git_commit", "manifest"),
        "manifest.git_commit"
    );
    require_bool(
        require_member(manifest, "git_dirty_at_configure", "manifest"),
        "manifest.git_dirty_at_configure"
    );

    const nlohmann::json& renderer =
        require_member(manifest, "renderer", "manifest");
    require_exact_string(
        require_member(renderer, "name", "manifest.renderer"),
        "stereo-restir-v2.1",
        "manifest.renderer.name"
    );
    require_positive_integer(
        require_member(renderer, "width", "manifest.renderer"),
        "manifest.renderer.width"
    );
    require_positive_integer(
        require_member(renderer, "height", "manifest.renderer"),
        "manifest.renderer.height"
    );
    require_positive_integer(
        require_member(renderer, "samples_per_pixel", "manifest.renderer"),
        "manifest.renderer.samples_per_pixel"
    );
    require_nonnegative_integer(
        require_member(renderer, "global_seed", "manifest.renderer"),
        "manifest.renderer.global_seed"
    );
    require_bool(
        require_member(renderer, "stereo_reuse", "manifest.renderer"),
        "manifest.renderer.stereo_reuse"
    );
    const nlohmann::json& recentering = require_member(
        renderer, "recentering_distance", "manifest.renderer"
    );
    if(recentering.is_string())
        require_exact_string(
            recentering, "infinity", "manifest.renderer.recentering_distance"
        );
    else
        require_finite_number(
            recentering, "manifest.renderer.recentering_distance", true
        );
    require_bool(
        require_member(
            renderer, "wskp_enabled_after_capture", "manifest.renderer"
        ),
        "manifest.renderer.wskp_enabled_after_capture"
    );
    require_bool(
        require_member(
            renderer, "taa_enabled_after_capture", "manifest.renderer"
        ),
        "manifest.renderer.taa_enabled_after_capture"
    );

    const nlohmann::json& restir =
        require_member(renderer, "restir", "manifest.renderer");
    require_nonempty_string(
        require_member(restir, "shift_mapping", "manifest.renderer.restir"),
        "manifest.renderer.restir.shift_mapping"
    );
    for(const char* field: {
        "max_bounces", "canonical_samples", "spatial_samples", "native_passes"
    })
        require_nonnegative_integer(
            require_member(restir, field, "manifest.renderer.restir"),
            std::string("manifest.renderer.restir.") + field
        );
    require_bool(
        require_member(restir, "temporal_reuse", "manifest.renderer.restir"),
        "manifest.renderer.restir.temporal_reuse"
    );

    const nlohmann::json& capture =
        require_member(manifest, "capture", "manifest");
    require_exact_string(
        require_member(capture, "pipeline_position", "manifest.capture"),
        "after_stereo_reuse_before_wskp_tonemap",
        "manifest.capture.pipeline_position"
    );
    const nlohmann::json& eyes =
        require_member(capture, "eyes", "manifest.capture");
    if(!eyes.is_array() || eyes.size() != EYE_COUNT)
        manifest_contract_error(
            "manifest.capture.eyes must contain exactly two eyes"
        );
    for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
        require_exact_string(
            eyes[eye], EYE_NAMES[eye],
            "manifest.capture.eyes[" + std::to_string(eye) + "]"
        );

    const nlohmann::json& selected =
        require_member(capture, "selected_frames", "manifest.capture");
    if(!selected.is_array())
        manifest_contract_error("manifest.capture.selected_frames must be an array");
    for(size_t i = 0; i < selected.size(); ++i)
        require_nonnegative_integer(
            selected[i],
            "manifest.capture.selected_frames[" + std::to_string(i) + "]"
        );
    require_bool(
        require_member(
            capture, "empty_selection_means_all_displayed_frames",
            "manifest.capture"
        ),
        "manifest.capture.empty_selection_means_all_displayed_frames"
    );

    const nlohmann::json& aovs =
        require_member(capture, "aovs", "manifest.capture");
    if(!aovs.is_array() || aovs.size() != AOV_COUNT)
        manifest_contract_error(
            "manifest.capture.aovs must contain exactly eight AOVs"
        );
    for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
    {
        const std::string base =
            "manifest.capture.aovs[" + std::to_string(feature) + "]";
        require_exact_string(
            require_member(aovs[feature], "name", base),
            AOV_NAMES[feature], base + ".name"
        );
        const nlohmann::json& channels =
            require_member(aovs[feature], "channels", base);
        require_positive_integer(channels, base + ".channels");
        if(channels.get<uint32_t>() != AOV_CHANNELS[feature])
            manifest_contract_error(base + ".channels is inconsistent");
        require_exact_string(
            require_member(aovs[feature], "storage", base),
            feature == SURFACE_KEY ?
                "raw_u32_little_endian" : "lossless_fp32_exr",
            base + ".storage"
        );
        require_exact_string(
            require_member(aovs[feature], "source_format", base),
            AOV_SOURCE_FORMATS[feature], base + ".source_format"
        );
    }

    const nlohmann::json& conventions = require_member(
        capture, "geometry_and_encoding", "manifest.capture"
    );
    require_exact_string(
        require_member(conventions, "matrix_layout", "manifest.capture.geometry_and_encoding"),
        "glm_column_major_flattened",
        "manifest.capture.geometry_and_encoding.matrix_layout"
    );
    require_exact_string(
        require_member(conventions, "clip_space", "manifest.capture.geometry_and_encoding"),
        "vulkan_ndc_xy_minus1_1_z_0_1",
        "manifest.capture.geometry_and_encoding.clip_space"
    );
    require_exact_string(
        require_member(conventions, "normal_space", "manifest.capture.geometry_and_encoding"),
        "world",
        "manifest.capture.geometry_and_encoding.normal_space"
    );
    const nlohmann::json& material_channels = require_member(
        conventions, "material_channels", "manifest.capture.geometry_and_encoding"
    );
    const std::array<const char*, 4> expected_material = {
        "metallic", "roughness", "ior_ratio_times_0.25", "transmittance"
    };
    if(!material_channels.is_array() || material_channels.size() != expected_material.size())
        manifest_contract_error(
            "manifest.capture.geometry_and_encoding.material_channels must contain four labels"
        );
    for(size_t channel = 0; channel < expected_material.size(); ++channel)
        require_exact_string(
            material_channels[channel], expected_material[channel],
            "manifest.capture.geometry_and_encoding.material_channels[" +
                std::to_string(channel) + "]"
        );
    require_exact_string(
        require_member(
            conventions, "confidence_semantic",
            "manifest.capture.geometry_and_encoding"
        ),
        "fused_total_on_valid_fusion_else_native",
        "manifest.capture.geometry_and_encoding.confidence_semantic"
    );

    const nlohmann::json& surface_header = require_member(
        capture, "surface_key_header", "manifest.capture"
    );
    const nlohmann::json& header_bytes = require_member(
        surface_header, "bytes", "manifest.capture.surface_key_header"
    );
    require_positive_integer(
        header_bytes, "manifest.capture.surface_key_header.bytes"
    );
    if(header_bytes.get<size_t>() != SURFACE_KEY_HEADER_BYTES)
        manifest_contract_error(
            "manifest.capture.surface_key_header.bytes is inconsistent"
        );
    require_exact_string(
        require_member(
            surface_header, "magic", "manifest.capture.surface_key_header"
        ),
        "TRSKEY1", "manifest.capture.surface_key_header.magic"
    );
    const nlohmann::json& header_version = require_member(
        surface_header, "version", "manifest.capture.surface_key_header"
    );
    require_positive_integer(
        header_version, "manifest.capture.surface_key_header.version"
    );
    if(header_version.get<uint32_t>() != 1)
        manifest_contract_error(
            "manifest.capture.surface_key_header.version must equal 1"
        );
    const nlohmann::json& header_channels = require_member(
        surface_header, "channels", "manifest.capture.surface_key_header"
    );
    if(!header_channels.is_array() || header_channels.size() != 2)
        manifest_contract_error(
            "manifest.capture.surface_key_header.channels must contain two labels"
        );
    require_exact_string(
        header_channels[0], "instance_id",
        "manifest.capture.surface_key_header.channels[0]"
    );
    require_exact_string(
        header_channels[1], "primitive_id",
        "manifest.capture.surface_key_header.channels[1]"
    );
    require_exact_string(
        require_member(
            surface_header, "scalar_type",
            "manifest.capture.surface_key_header"
        ),
        "uint32", "manifest.capture.surface_key_header.scalar_type"
    );
    require_exact_string(
        require_member(
            surface_header, "byte_order",
            "manifest.capture.surface_key_header"
        ),
        "little_endian", "manifest.capture.surface_key_header.byte_order"
    );

    const nlohmann::json& center =
        require_member(manifest, "center_job", "manifest");
    const nlohmann::json& center_requested =
        require_member(center, "requested", "manifest.center_job");
    require_bool(center_requested, "manifest.center_job.requested");
    require_exact_string(
        require_member(center, "state", "manifest.center_job"),
        center_requested.get<bool>() ?
            "reserved_not_rendered" : "not_requested",
        "manifest.center_job.state"
    );
    const nlohmann::json& runtime_camera = require_member(
        center, "runtime_camera_created", "manifest.center_job"
    );
    require_bool(runtime_camera, "manifest.center_job.runtime_camera_created");
    if(runtime_camera.get<bool>())
        manifest_contract_error(
            "manifest.center_job.runtime_camera_created must be false"
        );

    if(manifest.contains("camera_sequence"))
    {
        const nlohmann::json& sequence = manifest["camera_sequence"];
        if(!sequence.is_object())
            manifest_contract_error("manifest.camera_sequence must be an object");
        require_exact_string(
            require_member(sequence, "schema", "manifest.camera_sequence"),
            "tauray.stereo-camera-replay.v1",
            "manifest.camera_sequence.schema"
        );
        for(const char* field: {"source_path", "rig_id", "trajectory_id"})
            require_nonempty_string(
                require_member(sequence, field, "manifest.camera_sequence"),
                std::string("manifest.camera_sequence.") + field
            );
        require_exact_string(
            require_member(sequence, "render_mode", "manifest.camera_sequence"),
            "stereo",
            "manifest.camera_sequence.render_mode"
        );
        const nlohmann::json& selected_frame = require_member(
            sequence, "selected_frame", "manifest.camera_sequence"
        );
        if(!selected_frame.is_null())
            require_nonnegative_integer(
                selected_frame, "manifest.camera_sequence.selected_frame"
            );
        const nlohmann::json& frame_ids = require_member(
            sequence, "frame_ids", "manifest.camera_sequence"
        );
        const nlohmann::json& scene_times = require_member(
            sequence, "scene_time_seconds", "manifest.camera_sequence"
        );
        if(!frame_ids.is_array() || frame_ids.empty() ||
           !scene_times.is_array() || scene_times.size() != frame_ids.size())
            manifest_contract_error(
                "manifest.camera_sequence frame_ids/scene_time_seconds sizes "
                "are inconsistent"
            );
        for(size_t index = 0; index < frame_ids.size(); ++index)
        {
            require_nonempty_string(
                frame_ids[index],
                "manifest.camera_sequence.frame_ids[" +
                    std::to_string(index) + "]"
            );
            if(!scene_times[index].is_null())
                require_finite_number(
                    scene_times[index],
                    "manifest.camera_sequence.scene_time_seconds[" +
                        std::to_string(index) + "]",
                    true
                );
        }
    }

    const nlohmann::json& frames =
        require_member(manifest, "frames", "manifest");
    if(!frames.is_array())
        manifest_contract_error("manifest.frames must be an array");
    for(size_t frame_index = 0; frame_index < frames.size(); ++frame_index)
    {
        const nlohmann::json& frame = frames[frame_index];
        const std::string frame_path =
            "manifest.frames[" + std::to_string(frame_index) + "]";
        const nlohmann::json& frame_number_json =
            require_member(frame, "frame", frame_path);
        require_nonnegative_integer(frame_number_json, frame_path + ".frame");
        const uint32_t frame_number = frame_number_json.get<uint32_t>();
        require_finite_number(
            require_member(frame, "ipd", frame_path), frame_path + ".ipd", true
        );
        if(manifest.contains("camera_sequence"))
        {
            const nlohmann::json& source_index_json = require_member(
                frame, "camera_sequence_index", frame_path
            );
            require_nonnegative_integer(
                source_index_json,
                frame_path + ".camera_sequence_index"
            );
            const nlohmann::json& source_id = require_member(
                frame, "camera_sequence_id", frame_path
            );
            require_nonempty_string(
                source_id,
                frame_path + ".camera_sequence_id"
            );
            const nlohmann::json& sequence = manifest["camera_sequence"];
            const size_t source_index = source_index_json.get<size_t>();
            const nlohmann::json& frame_ids = sequence["frame_ids"];
            if(source_index >= frame_ids.size() ||
               source_id.get<std::string>() !=
                    frame_ids[source_index].get<std::string>())
                manifest_contract_error(
                    frame_path + " camera sequence index/ID does not match"
                );
            if(!sequence["selected_frame"].is_null() &&
               source_index != sequence["selected_frame"].get<size_t>())
                manifest_contract_error(
                    frame_path + " does not use the selected camera sequence frame"
                );
        }

        const nlohmann::json& cameras =
            require_member(frame, "cameras", frame_path);
        const nlohmann::json& files = require_member(frame, "files", frame_path);
        for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
        {
            const std::string camera_path =
                frame_path + ".cameras." + EYE_NAMES[eye];
            const nlohmann::json& camera =
                require_member(cameras, EYE_NAMES[eye], frame_path + ".cameras");
            for(const char* matrix: {
                "projection", "inverse_projection", "view", "inverse_view",
                "view_projection"
            })
                require_numeric_array(
                    require_member(camera, matrix, camera_path),
                    16, camera_path + "." + matrix
                );
            require_numeric_array(
                require_member(camera, "origin", camera_path),
                3, camera_path + ".origin"
            );
            require_numeric_array(
                require_member(camera, "jitter", camera_path),
                2, camera_path + ".jitter"
            );

            const std::string files_path =
                frame_path + ".files." + EYE_NAMES[eye];
            const nlohmann::json& eye_files =
                require_member(files, EYE_NAMES[eye], frame_path + ".files");
            for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
                require_exact_string(
                    require_member(
                        eye_files, AOV_NAMES[feature], files_path
                    ),
                    aov_relative_path(eye, aov(feature), frame_number)
                        .generic_string(),
                    files_path + "." + AOV_NAMES[feature]
                );
        }
    }
}

}

stereo_oidn_capture_stage::stereo_oidn_capture_stage(
    device& dev,
    const gbuffer_target& features,
    const options& opt
): single_device_stage(dev),
   opt(opt),
   size(features.get_size()),
   pixel_count(size_t(size.x) * size_t(size.y)),
   byte_count(
       size_t(stereo_oidn_capture_file::EYE_COUNT) *
       stereo_oidn_capture_file::WORDS_PER_PIXEL * pixel_count *
       sizeof(uint32_t)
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
    using namespace stereo_oidn_capture_file;

    if(this->opt.output_directory.empty())
        throw std::runtime_error(
            "Stereo OIDN capture requires a non-empty output directory"
        );
    if(size.x <= 0 || size.y <= 0)
        throw std::runtime_error("Stereo OIDN capture received an empty image");

    require_target(
        features.color, "beauty", vk::Format::eR16G16B16A16Sfloat
    );
    require_target(
        features.albedo, "albedo", vk::Format::eR16G16B16A16Sfloat
    );
    require_target(
        features.normal, "shading normal", vk::Format::eR16G16Snorm
    );
    require_target(
        features.flat_normal, "flat normal", vk::Format::eR16G16Snorm
    );
    require_target(features.depth, "depth", vk::Format::eD32Sfloat);
    require_target(
        features.material, "material", vk::Format::eR8G8B8A8Unorm
    );
    require_target(
        features.surface_key, "surface key", vk::Format::eR32G32Uint
    );
    require_target(
        features.confidence, "confidence", vk::Format::eR16Sfloat
    );

    TR_LOG(
        "Initializing two-eye Stereo OIDN capture: ", size.x, "x", size.y,
        ", bytes/slot=", byte_count,
        ", output=", this->opt.output_directory.string()
    );

    for(const char* eye: EYE_NAMES)
    for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
        std::filesystem::create_directories(
            this->opt.output_directory / eye / AOV_NAMES[feature]
        );
    if(this->opt.capture_center)
        std::filesystem::create_directories(
            this->opt.output_directory / "center"
        );

    shader_source source("shader/stereo_oidn_capture.comp");
    descriptors.add(source);
    pipeline.init(source, {&descriptors});

    for(uint32_t frame_index = 0;
        frame_index < MAX_FRAMES_IN_FLIGHT;
        ++frame_index)
    {
        slots[frame_index].buffer = create_download_buffer(dev, byte_count);

        vk::CommandBuffer cb = begin_compute();
        auto storage_image = [&](const char* name, const render_target& target){
            descriptors.set_image(dev.id, name, {{
                {}, target.view, vk::ImageLayout::eGeneral
            }});
        };
        storage_image("in_beauty", features.color);
        storage_image("in_albedo", features.albedo);
        storage_image("in_normal", features.normal);
        storage_image("in_flat_normal", features.flat_normal);
        descriptors.set_image(dev.id, "in_depth", {{
            nearest_sampler.get_sampler(dev.id), features.depth.view,
            features.depth.layout
        }});
        storage_image("in_material", features.material);
        storage_image("in_surface_key", features.surface_key);
        storage_image("in_confidence", features.confidence);
        descriptors.set_buffer(dev.id, "capture", {{
            *slots[frame_index].buffer, 0, VK_WHOLE_SIZE
        }});

        pipeline.bind(cb);
        pipeline.push_descriptors(cb, descriptors, 0);
        pipeline.push_constants(cb, capture_push_constants{size});
        cb.dispatch(
            (uint32_t(size.x) + 15u) / 16u,
            (uint32_t(size.y) + 15u) / 16u,
            EYE_COUNT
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

    write_manifest();
}

stereo_oidn_capture_stage::~stereo_oidn_capture_stage()
{
    try
    {
        dev->logical.waitIdle();
        for(uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) consume(i);
        write_manifest();
    }
    catch(const std::exception& error)
    {
        TR_ERR("Unable to finish Stereo OIDN capture: ", error.what());
    }
}

void stereo_oidn_capture_stage::set_scene(scene* s)
{
    if(!s)
        throw std::runtime_error("Stereo OIDN capture received a null scene");
    capture_scene = s;
    if(get_sorted_cameras(*capture_scene).size() !=
       stereo_oidn_capture_file::EYE_COUNT)
    {
        throw std::runtime_error(
            "Stereo OIDN capture requires exactly two enabled cameras"
        );
    }
    write_manifest();
}

stereo_oidn_capture_stage::frame_snapshot
stereo_oidn_capture_stage::snapshot_cameras() const
{
    using namespace stereo_oidn_capture_file;
    if(!capture_scene)
        throw std::runtime_error(
            "Stereo OIDN capture cannot snapshot cameras before set_scene"
        );

    const std::vector<entity> camera_entities =
        get_sorted_cameras(*capture_scene);
    if(camera_entities.size() != EYE_COUNT)
        throw std::runtime_error(
            "Stereo OIDN capture camera count changed during rendering"
        );

    frame_snapshot result;
    for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
    {
        const camera* eye_camera =
            capture_scene->get<camera>(camera_entities[eye]);
        const transformable* eye_transform =
            capture_scene->get<transformable>(camera_entities[eye]);
        if(!eye_camera || !eye_transform)
            throw std::runtime_error(
                "Stereo OIDN capture camera components disappeared"
            );

        camera_snapshot& output = result.eyes[eye];
        output.projection = eye_camera->get_projection_matrix();
        output.inverse_projection = inverse(output.projection);
        output.inverse_view = eye_transform->get_global_transform();
        output.view = inverse(output.inverse_view);
        output.view_projection = output.projection * output.view;
        output.origin = eye_transform->get_global_position();
        output.jitter = eye_camera->get_jitter();
    }
    result.ipd = length(result.eyes[1].origin - result.eyes[0].origin);
    return result;
}

void stereo_oidn_capture_stage::update(uint32_t frame_index)
{
    consume(frame_index);

    slot& current = slots[frame_index];
    current.frame_number = dev->ctx->get_displayed_frame_counter();
    current.pending = dev->ctx->get_displaying() &&
        (opt.selected_frames.empty() ||
         opt.selected_frames.count(current.frame_number) != 0);
    if(current.pending)
        current.cameras = snapshot_cameras();
}

void stereo_oidn_capture_stage::save_exr(
    const std::filesystem::path& path,
    const uint32_t* words,
    unsigned channels
) const {
    std::vector<float> pixels(pixel_count * channels);
    for(size_t i = 0; i < pixels.size(); ++i)
        std::memcpy(&pixels[i], &words[i], sizeof(float));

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
            "Unable to write Stereo OIDN capture " + path.string() +
            ": " + detail
        );
    }
}

void stereo_oidn_capture_stage::save_surface_keys(
    const std::filesystem::path& path,
    const uint32_t* words,
    uint32_t frame,
    uint32_t eye
) const {
    using namespace stereo_oidn_capture_file;
    const auto header = make_surface_key_header(
        uint32_t(size.x), uint32_t(size.y), frame, eye
    );
    std::vector<uint8_t> payload(pixel_count * 2 * sizeof(uint32_t));
    for(size_t i = 0; i < pixel_count * 2; ++i)
        store_u32_le(payload.data() + i * sizeof(uint32_t), words[i]);

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if(!output)
        throw std::runtime_error(
            "Unable to open Stereo OIDN surface-key capture " + path.string()
        );
    output.write(
        reinterpret_cast<const char*>(header.data()),
        std::streamsize(header.size())
    );
    output.write(
        reinterpret_cast<const char*>(payload.data()),
        std::streamsize(payload.size())
    );
    if(!output)
        throw std::runtime_error(
            "Unable to write Stereo OIDN surface-key capture " + path.string()
        );
}

void stereo_oidn_capture_stage::consume(uint32_t frame_index)
{
    using namespace stereo_oidn_capture_file;
    slot& current = slots[frame_index];
    if(!current.pending) return;

    void* mapped = nullptr;
    vmaMapMemory(dev->allocator, current.buffer.get_allocation(), &mapped);
    vmaInvalidateAllocation(
        dev->allocator, current.buffer.get_allocation(), 0, VK_WHOLE_SIZE
    );
    const uint32_t* words = static_cast<const uint32_t*>(mapped);

    try
    {
        for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
        for(uint32_t feature_index = 0;
            feature_index < AOV_COUNT;
            ++feature_index)
        {
            const aov feature = aov(feature_index);
            const size_t offset = packed_word_offset(
                pixel_count, eye, feature, 0, 0
            );
            const std::filesystem::path output_path =
                opt.output_directory /
                aov_relative_path(eye, feature, current.frame_number);
            if(feature == SURFACE_KEY)
            {
                save_surface_keys(
                    output_path,
                    words + offset, current.frame_number, eye
                );
            }
            else
            {
                save_exr(
                    output_path,
                    words + offset, AOV_CHANNELS[feature]
                );
            }
        }
        completed_frames[current.frame_number] = current.cameras;
        write_manifest();
        current.pending = false;
    }
    catch(...)
    {
        vmaUnmapMemory(dev->allocator, current.buffer.get_allocation());
        throw;
    }

    vmaUnmapMemory(dev->allocator, current.buffer.get_allocation());
}

void stereo_oidn_capture_stage::write_manifest() const
{
    using namespace stereo_oidn_capture_file;
    nlohmann::json selected = nlohmann::json::array();
    for(uint32_t frame: opt.selected_frames) selected.push_back(frame);

    nlohmann::json aovs = nlohmann::json::array();
    for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
    {
        aovs.push_back({
            {"name", AOV_NAMES[feature]},
            {"channels", AOV_CHANNELS[feature]},
            {"storage", feature == SURFACE_KEY ?
                "raw_u32_little_endian" : "lossless_fp32_exr"},
            {"source_format", AOV_SOURCE_FORMATS[feature]}
        });
    }

    nlohmann::json frames = nlohmann::json::array();
    for(const auto& [frame_number, snapshot]: completed_frames)
    {
        nlohmann::json cameras = nlohmann::json::object();
        nlohmann::json files = nlohmann::json::object();
        for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
        {
            const camera_snapshot& camera = snapshot.eyes[eye];
            cameras[EYE_NAMES[eye]] = {
                {"projection", matrix_to_json(camera.projection)},
                {"inverse_projection", matrix_to_json(camera.inverse_projection)},
                {"view", matrix_to_json(camera.view)},
                {"inverse_view", matrix_to_json(camera.inverse_view)},
                {"view_projection", matrix_to_json(camera.view_projection)},
                {"origin", vector_to_json(camera.origin)},
                {"jitter", vector_to_json(camera.jitter)}
            };
            for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
                files[EYE_NAMES[eye]][AOV_NAMES[feature]] =
                    aov_relative_path(eye, aov(feature), frame_number)
                        .generic_string();
        }
        nlohmann::json frame = {
            {"frame", frame_number},
            {"ipd", snapshot.ipd},
            {"cameras", cameras},
            {"files", files}
        };
        if(!opt.camera_sequence_path.empty())
        {
            const size_t source_index =
                opt.camera_sequence_selected_frame >= 0 ?
                    size_t(opt.camera_sequence_selected_frame) :
                    size_t(frame_number);
            if(source_index >= opt.camera_sequence_frame_ids.size())
                throw std::runtime_error(
                    "Captured frame exceeds camera sequence provenance"
                );
            frame["camera_sequence_index"] = source_index;
            frame["camera_sequence_id"] =
                opt.camera_sequence_frame_ids[source_index];
        }
        frames.push_back(std::move(frame));
    }

    const nlohmann::json recentering_distance =
        std::isfinite(opt.recentering_distance) ?
            nlohmann::json(opt.recentering_distance) :
            nlohmann::json("infinity");
    nlohmann::json manifest = {
        {"schema", MANIFEST_SCHEMA},
        {"git_commit", TAURAY_CAPTURE_GIT_COMMIT},
        {"git_dirty_at_configure", bool(TAURAY_CAPTURE_GIT_DIRTY)},
        {"renderer", {
            {"name", "stereo-restir-v2.1"},
            {"width", size.x},
            {"height", size.y},
            {"samples_per_pixel", 1},
            {"global_seed", opt.global_seed},
            {"stereo_reuse", opt.stereo_reuse},
            {"recentering_distance", recentering_distance},
            {"wskp_enabled_after_capture", opt.wskp_enabled},
            {"taa_enabled_after_capture", opt.taa_enabled},
            {"restir", {
                {"shift_mapping", opt.shift_mapping},
                {"max_bounces", opt.max_bounces},
                {"canonical_samples", opt.canonical_samples},
                {"spatial_samples", opt.spatial_samples},
                {"native_passes", opt.native_passes},
                {"temporal_reuse", opt.temporal_reuse}
            }}
        }},
        {"capture", {
            {"pipeline_position", "after_stereo_reuse_before_wskp_tonemap"},
            {"eyes", {"left", "right"}},
            {"selected_frames", selected},
            {"empty_selection_means_all_displayed_frames", true},
            {"aovs", aovs},
            {"geometry_and_encoding", {
                {"matrix_layout", "glm_column_major_flattened"},
                {"clip_space", "vulkan_ndc_xy_minus1_1_z_0_1"},
                {"pixel_centers", "half_integer_align_corners_false"},
                {"normal_space", "world"},
                {"material_channels", {
                    "metallic", "roughness", "ior_ratio_times_0.25",
                    "transmittance"
                }},
                {"material_quantization", "rgba8_unorm"},
                {"confidence_semantic",
                    "fused_total_on_valid_fusion_else_native"},
                {"fp32_exr_semantic",
                    "lossless_storage_of_decoded_source_texels"}
            }},
            {"surface_key_header", {
                {"bytes", SURFACE_KEY_HEADER_BYTES},
                {"magic", "TRSKEY1"},
                {"version", 1},
                {"channels", {"instance_id", "primitive_id"}},
                {"scalar_type", "uint32"},
                {"byte_order", "little_endian"}
            }}
        }},
        {"center_job", {
            {"requested", opt.capture_center},
            {"state", opt.capture_center ?
                "reserved_not_rendered" : "not_requested"},
            {"runtime_camera_created", false}
        }},
        {"frames", frames}
    };

    if(!opt.camera_sequence_path.empty())
    {
        if(opt.camera_sequence_frame_ids.empty() ||
           opt.camera_sequence_scene_times.size() !=
                opt.camera_sequence_frame_ids.size())
            throw std::runtime_error(
                "Camera sequence provenance is incomplete"
            );
        nlohmann::json scene_times = nlohmann::json::array();
        for(const std::optional<double>& value:
            opt.camera_sequence_scene_times)
            scene_times.push_back(value ? nlohmann::json(*value) :
                nlohmann::json(nullptr));
        manifest["camera_sequence"] = {
            {"schema", opt.camera_sequence_schema},
            {"source_path", opt.camera_sequence_path},
            {"rig_id", opt.camera_rig_id},
            {"trajectory_id", opt.camera_trajectory_id},
            {"render_mode", "stereo"},
            {"selected_frame", opt.camera_sequence_selected_frame >= 0 ?
                nlohmann::json(opt.camera_sequence_selected_frame) :
                nlohmann::json(nullptr)},
            {"frame_ids", opt.camera_sequence_frame_ids},
            {"scene_time_seconds", scene_times}
        };
    }

    validate_manifest_contract(manifest);

    const std::filesystem::path path = opt.output_directory / "manifest.json";
    std::ofstream output(path, std::ios::trunc);
    if(!output)
        throw std::runtime_error(
            "Unable to open Stereo OIDN manifest " + path.string()
        );
    output << manifest.dump(2) << '\n';
    if(!output)
        throw std::runtime_error(
            "Unable to write Stereo OIDN manifest " + path.string()
        );
}

}
