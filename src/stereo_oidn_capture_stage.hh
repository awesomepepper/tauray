#ifndef TAURAY_STEREO_OIDN_CAPTURE_STAGE_HH
#define TAURAY_STEREO_OIDN_CAPTURE_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "json.hpp"
#include "sampler.hh"
#include "scene.hh"
#include "stage.hh"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace tr
{

namespace stereo_oidn_capture_file
{

static constexpr uint32_t EYE_COUNT = 2;
inline constexpr const char* MANIFEST_SCHEMA =
    "tauray.stereo_oidn_capture.v1";
inline constexpr std::array<const char*, EYE_COUNT> EYE_NAMES = {
    "left", "right"
};

enum aov: uint32_t
{
    BEAUTY = 0,
    ALBEDO,
    SHADING_NORMAL,
    FLAT_NORMAL,
    DEPTH,
    MATERIAL,
    SURFACE_KEY,
    CONFIDENCE,
    AOV_COUNT
};

// The GPU buffer is AOV-major inside each eye. Float AOVs are stored as their
// IEEE-754 bit patterns, while surface keys remain exact uint32 values.
inline constexpr std::array<uint32_t, AOV_COUNT> AOV_CHANNELS = {
    3, 3, 3, 3, 1, 4, 2, 1
};
inline constexpr std::array<uint32_t, AOV_COUNT> AOV_WORD_OFFSETS = {
    0, 3, 6, 9, 12, 13, 17, 19
};
static constexpr uint32_t WORDS_PER_PIXEL = 20;
inline constexpr std::array<const char*, AOV_COUNT> AOV_NAMES = {
    "beauty", "albedo", "shading_normal", "flat_normal", "depth",
    "material", "surface_key", "confidence"
};
inline constexpr std::array<const char*, AOV_COUNT> AOV_SOURCE_FORMATS = {
    "rgba16_sfloat", "rgba16_sfloat", "rg16_snorm_octahedral",
    "rg16_snorm_octahedral", "d32_sfloat", "rgba8_unorm",
    "rg32_uint", "r16_sfloat"
};

inline constexpr size_t packed_word_offset(
    size_t pixel_count,
    uint32_t eye,
    aov feature,
    size_t pixel,
    uint32_t channel
){
    return size_t(eye) * WORDS_PER_PIXEL * pixel_count +
        size_t(AOV_WORD_OFFSETS[feature]) * pixel_count +
        pixel * AOV_CHANNELS[feature] + channel;
}

// Raw surface-key files use this fixed, little-endian header followed by
// tightly interleaved (instance_id, primitive_id) uint32 pairs in row-major
// order. Offsets: magic[8], version, header_bytes, width, height, channels,
// scalar_type, frame, eye, reserved[2], channel_name[2][16], byte_order[16].
static constexpr size_t SURFACE_KEY_HEADER_BYTES = 96;
std::array<uint8_t, SURFACE_KEY_HEADER_BYTES> make_surface_key_header(
    uint32_t width,
    uint32_t height,
    uint32_t frame,
    uint32_t eye
);
std::filesystem::path aov_relative_path(
    uint32_t eye,
    aov feature,
    uint32_t frame
);
void validate_manifest_contract(const nlohmann::json& manifest);

}

// Captures the two-layer, pre-WSKP/tonemap Stereo ReSTIR v2.1 G-buffer into a
// single readback allocation per in-flight frame slot.
class stereo_oidn_capture_stage: public single_device_stage
{
public:
    struct options
    {
        std::filesystem::path output_directory;
        std::set<uint32_t> selected_frames;
        bool capture_center = false;

        // Deterministic renderer metadata written to manifest.json.
        bool stereo_reuse = true;
        bool temporal_reuse = true;
        bool wskp_enabled = false;
        bool taa_enabled = false;
        uint32_t global_seed = 0;
        uint32_t max_bounces = 1;
        uint32_t canonical_samples = 1;
        uint32_t spatial_samples = 2;
        uint32_t native_passes = 1;
        float recentering_distance = INFINITY;
        std::string shift_mapping = "hybrid-shift";

        // Optional tracked-rig replay provenance. Geometry remains explicit in
        // each frame's camera matrices; these fields bind it to the source
        // sequence and its stable frame identifiers.
        std::string camera_sequence_path;
        std::string camera_sequence_schema;
        std::string camera_rig_id;
        std::string camera_trajectory_id;
        int camera_sequence_selected_frame = -1;
        std::vector<std::string> camera_sequence_frame_ids;
        std::vector<std::optional<double>> camera_sequence_scene_times;
    };

    stereo_oidn_capture_stage(
        device& dev,
        const gbuffer_target& features,
        const options& opt
    );
    ~stereo_oidn_capture_stage();

    void set_scene(scene* s);
    void update(uint32_t frame_index) override;

private:
    struct camera_snapshot
    {
        mat4 projection = mat4(1.0f);
        mat4 inverse_projection = mat4(1.0f);
        mat4 view = mat4(1.0f);
        mat4 inverse_view = mat4(1.0f);
        mat4 view_projection = mat4(1.0f);
        vec3 origin = vec3(0.0f);
        vec2 jitter = vec2(0.0f);
    };

    struct frame_snapshot
    {
        std::array<camera_snapshot, stereo_oidn_capture_file::EYE_COUNT> eyes;
        float ipd = 0.0f;
    };

    struct slot
    {
        vkm<vk::Buffer> buffer;
        uint32_t frame_number = 0;
        bool pending = false;
        frame_snapshot cameras;
    };

    frame_snapshot snapshot_cameras() const;
    void consume(uint32_t frame_index);
    void save_exr(
        const std::filesystem::path& path,
        const uint32_t* words,
        unsigned channels
    ) const;
    void save_surface_keys(
        const std::filesystem::path& path,
        const uint32_t* words,
        uint32_t frame,
        uint32_t eye
    ) const;
    void write_manifest() const;

    options opt;
    scene* capture_scene = nullptr;
    pivec2 size;
    size_t pixel_count;
    size_t byte_count;
    sampler nearest_sampler;
    push_descriptor_set descriptors;
    compute_pipeline pipeline;
    std::array<slot, MAX_FRAMES_IN_FLIGHT> slots;
    std::map<uint32_t, frame_snapshot> completed_frames;
};

}

#endif
