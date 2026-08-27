#define SDL_MAIN_HANDLED
#include "camera.hh"
#include "stereo_oidn_capture_stage.hh"
#include "stereo_oidn_geometry_math.hh"
#include "transformable.hh"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <string>

namespace
{

bool require(bool condition, const char* message)
{
    if(condition) return true;
    std::cerr << message << '\n';
    return false;
}

int failures = 0;

void check(bool condition, const std::string& message)
{
    if(condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

bool close(float a, float b, float epsilon = 1.0e-5f)
{
    return std::abs(a - b) <= epsilon;
}

bool close(tr::vec2 a, tr::vec2 b, float epsilon = 1.0e-5f)
{
    return tr::all(
        tr::lessThanEqual(tr::abs(a - b), tr::vec2(epsilon))
    );
}

bool close(tr::vec3 a, tr::vec3 b, float epsilon = 1.0e-5f)
{
    return tr::all(
        tr::lessThanEqual(tr::abs(a - b), tr::vec3(epsilon))
    );
}

uint32_t load_u32_le(const uint8_t* source)
{
    return uint32_t(source[0]) |
        (uint32_t(source[1]) << 8u) |
        (uint32_t(source[2]) << 16u) |
        (uint32_t(source[3]) << 24u);
}

void test_projection_and_odd_grid_contract()
{
    using namespace tr;
    using namespace tr::stereo_oidn_geometry;

    const uvec2 extent(1279, 719);
    camera cam;
    cam.perspective(57.0f, extent.x / float(extent.y), 0.07f, 70.0f);
    cam.set_pan(vec2(0.013f, -0.007f));
    transformable transform;
    transform.set_position(vec3(0.12f, -0.08f, 0.25f));
    transform.set_orientation(angleAxis(
        radians(7.0f), normalize(vec3(0.2f, 1.0f, 0.1f))
    ));

    const mat4 projection = cam.get_projection_matrix();
    const mat4 inverse_view = transform.get_global_transform();
    const mat4 view = inverse(inverse_view);
    const vec3 original = vec3(
        inverse_view * vec4(0.3f, -0.2f, -4.5f, 1.0f)
    );
    const projected_point projected = project_world(
        projection * view, original, extent
    );
    const vec3 reconstructed = unproject_depth(
        inverse_view, inverse(projection), projected.pixel,
        projected.depth, extent
    );
    check(projected.clip_w > 0.0f,
        "odd-size round-trip point must be in front of the camera");
    check(close(reconstructed, original, 2.0e-4f),
        "projection/unprojection round trip failed on an odd-size target");

    for(vec2 pixel: {
        vec2(0.5f, 0.5f), vec2(639.5f, 359.5f),
        vec2(1278.5f, 718.5f)
    })
    {
        const vec2 grid = pixel_to_normalized_grid(pixel, extent);
        check(grid.x > -1.0f && grid.x < 1.0f &&
              grid.y > -1.0f && grid.y < 1.0f,
            "align_corners=false pixel centers must remain inside the grid");
        check(close(normalized_grid_to_pixel(grid, extent), pixel, 5.0e-5f),
            "odd-size normalized-grid conversion did not round trip");
    }
    check(pyramid_extent(uvec2(1919, 1079), 8) == uvec2(240, 135),
        "odd-size pyramid extent must use ceil division");
    check(pyramid_extent(uvec2(1, 1), 8) == uvec2(1, 1),
        "one-pixel images must survive pyramid ceil division");
}

void test_independent_tap_validation_and_renormalization()
{
    using namespace tr;
    using namespace tr::stereo_oidn_geometry;

    int validations = 0;
    const validated_footprint footprint = make_validated_footprint(
        vec2(1.75f, 1.25f), uvec2(4, 4),
        [&](ivec2 pixel){
            ++validations;
            return pixel == ivec2(1, 0) || pixel == ivec2(1, 1);
        }
    );
    check(validations == 4,
        "each in-bounds bilinear tap must be validated independently");
    check(footprint.any_valid && !footprint.all_taps_valid,
        "partial footprints must remain usable but not hard-valid");
    check(close(footprint.coverage, 0.75f),
        "partial footprint coverage must preserve accepted raw weight");
    check(close(footprint.taps[0].weight, 0.25f) &&
          close(footprint.taps[1].weight, 0.0f) &&
          close(footprint.taps[2].weight, 0.75f) &&
          close(footprint.taps[3].weight, 0.0f),
        "accepted tap weights were not independently masked and renormalized");

    validations = 0;
    const validated_footprint edge = make_validated_footprint(
        vec2(0.25f, 0.25f), uvec2(2, 2),
        [&](ivec2 pixel){
            ++validations;
            return pixel == ivec2(0, 0);
        }
    );
    check(validations == 1,
        "out-of-bounds edge taps must not be fetched or validated");
    check(edge.any_valid && !edge.all_taps_valid &&
          close(edge.coverage, 0.5625f) &&
          close(edge.taps[3].weight, 1.0f),
        "the sole valid edge tap must be retained and renormalized");

    const validated_footprint rejected = make_validated_footprint(
        vec2(2.0f, 2.0f), uvec2(4, 4), [](ivec2){ return false; }
    );
    check(!rejected.any_valid && !rejected.all_taps_valid &&
          close(rejected.coverage, 0.0f),
        "an all-rejected footprint must have zero coverage");
}

void test_surface_boundary_contract()
{
    using namespace tr;
    using namespace tr::stereo_oidn_geometry;

    const surface_sample target{
        uvec2(17, 3), vec3(0.0f), vec3(0.0f, 0.0f, 1.0f), 0.4f, true
    };
    const validated_footprint boundary = make_validated_footprint(
        vec2(2.0f, 2.0f), uvec2(4, 4),
        [&](ivec2 pixel){
            surface_sample source = target;
            if(pixel.x >= 2) ++source.key.y;
            return same_surface(target, source, 1.0f);
        }
    );
    check(close(boundary.coverage, 0.5f) &&
          close(boundary.taps[0].weight, 0.5f) &&
          close(boundary.taps[2].weight, 0.5f) &&
          close(boundary.taps[1].weight, 0.0f) &&
          close(boundary.taps[3].weight, 0.0f),
        "surface-key boundary taps must not bleed into the target surface");

    surface_sample accepted = target;
    accepted.world_position.x += 1.49f;
    accepted.roughness += 0.099f;
    check(same_surface(target, accepted, 1.0f),
        "a geometrically compatible source sample was rejected");
    surface_sample wrong_key = target;
    ++wrong_key.key.y;
    check(!same_surface(target, wrong_key, 1.0f),
        "surface-key mismatch was accepted");
    surface_sample wrong_normal = target;
    wrong_normal.flat_normal = normalize(vec3(0.35f, 0.0f, 0.94f));
    check(!same_surface(target, wrong_normal, 1.0f),
        "flat-normal mismatch was accepted");
    surface_sample wrong_roughness = target;
    wrong_roughness.roughness += 0.1001f;
    check(!same_surface(target, wrong_roughness, 1.0f),
        "roughness mismatch was accepted");
    surface_sample too_far = target;
    too_far.world_position.x += 1.5001f;
    check(!same_surface(target, too_far, 1.0f),
        "world-position mismatch beyond the footprint was accepted");
}

void test_center_depth_winner_contract()
{
    using namespace tr::stereo_oidn_geometry;

    const std::array<depth_candidate<float>, 2> occlusion = {{
        {10.0f, 2.0f, 0.25f, true},
        {100.0f, 5.0f, 0.75f, true}
    }};
    const depth_winner<float> near = resolve_center_depth(occlusion);
    check(near.valid && close(near.depth, 2.0f) &&
          close(near.value, 10.0f) && near.contributor_count == 1,
        "the nearest center-depth candidate must hard-occlude farther samples");

    const std::array<depth_candidate<float>, 3> tie = {{
        {10.0f, 2.0f, 1.0f, true},
        {30.0f, 2.0000005f, 3.0f, true},
        {100.0f, 2.000002f, 100.0f, true}
    }};
    const depth_winner<float> averaged = resolve_center_depth(tie, 1.0e-6f);
    check(averaged.valid && averaged.contributor_count == 2 &&
          close(averaged.weight_sum, 4.0f) && close(averaged.value, 25.0f),
        "equal-depth winners must average only epsilon-tied candidates");

    const std::array<depth_candidate<float>, 3> invalid = {{
        {1.0f, -1.0f, 1.0f, true},
        {2.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, true},
        {7.0f, 3.0f, 2.0f, true}
    }};
    const depth_winner<float> finite = resolve_center_depth(invalid);
    check(finite.valid && finite.contributor_count == 1 &&
          close(finite.value, 7.0f),
        "invalid center-depth candidates must be ignored");
}

nlohmann::json make_valid_manifest()
{
    using namespace tr::stereo_oidn_capture_file;

    nlohmann::json aovs = nlohmann::json::array();
    for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
        aovs.push_back({
            {"name", AOV_NAMES[feature]},
            {"channels", AOV_CHANNELS[feature]},
            {"storage", feature == SURFACE_KEY ?
                "raw_u32_little_endian" : "lossless_fp32_exr"},
            {"source_format", AOV_SOURCE_FORMATS[feature]}
        });

    nlohmann::json matrix = nlohmann::json::array();
    for(uint32_t i = 0; i < 16; ++i)
        matrix.push_back(i % 5 == 0 ? 1.0f : 0.0f);
    nlohmann::json cameras = nlohmann::json::object();
    nlohmann::json files = nlohmann::json::object();
    constexpr uint32_t frame_number = 42;
    for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
    {
        cameras[EYE_NAMES[eye]] = {
            {"projection", matrix},
            {"inverse_projection", matrix},
            {"view", matrix},
            {"inverse_view", matrix},
            {"view_projection", matrix},
            {"origin", {eye == 0 ? -0.032f : 0.032f, 0.0f, 0.0f}},
            {"jitter", {0.0f, 0.0f}}
        };
        for(uint32_t feature = 0; feature < AOV_COUNT; ++feature)
            files[EYE_NAMES[eye]][AOV_NAMES[feature]] =
                aov_relative_path(eye, aov(feature), frame_number)
                    .generic_string();
    }

    return {
        {"schema", MANIFEST_SCHEMA},
        {"git_commit", "2c2e5d1e9ad25a304fc9c86762b6a15aee04a2a4"},
        {"git_dirty_at_configure", false},
        {"renderer", {
            {"name", "stereo-restir-v2.1"},
            {"width", 1279},
            {"height", 719},
            {"samples_per_pixel", 1},
            {"global_seed", 0},
            {"stereo_reuse", false},
            {"recentering_distance", "infinity"},
            {"wskp_enabled_after_capture", false},
            {"taa_enabled_after_capture", false},
            {"restir", {
                {"shift_mapping", "hybrid-shift"},
                {"max_bounces", 1},
                {"canonical_samples", 1},
                {"spatial_samples", 2},
                {"native_passes", 1},
                {"temporal_reuse", true}
            }}
        }},
        {"capture", {
            {"pipeline_position", "after_stereo_reuse_before_wskp_tonemap"},
            {"eyes", {"left", "right"}},
            {"selected_frames", {frame_number}},
            {"empty_selection_means_all_displayed_frames", true},
            {"aovs", aovs},
            {"geometry_and_encoding", {
                {"matrix_layout", "glm_column_major_flattened"},
                {"clip_space", "vulkan_ndc_xy_minus1_1_z_0_1"},
                {"normal_space", "world"},
                {"material_channels", {
                    "metallic", "roughness", "ior_ratio_times_0.25",
                    "transmittance"
                }},
                {"confidence_semantic",
                    "fused_total_on_valid_fusion_else_native"}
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
            {"requested", false},
            {"state", "not_requested"},
            {"runtime_camera_created", false}
        }},
        {"frames", {{
            {"frame", frame_number},
            {"ipd", 0.064f},
            {"cameras", cameras},
            {"files", files}
        }}}
    };
}

bool manifest_is_rejected(const nlohmann::json& manifest)
{
    try
    {
        tr::stereo_oidn_capture_file::validate_manifest_contract(manifest);
    }
    catch(const std::runtime_error&)
    {
        return true;
    }
    return false;
}

void test_manifest_contract()
{
    using namespace tr::stereo_oidn_capture_file;

    nlohmann::json valid = make_valid_manifest();
    try
    {
        validate_manifest_contract(valid);
    }
    catch(const std::exception& error)
    {
        check(false, std::string("valid manifest was rejected: ") + error.what());
    }

    check(aov_relative_path(1, SURFACE_KEY, 42).generic_string() ==
          "right/surface_key/surface_key_000042.u32",
        "canonical surface-key path is incorrect");
    check(aov_relative_path(0, BEAUTY, 7).generic_string() ==
          "left/beauty/beauty_000007.exr",
        "canonical EXR path is incorrect");

    nlohmann::json missing_required = valid;
    missing_required.erase("git_commit");
    check(manifest_is_rejected(missing_required),
        "manifest missing a required root field was accepted");

    nlohmann::json missing_file = valid;
    missing_file["frames"][0]["files"]["right"].erase("depth");
    check(manifest_is_rejected(missing_file),
        "manifest with an incomplete right-eye file table was accepted");

    nlohmann::json wrong_file = valid;
    wrong_file["frames"][0]["files"]["left"]["shading_normal"] =
        "left/normal/wrong.exr";
    check(manifest_is_rejected(wrong_file),
        "manifest with a non-canonical AOV path was accepted");

    nlohmann::json misspelled_recentering = valid;
    misspelled_recentering["renderer"]["recentring_distance"] =
        misspelled_recentering["renderer"]["recentering_distance"];
    misspelled_recentering["renderer"].erase("recentering_distance");
    check(manifest_is_rejected(misspelled_recentering),
        "manifest with misspelled recentering_distance was accepted");

    nlohmann::json missing_eye = valid;
    missing_eye["frames"][0]["files"].erase("left");
    check(manifest_is_rejected(missing_eye),
        "manifest without both eye file tables was accepted");

    nlohmann::json incomplete_aovs = valid;
    incomplete_aovs["capture"]["aovs"].erase(
        incomplete_aovs["capture"]["aovs"].end() - 1
    );
    check(manifest_is_rejected(incomplete_aovs),
        "manifest without all eight AOV declarations was accepted");

    nlohmann::json missing_matrix = valid;
    missing_matrix["frames"][0]["cameras"]["right"].erase(
        "inverse_projection"
    );
    check(manifest_is_rejected(missing_matrix),
        "manifest with an incomplete camera matrix table was accepted");

    nlohmann::json center_mismatch = valid;
    center_mismatch["center_job"]["requested"] = true;
    check(manifest_is_rejected(center_mismatch),
        "manifest with inconsistent center-job state was accepted");

    nlohmann::json replay = valid;
    replay["camera_sequence"] = {
        {"schema", "tauray.stereo-camera-replay.v1"},
        {"source_path", "C:/traces/headset.json"},
        {"rig_id", "headset-a"},
        {"trajectory_id", "trace-1"},
        {"render_mode", "stereo"},
        {"selected_frame", 0},
        {"frame_ids", {"source-frame-0"}},
        {"scene_time_seconds", {0.0}}
    };
    replay["frames"][0]["camera_sequence_index"] = 0;
    replay["frames"][0]["camera_sequence_id"] = "source-frame-0";
    check(!manifest_is_rejected(replay),
        "valid camera-sequence provenance was rejected");

    nlohmann::json wrong_replay_id = replay;
    wrong_replay_id["frames"][0]["camera_sequence_id"] = "wrong";
    check(manifest_is_rejected(wrong_replay_id),
        "camera-sequence frame ID mismatch was accepted");
}

}

int main()
{
    using namespace tr::stereo_oidn_capture_file;

    constexpr size_t pixel_count = 7;
    std::set<size_t> offsets;
    for(uint32_t eye = 0; eye < EYE_COUNT; ++eye)
    for(uint32_t feature_index = 0;
        feature_index < AOV_COUNT;
        ++feature_index)
    for(size_t pixel = 0; pixel < pixel_count; ++pixel)
    for(uint32_t channel = 0;
        channel < AOV_CHANNELS[feature_index];
        ++channel)
    {
        offsets.insert(packed_word_offset(
            pixel_count, eye, aov(feature_index), pixel, channel
        ));
    }
    if(!require(
        offsets.size() == EYE_COUNT * WORDS_PER_PIXEL * pixel_count,
        "Stereo OIDN packed-buffer offsets overlap or leave holes"
    )) return 1;
    if(!require(
        *offsets.begin() == 0 &&
        *offsets.rbegin() + 1 == EYE_COUNT * WORDS_PER_PIXEL * pixel_count,
        "Stereo OIDN packed-buffer bounds are incorrect"
    )) return 1;

    const auto header = make_surface_key_header(1920, 1080, 42, 1);
    if(!require(
        std::memcmp(header.data(), "TRSKEY1", 7) == 0 &&
        load_u32_le(header.data() + 8) == 1 &&
        load_u32_le(header.data() + 12) == SURFACE_KEY_HEADER_BYTES &&
        load_u32_le(header.data() + 16) == 1920 &&
        load_u32_le(header.data() + 20) == 1080 &&
        load_u32_le(header.data() + 24) == 2 &&
        load_u32_le(header.data() + 28) == 1 &&
        load_u32_le(header.data() + 32) == 42 &&
        load_u32_le(header.data() + 36) == 1,
        "Stereo OIDN surface-key header numeric fields are incorrect"
    )) return 1;
    if(!require(
        std::strcmp(reinterpret_cast<const char*>(header.data() + 48),
                    "instance_id") == 0 &&
        std::strcmp(reinterpret_cast<const char*>(header.data() + 64),
                    "primitive_id") == 0 &&
        std::strcmp(reinterpret_cast<const char*>(header.data() + 80),
                    "little_endian") == 0,
        "Stereo OIDN surface-key header labels are incorrect"
    )) return 1;

    test_projection_and_odd_grid_contract();
    test_independent_tap_validation_and_renormalization();
    test_surface_boundary_contract();
    test_center_depth_winner_contract();
    test_manifest_contract();
    if(failures != 0)
    {
        std::cerr << failures << " Stereo OIDN capture CPU checks failed\n";
        return 1;
    }

    return 0;
}
