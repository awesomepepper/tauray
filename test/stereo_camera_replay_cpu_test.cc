#define SDL_MAIN_HANDLED
#include "camera.hh"
#include "json.hpp"
#include "math.hh"
#include "stereo_camera_replay.hh"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace
{

int failures = 0;

void check(bool condition, const std::string& message)
{
    if(condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

bool close(float a, float b, float epsilon = 1e-5f)
{
    return std::abs(a-b) <= epsilon;
}

bool close(const tr::mat4& a, const tr::mat4& b, float epsilon = 1e-5f)
{
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
        if(!close(a[column][row], b[column][row], epsilon)) return false;
    return true;
}

nlohmann::json matrix_json(const tr::mat4& matrix)
{
    nlohmann::json result = nlohmann::json::array();
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
        result.push_back(matrix[column][row]);
    return result;
}

tr::mat4 json_matrix(const nlohmann::json& value)
{
    tr::mat4 result(1.0f);
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
        result[column][row] = value[column * 4 + row].get<float>();
    return result;
}

tr::mat4 asymmetric_projection(
    float left,
    float right,
    float down,
    float up,
    float near,
    float far
){
    tr::mat4 projection(0.0f);
    projection[0][0] = 2.0f / (right-left);
    projection[1][1] = 2.0f / (up-down);
    projection[2][0] = (right+left) / (right-left);
    projection[2][1] = (up+down) / (up-down);
    projection[2][2] = far / (near-far);
    projection[2][3] = -1.0f;
    projection[3][2] = near*far / (near-far);
    return projection;
}

void test_raw_projection()
{
    const tr::mat4 expected = asymmetric_projection(
        -0.8f, 1.2f, -0.7f, 1.0f, 0.07f, 80.0f
    );
    tr::camera cam;
    cam.set_perspective_projection(expected);
    check(close(cam.get_unjittered_projection_matrix(), expected),
        "asymmetric projection was not preserved exactly");
    check(close(cam.get_near(), 0.07f, 2e-5f) &&
          close(cam.get_far(), 80.0f, 2e-2f),
        "clip range was not recovered from Vulkan projection");
    const tr::vec4 info = cam.get_projection_info();
    check(close(info.x, expected[3][2]) &&
          close(info.y, 2.0f*expected[2][2]+1.0f) &&
          close(info.z, 2.0f/expected[0][0]) &&
          close(info.w, 2.0f/expected[1][1]),
        "projection_info was not derived from the raw projection");

    cam.set_jitter({tr::vec2(0.002f, -0.003f)});
    cam.step_jitter();
    check(close(cam.get_unjittered_projection_matrix(), expected),
        "camera jitter modified the stored raw projection");

    tr::camera fov_camera;
    fov_camera.perspective(60.0f, 1.0f, 0.07f, 80.0f);
    fov_camera.set_fov(-47.0f, 51.0f, 49.0f, -43.0f);
    const float left = std::tan(tr::radians(-47.0f));
    const float right = std::tan(tr::radians(51.0f));
    const float up = std::tan(tr::radians(49.0f));
    const float down = std::tan(tr::radians(-43.0f));
    const tr::mat4 fov_projection =
        fov_camera.get_unjittered_projection_matrix();
    check(close(fov_projection[0][0], 2.0f/(right-left)) &&
          close(fov_projection[1][1], 2.0f/(up-down)) &&
          close(fov_projection[2][0], (right+left)/(right-left)) &&
          close(fov_projection[2][1], (up+down)/(up-down)),
        "four-angle/OpenXR FOV was approximated instead of preserved");
}

void test_matrix_orientation_is_unit()
{
    // Representative converter/replay camera basis with small serialization
    // and orthogonality error.  Reconstructing a transform from its extracted
    // orientation must not turn that error into camera scale.
    tr::mat4 transform(1.0f);
    transform[0] = tr::vec4(
        -0.26420921f, 0.07176297f, 0.96179175f, 0.0f
    );
    transform[1] = tr::vec4(
        0.00000003f, 0.99722791f, -0.07440700f, 0.0f
    );
    transform[2] = tr::vec4(
        -0.96446484f, -0.01965898f, -0.26347641f, 0.0f
    );
    const tr::quat orientation = tr::get_matrix_orientation(transform);
    check(close(tr::length(orientation), 1.0f, 1e-6f),
        "matrix orientation quaternion was not normalized");
    const tr::mat4 reconstructed = tr::mat4_cast(orientation);
    check(close(tr::length(tr::vec3(reconstructed[0])), 1.0f, 1e-6f) &&
          close(tr::length(tr::vec3(reconstructed[1])), 1.0f, 1e-6f) &&
          close(tr::length(tr::vec3(reconstructed[2])), 1.0f, 1e-6f),
        "matrix orientation reconstruction introduced camera scale");
}

void test_replay_parser()
{
    const tr::mat4 left_projection = asymmetric_projection(
        -0.9f, 1.1f, -0.8f, 1.0f, 0.05f, 100.0f
    );
    const tr::mat4 right_projection = asymmetric_projection(
        -1.2f, 0.85f, -0.75f, 0.95f, 0.06f, 120.0f
    );
    const tr::mat4 center_projection = asymmetric_projection(
        -1.0f, 1.0f, -0.78f, 0.98f, 0.055f, 110.0f
    );

    nlohmann::json root = {
        {"schema", tr::STEREO_CAMERA_REPLAY_SCHEMA},
        {"matrix_layout", "glm_column_major_flattened"},
        {"clip_space", "vulkan_ndc_xy_minus1_1_z_0_1"},
        {"rig_id", "cpu-test-rig"},
        {"trajectory_id", "head-trace-001"},
        {"frames", nlohmann::json::array()}
    };
    for(int frame = 0; frame < 2; ++frame)
    {
        tr::mat4 left_global = tr::translate(tr::vec3(
            -0.031f, 0.002f*frame, 0.01f*frame
        )) * tr::mat4_cast(tr::angleAxis(
            tr::radians(0.4f*frame), tr::normalize(tr::vec3(0.1f, 1, 0.2f))
        ));
        tr::mat4 right_global = tr::translate(tr::vec3(
            0.034f, 0.003f+0.002f*frame, 0.011f*frame
        )) * tr::mat4_cast(tr::angleAxis(
            tr::radians(0.7f+0.3f*frame),
            tr::normalize(tr::vec3(0.2f, 1, 0.1f))
        ));
        tr::mat4 center_global = tr::translate(tr::vec3(
            0.0015f, 0.0015f+0.002f*frame, 0.0105f*frame
        ));
        root["frames"].push_back({
            {"id", "trace-" + std::to_string(frame)},
            {"scene_time_seconds", frame / 90.0},
            {"left", {
                {"projection", matrix_json(left_projection)},
                {"view", matrix_json(tr::inverse(left_global))}
            }},
            {"right", {
                {"projection", matrix_json(right_projection)},
                {"view", matrix_json(tr::inverse(right_global))}
            }},
            {"center", {
                {"projection", matrix_json(center_projection)},
                {"view", matrix_json(tr::inverse(center_global))}
            }}
        });
    }

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        "tauray-stereo-camera-replay-cpu-test.json";
    {
        std::ofstream output(path, std::ios::trunc);
        output << root.dump(2);
    }
    try
    {
        const tr::stereo_camera_replay_data replay =
            tr::load_stereo_camera_replay(path.string());
        check(replay.frames.size() == 2, "replay frame count changed");
        check(replay.rig_id == "cpu-test-rig" &&
              replay.trajectory_id == "head-trace-001",
            "replay provenance identifiers changed");
        check(replay.frames[1].scene_time_seconds.has_value() &&
              std::abs(*replay.frames[1].scene_time_seconds - 1.0/90.0) < 1e-9,
            "replay scene time changed");
        check(replay.frames[0].center.has_value(),
            "exact-center matrices were not loaded");
        check(close(replay.frames[0].eyes[0].projection, left_projection) &&
              close(replay.frames[0].eyes[1].projection, right_projection),
            "distinct per-eye projections were not preserved");
    }
    catch(const std::exception& error)
    {
        check(false, std::string("valid replay was rejected: ") + error.what());
    }

    nlohmann::json sheared = root;
    sheared["frames"][0]["left"]["view"][4] = 0.2f;
    {
        std::ofstream output(path, std::ios::trunc);
        output << sheared.dump(2);
    }
    bool rejected_shear = false;
    try
    {
        (void)tr::load_stereo_camera_replay(path.string());
    }
    catch(const std::runtime_error&)
    {
        rejected_shear = true;
    }
    check(rejected_shear, "replay accepted a non-rigid/sheared eye view");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    try
    {
        const tr::stereo_camera_replay_data fixture =
            tr::load_stereo_camera_replay(
                "test/stereo_camera_replay.json"
            );
        check(fixture.frames.size() == 2 && fixture.frames[1].center,
            "checked-in replay fixture is incomplete");
    }
    catch(const std::exception& error)
    {
        check(false, std::string("checked-in replay fixture was rejected: ") +
            error.what());
    }
}

void test_camera_log_records_per_frame_projection()
{
    tr::camera cam;
    cam.perspective(70.0f, 1.1f, 0.05f, 50.0f);
    tr::transformable transform;
    tr::camera_log log(&transform, &cam);
    log.frame(0);
    const tr::mat4 first = cam.get_unjittered_projection_matrix();
    cam.set_fov(-50.0f, 43.0f, 47.0f, -46.0f);
    const tr::mat4 second = cam.get_unjittered_projection_matrix();
    log.frame(11111);

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        "tauray-stereo-camera-log-projection-test.json";
    log.write(path.string());
    try
    {
        std::ifstream input(path);
        nlohmann::json value;
        input >> value;
        check(value["frames"].size() == 2,
            "camera log frame count changed");
        check(value["frames"][0].contains("projection") &&
              value["frames"][1].contains("projection"),
            "camera log omitted per-frame projections");
        check(close(first, json_matrix(value["frames"][0]["projection"])) &&
              close(second, json_matrix(value["frames"][1]["projection"])),
            "camera log did not preserve projection changes between frames");
    }
    catch(const std::exception& error)
    {
        check(false, std::string("camera log could not be inspected: ") +
            error.what());
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

}

int main()
{
    test_raw_projection();
    test_matrix_orientation_is_unit();
    test_replay_parser();
    test_camera_log_records_per_frame_projection();
    if(failures == 0)
        std::cout << "Stereo camera replay CPU tests passed\n";
    return failures == 0 ? 0 : 1;
}
