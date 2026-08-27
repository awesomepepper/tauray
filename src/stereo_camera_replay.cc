#include "stereo_camera_replay.hh"
#include "camera.hh"
#include "json.hpp"
#include <cmath>
#include <fstream>
#include <set>

namespace tr
{

namespace
{

mat4 parse_matrix(const nlohmann::json& value, const std::string& path)
{
    if(!value.is_array() || value.size() != 16)
        throw std::runtime_error(
            path + " must contain 16 column-major numbers"
        );
    mat4 result(1.0f);
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
    {
        const nlohmann::json& element = value[column * 4 + row];
        if(!element.is_number())
            throw std::runtime_error(path + " contains a non-number");
        result[column][row] = element.get<float>();
        if(!std::isfinite(result[column][row]))
            throw std::runtime_error(path + " contains a non-finite number");
    }
    return result;
}

std::string require_string(
    const nlohmann::json& object,
    const char* name,
    const std::string& path
){
    if(!object.contains(name) || !object[name].is_string() ||
       object[name].get<std::string>().empty())
        throw std::runtime_error(
            path + "." + name + " must be a non-empty string"
        );
    return object[name].get<std::string>();
}

stereo_camera_replay_view parse_view(
    const nlohmann::json& value,
    const std::string& path
){
    if(!value.is_object())
        throw std::runtime_error(path + " must be an object");
    if(!value.contains("projection") || !value.contains("view"))
        throw std::runtime_error(path + " must contain projection and view");
    stereo_camera_replay_view result{
        parse_matrix(value["projection"], path + ".projection"),
        parse_matrix(value["view"], path + ".view")
    };
    camera projection_validator;
    projection_validator.set_perspective_projection(result.projection);
    const float determinant = glm::determinant(result.view);
    if(!std::isfinite(determinant) || abs(determinant) < 1e-7f)
        throw std::runtime_error(path + ".view is not invertible");
    const mat4 global = inverse(result.view);
    const vec3 basis_x(global[0]);
    const vec3 basis_y(global[1]);
    const vec3 basis_z(global[2]);
    const bool affine =
        abs(global[0][3]) <= 1e-4f &&
        abs(global[1][3]) <= 1e-4f &&
        abs(global[2][3]) <= 1e-4f &&
        abs(global[3][3] - 1.0f) <= 1e-4f;
    const bool orthonormal =
        abs(length(basis_x) - 1.0f) <= 1e-3f &&
        abs(length(basis_y) - 1.0f) <= 1e-3f &&
        abs(length(basis_z) - 1.0f) <= 1e-3f &&
        abs(dot(basis_x, basis_y)) <= 1e-3f &&
        abs(dot(basis_x, basis_z)) <= 1e-3f &&
        abs(dot(basis_y, basis_z)) <= 1e-3f &&
        abs(dot(cross(basis_x, basis_y), basis_z) - 1.0f) <= 1e-3f;
    if(!affine || !orthonormal)
        throw std::runtime_error(path + ".view must describe a rigid camera pose");
    return result;
}

}

stereo_camera_replay_data load_stereo_camera_replay(const std::string& path)
{
    std::ifstream input(path);
    if(!input)
        throw std::runtime_error("Unable to open stereo camera replay " + path);
    nlohmann::json root;
    try
    {
        input >> root;
    }
    catch(const nlohmann::json::exception& error)
    {
        throw std::runtime_error(
            "Unable to parse stereo camera replay " + path + ": " + error.what()
        );
    }
    if(!root.is_object())
        throw std::runtime_error(
            "Stereo camera replay root must be an object: " + path
        );

    stereo_camera_replay_data result;
    result.schema = require_string(root, "schema", "replay");
    if(result.schema != STEREO_CAMERA_REPLAY_SCHEMA)
        throw std::runtime_error(
            "Unsupported stereo camera replay schema: " + result.schema
        );
    require_string(root, "matrix_layout", "replay");
    if(root["matrix_layout"] != "glm_column_major_flattened")
        throw std::runtime_error(
            "Stereo camera replay matrix_layout must be "
            "glm_column_major_flattened"
        );
    require_string(root, "clip_space", "replay");
    if(root["clip_space"] != "vulkan_ndc_xy_minus1_1_z_0_1")
        throw std::runtime_error(
            "Stereo camera replay clip_space is incompatible with Tauray"
        );
    result.rig_id = require_string(root, "rig_id", "replay");
    result.trajectory_id = require_string(root, "trajectory_id", "replay");
    if(!root.contains("frames") || !root["frames"].is_array() ||
       root["frames"].empty())
        throw std::runtime_error(
            "Stereo camera replay frames must be a non-empty array"
        );

    std::set<std::string> ids;
    bool any_time = false;
    bool all_time = true;
    bool any_center = false;
    bool all_center = true;
    double previous_time = -INFINITY;
    for(size_t index = 0; index < root["frames"].size(); ++index)
    {
        const nlohmann::json& value = root["frames"][index];
        const std::string frame_path =
            "replay.frames[" + std::to_string(index) + "]";
        if(!value.is_object() || !value.contains("left") ||
           !value.contains("right"))
            throw std::runtime_error(
                frame_path + " must contain left and right views"
            );
        stereo_camera_replay_frame frame;
        frame.id = value.contains("id") ?
            require_string(value, "id", frame_path) : std::to_string(index);
        if(!ids.insert(frame.id).second)
            throw std::runtime_error(
                "Duplicate stereo camera replay frame id: " + frame.id
            );
        if(value.contains("scene_time_seconds"))
        {
            any_time = true;
            if(!value["scene_time_seconds"].is_number())
                throw std::runtime_error(
                    frame_path + ".scene_time_seconds must be a number"
                );
            const double time = value["scene_time_seconds"].get<double>();
            if(!std::isfinite(time) || time < 0.0 || time < previous_time)
                throw std::runtime_error(
                    frame_path + ".scene_time_seconds must be finite, "
                    "non-negative and monotonic"
                );
            frame.scene_time_seconds = time;
            previous_time = time;
        }
        else all_time = false;
        frame.eyes[0] = parse_view(value["left"], frame_path + ".left");
        frame.eyes[1] = parse_view(value["right"], frame_path + ".right");
        const vec3 left_origin = get_matrix_translation(
            inverse(frame.eyes[0].view)
        );
        const vec3 right_origin = get_matrix_translation(
            inverse(frame.eyes[1].view)
        );
        if(length(right_origin-left_origin) <= 1e-7f)
            throw std::runtime_error(
                frame_path + " left/right eye origins must be distinct"
            );
        if(value.contains("center"))
        {
            any_center = true;
            frame.center = parse_view(value["center"], frame_path + ".center");
        }
        else all_center = false;
        result.frames.push_back(std::move(frame));
    }
    if(any_time && !all_time)
        throw std::runtime_error(
            "scene_time_seconds must be present on every replay frame or none"
        );
    if(any_center && !all_center)
        throw std::runtime_error(
            "center must be present on every replay frame or none"
        );
    return result;
}

}
