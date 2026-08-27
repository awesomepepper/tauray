#ifndef TAURAY_STEREO_CAMERA_REPLAY_HH
#define TAURAY_STEREO_CAMERA_REPLAY_HH

#include "math.hh"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace tr
{

inline constexpr const char* STEREO_CAMERA_REPLAY_SCHEMA =
    "tauray.stereo-camera-replay.v1";

struct stereo_camera_replay_view
{
    mat4 projection = mat4(1.0f);
    mat4 view = mat4(1.0f);
};

struct stereo_camera_replay_frame
{
    std::string id;
    std::optional<double> scene_time_seconds;
    std::array<stereo_camera_replay_view, 2> eyes;
    std::optional<stereo_camera_replay_view> center;
};

struct stereo_camera_replay_data
{
    std::string schema;
    std::string rig_id;
    std::string trajectory_id;
    std::vector<stereo_camera_replay_frame> frames;
};

stereo_camera_replay_data load_stereo_camera_replay(const std::string& path);

}

#endif
