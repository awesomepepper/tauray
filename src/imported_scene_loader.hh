#ifndef TAURAY_IMPORTED_SCENE_LOADER_HH
#define TAURAY_IMPORTED_SCENE_LOADER_HH

#include "imported_scene.hh"
#include "scene_assets.hh"
#include "scene.hh"

namespace tr
{

struct imported_scene_load_options
{
    std::string format_name;
    std::string entity_prefix;
    float output_aspect = 1.0f;
};

// Converts a fully parsed, CPU-only scene into Tauray entities and GPU assets.
// Parsing and format-specific validation must have completed before this call.
scene_assets load_imported_scene(
    device_mask dev,
    scene& destination,
    const imported_scene& source,
    const imported_scene_load_options& options
);

[[noreturn]] void imported_scene_error(
    const imported_source_location& source,
    const std::string& message
);

}

#endif
