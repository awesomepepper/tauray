#ifndef TAURAY_MITSUBA_HH
#define TAURAY_MITSUBA_HH

#include "imported_scene.hh"
#include "scene_assets.hh"
#include "scene.hh"

namespace tr
{

namespace mitsuba
{
// Returns true only when the file is well-formed XML whose document root is
// <scene>. Detailed version/subset validation is performed by parse().
bool is_scene_xml(const std::string& path);

// CPU-only parsing and validation entry point used by tests and tooling.
imported_scene parse(const std::string& path);
}

scene_assets load_mitsuba(
    device_mask dev,
    scene& destination,
    const std::string& path,
    float output_aspect
);

}

#endif
