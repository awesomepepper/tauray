#ifndef TAURAY_PBRT_HH
#define TAURAY_PBRT_HH

#include "imported_scene.hh"
#include "scene_assets.hh"
#include "scene.hh"

namespace tr
{

namespace pbrt
{
// Public for CPU-only tests and tooling. This performs complete parsing and
// validation without mutating a Tauray scene or creating GPU resources.
imported_scene parse(const std::string& path);
}

scene_assets load_pbrt(device_mask dev, scene& s, const std::string& path);

}

#endif
