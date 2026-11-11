#ifndef TAURAY_SCF_LIVE_STAGE_HH
#define TAURAY_SCF_LIVE_STAGE_HH
#include "dependency.hh"
#include "gbuffer.hh"
#include "scene.hh"
#include <memory>

namespace tr
{
// Experimental Linux PyTorch adapter. An explicit socket environment variable
// enables it; ordinary rendering and frozen training snapshots are unaffected.
class scf_live_stage
{
public:
    scf_live_stage(device& dev, gbuffer_target features, const char* socket_path);
    ~scf_live_stage();
    void set_scene(scene* s);
    dependencies run(dependencies deps);
private:
    struct impl;
    std::unique_ptr<impl> p;
};
}
#endif
