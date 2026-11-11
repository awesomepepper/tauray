#ifndef TAURAY_STEREO_RESTIR_V21_RENDERER_HH
#define TAURAY_STEREO_RESTIR_V21_RENDERER_HH

#include "context.hh"
#include "envmap_stage.hh"
#include "gbuffer.hh"
#include "gbuffer_copy_stage.hh"
#include "raster_stage.hh"
#include "renderer.hh"
#include "restir_stage.hh"
#include "scene_stage.hh"
#include "stereo_oidn_capture_stage.hh"
#include "scf_live_stage.hh"
#include <fstream>
#include "stereo_restir_v21_stage.hh"
#include "taa_stage.hh"
#include "tonemap_stage.hh"
#include "wskp_stage.hh"

namespace tr
{

class stereo_restir_v21_renderer: public renderer
{
public:
    struct options
    {
        scene_stage::options scene_options;
        restir_stage::options restir_options;
        std::optional<stereo_oidn_capture_stage::options> capture_options;
        std::optional<wskp_stage::options> wskp_options;
        std::optional<taa_stage::options> taa_options;
        tonemap_stage::options tonemap_options;
        shadow_map_filter sm_filter;
        bool stereo_reuse = true;
        std::string stats_output;
        std::string status_output;
        uint32_t global_seed = 0;
        // Used only for CPU-side statistics binning. It is never forwarded to
        // a GPU descriptor or push constant.
        float recentering_distance = INFINITY;
    };

    stereo_restir_v21_renderer(context& ctx, const options& opt);
    ~stereo_restir_v21_renderer() override;
    stereo_restir_v21_renderer(const stereo_restir_v21_renderer&) = delete;
    stereo_restir_v21_renderer(stereo_restir_v21_renderer&&) = delete;

    void set_scene(scene* s) override;
    void render() override;
    void reset_accumulation(bool reset_sample_counter) override;

private:
    void validate_stereo_scene(scene& s) const;

    context* ctx;
    device* render_device;
    options opt;

    std::optional<scene_stage> scene_update;
    gbuffer_texture current_gbuffer;
    gbuffer_texture previous_gbuffer;

    struct per_view_stages
    {
        std::optional<envmap_stage> envmap;
        std::optional<raster_stage> gbuffer_rasterizer;
        std::optional<restir_stage> restir;
        std::optional<gbuffer_copy_stage> copy;
    };
    per_view_stages per_view[2];
    gbuffer_target view_buffers[2];
    std::optional<stereo_restir_v21_stage> stereo;
    std::optional<stereo_oidn_capture_stage> capture;
    std::optional<scf_live_stage> scf_live;
    std::ofstream frame_timing;
    uint64_t timing_frame = 0;
    std::optional<wskp_stage> wskp;
    std::optional<texture> taa_input_target;
    std::optional<tonemap_stage> tonemap;
    std::optional<taa_stage> taa;
};

}

#endif
