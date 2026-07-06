#ifndef TAURAY_SSC_RENDERER_HH
#define TAURAY_SSC_RENDERER_HH

#include "context.hh"
#include "gbuffer.hh"
#include "renderer.hh"
#include "scene_stage.hh"
#include "ssc_stage.hh"
#include "tonemap_stage.hh"

namespace tr
{

class ssc_renderer: public renderer
{
public:
    struct options
    {
        scene_stage::options scene_options;
        ssc_stage::options ssc_options;
        tonemap_stage::options tonemap_options;
    };

    ssc_renderer(context& ctx, const options& opt);
    ssc_renderer(const ssc_renderer& other) = delete;
    ssc_renderer(ssc_renderer&& other) = delete;

    void set_scene(scene* s) override;
    void render() override;
    void reset_accumulation(bool reset_sample_counter) override;

private:
    context* ctx;
    options opt;

    std::optional<scene_stage> scene_update;
    gbuffer_texture current_gbuffer;

    struct per_view_stages
    {
        std::optional<ssc_stage> ssc;
    };

    std::vector<per_view_stages> per_view;
    std::optional<tonemap_stage> tonemap;
    dependencies last_frame_deps;
};

}

#endif
