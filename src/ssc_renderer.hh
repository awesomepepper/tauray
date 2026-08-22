#ifndef TAURAY_SSC_RENDERER_HH
#define TAURAY_SSC_RENDERER_HH

#include "context.hh"
#include "gbuffer.hh"
#include "renderer.hh"
#include "post_processing_renderer.hh"
#include "scene_stage.hh"
#include "ssc_stage.hh"
#include <memory>
#include <optional>
#include <vector>

namespace tr
{

class ssc_stereo_stage;

class ssc_renderer: public renderer
{
public:
    enum class stereo_mode
    {
        AUTO,
        OFF
    };

    struct options
    {
        scene_stage::options scene_options;
        ssc_stage::options ssc_options;
        post_processing_renderer::options post_process;
        stereo_mode stereo = stereo_mode::AUTO;
        float stereo_sharpness = 0.0f;
        // Reuse the SSC renderer shell while enforcing the stricter V1
        // single-view/perspective contract in both construction and updates.
        bool restir_v1 = false;
    };

    ssc_renderer(context& ctx, const options& opt);
    ~ssc_renderer() override;
    ssc_renderer(const ssc_renderer& other) = delete;
    ssc_renderer(ssc_renderer&& other) = delete;

    void set_scene(scene* s) override;
    void render() override;
    void reset_accumulation(bool reset_sample_counter) override;

private:
    void validate_camera_configuration(scene& s) const;

    context* ctx;
    options opt;

    std::optional<scene_stage> scene_update;
    gbuffer_texture native_gbuffer;
    std::optional<gbuffer_texture> fused_gbuffer;

    struct per_view_stages
    {
        std::optional<ssc_stage> ssc;
    };

    std::vector<per_view_stages> per_view;
    std::unique_ptr<ssc_stereo_stage> stereo;
    std::optional<post_processing_renderer> post_processing;
    dependencies last_frame_deps;
    scene_stage::change_counters scene_changes{};
    bool scene_changes_initialized = false;
};

}

#endif
