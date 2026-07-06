#ifndef TAURAY_SSC_STAGE_HH
#define TAURAY_SSC_STAGE_HH

#include "gbuffer.hh"
#include "stage.hh"
#include "texture.hh"
#include "rt_pipeline.hh"
#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "rt_common.hh"
#include "timer.hh"
#include "camera.hh"

namespace tr
{

class scene_stage;

class ssc_stage: public single_device_stage
{
public:
    enum sampling_mode
    {
        SINGLE_SAMPLING = 0,
        MULTI_SAMPLING = 1,
        ADAPTIVE_SAMPLING = 2
    };

    enum shading_mode
    {
        SINGLE_SHADING = 0,
        MULTI_SHADING = 1
    };

    struct options
    {
        float min_ray_dist = 1e-3f;
        float visibility_epsilon = 1e-3f;
        uint32_t max_bounces = 2;
        uint32_t layers = 8;
        sampling_mode sampling = ADAPTIVE_SAMPLING;
        shading_mode shading = SINGLE_SHADING;
        float target_density = 4.0f;
        float density_tolerance = 2.0f;
        float max_sample_history = 0.0f;
        uint32_t rng_seed = 0;
        int camera_index = 0;
        camera::projection_type projection = camera::PERSPECTIVE;

        light_sampling_weights sampling_weights;
        multiple_importance_sampling_mode mis_mode = multiple_importance_sampling_mode::MIS_POWER_HEURISTIC;
        bounce_sampling_mode bounce_mode = bounce_sampling_mode::MATERIAL;
        tri_light_sampling_mode tri_light_mode = tri_light_sampling_mode::HYBRID;
    };

    ssc_stage(
        device& dev,
        scene_stage& ss,
        render_target& output_target,
        const options& opt
    );

    void reset_accumulation(bool reset_sample_counter = true);

protected:
    void update(uint32_t frame_index) override;

private:
    struct cache_textures
    {
        std::optional<texture> mask;
        std::optional<texture> first_hit;
        std::optional<texture> radiance;
    };

    void init_pipelines();
    void clear_cache(vk::CommandBuffer cmd, cache_textures& cache);
    void barrier(
        vk::CommandBuffer cmd,
        const texture& tex,
        vk::AccessFlags before,
        vk::AccessFlags after
    );
    void barrier_cache(
        vk::CommandBuffer cmd,
        cache_textures& cache,
        vk::AccessFlags before,
        vk::AccessFlags after
    );
    void record_reproject(vk::CommandBuffer cmd);
    void record_first_hit(vk::CommandBuffer cmd);
    void record_shade(vk::CommandBuffer cmd);
    void record_resolve(vk::CommandBuffer cmd);

    scene_stage* scene_data;
    render_target output_target;
    options opt;

    cache_textures cache[2];
    uint32_t cache_parity = 0;
    uint32_t sample_index = 0;
    uint64_t valid_history_frame = UINT64_MAX;

    compute_pipeline reproject;
    push_descriptor_set reproject_set;
    rt_pipeline first_hit;
    push_descriptor_set first_hit_set;
    rt_pipeline shade;
    push_descriptor_set shade_set;
    compute_pipeline resolve;
    push_descriptor_set resolve_set;

    timer stage_timer;
    timer reproject_timer;
    timer first_hit_timer;
    timer shade_timer;
    timer resolve_timer;
};

}

#endif
