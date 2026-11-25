#ifndef TAURAY_SSC_STAGE_HH
#define TAURAY_SSC_STAGE_HH

#include "camera.hh"
#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "render_target.hh"
#include "rt_common.hh"
#include "rt_pipeline.hh"
#include "stage.hh"
#include "texture.hh"
#include "timer.hh"

#include <array>
#include <cstdint>
#include <optional>

namespace tr
{

class scene_stage;

class ssc_stage: public single_device_stage
{
public:
    enum class trace_mode: uint32_t
    {
        SINGLE = 0,
        MULTI = 1,
        ADAPTIVE = 2
    };

    enum class shade_mode: uint32_t
    {
        SINGLE = 0,
        MULTI = 1,
        ADAPTIVE = 2
    };

    enum class reprojection_mode: uint32_t
    {
        SINGLE_PASS = 0,
        TWO_PASS = 1
    };

    enum class worklist_mode: uint32_t
    {
        DIRECT = 0,
        EXPLICIT = 1
    };

    enum class spatial_mode: uint32_t
    {
        RESTIR = 0,
        BASELINE_LATTICE = 1,
        BASELINE_LATTICE_ADAPTIVE = 2
    };

    enum class history_reset_reason: uint32_t
    {
        HARD = 0,
        RADIANCE_ONLY = 1,
        RESERVOIR_ONLY = 2
    };

    struct options
    {
        // Stable Sample Caching controls. Defaults match the paper.
        uint32_t slots = 12;
        float target_density = 4.0f;
        float density_tolerance = 1.0f;
        trace_mode tracing = trace_mode::ADAPTIVE;
        shade_mode shading = shade_mode::ADAPTIVE;
        // 1.0 means one shading invocation per output pixel in expectation.
        float shading_rate = 0.70f;
        reprojection_mode reprojection = reprojection_mode::TWO_PASS;
        // Zero means an unbounded running average.
        float max_sample_history = 0.0f;
        float visibility_epsilon = 1e-3f;
        float edge_epsilon = 5e-3f;
        bool debug_stats = false;

        // SSC-ReSTIR V1 is deliberately opt-in so the paper-fidelity SSC
        // renderer keeps its original scheduling and reconstruction contract.
        bool restir_v1 = false;
        worklist_mode worklist = worklist_mode::EXPLICIT;
        spatial_mode spatial = spatial_mode::BASELINE_LATTICE_ADAPTIVE;
        uint32_t baseline_size = 3;
        bool material_feedback = true;
        uint32_t spatial_samples = 4;
        uint32_t adaptive_spatial_samples = 2;
        uint32_t adaptive_max_probes = 8;
        bool reservoir_age_telemetry = false;

        // Hybrid ReSTIR controls. The V1 renderer always selects the hybrid
        // shift mapping; these values mirror the shared ReSTIR CLI options.
        uint32_t canonical_samples = 1;
        float max_confidence = 16.0f;
        float reconnection_scale = 2.0f;
        float min_spatial_search_radius = 1.0f;
        float max_spatial_search_radius = 32.0f;
        bool spatial_sample_oriented_disk = true;

        // Path tracing and camera controls shared with Tauray's path tracer.
        float min_ray_dist = 1e-3f;
        uint32_t max_bounces = 2;
        float indirect_clamping = 0.0f;
        float film_radius = 0.5f;
        float russian_roulette_delta = 0.0f;
        float regularization_gamma = 0.0f;
        bool hide_lights = false;
        bool use_shadow_terminator_fix = false;
        uint32_t rng_seed = 0;
        int camera_index = 0;
        uint32_t view_count = 1;
        camera::projection_type projection = camera::PERSPECTIVE;

        light_sampling_weights sampling_weights;
        multiple_importance_sampling_mode mis_mode =
            multiple_importance_sampling_mode::MIS_POWER_HEURISTIC;
        bounce_sampling_mode bounce_mode = bounce_sampling_mode::MATERIAL;
        tri_light_sampling_mode tri_light_mode =
            tri_light_sampling_mode::HYBRID;
    };

    struct cache_view
    {
        render_target mask;
        render_target first_hit;
        render_target radiance;
    };

    ssc_stage(
        device& dev,
        scene_stage& ss,
        const gbuffer_target& output_target,
        const options& opt
    );

    // Compatibility hook for renderer-wide accumulation resets. SSC keeps its
    // temporal cache and internal sequence progressing; use invalidate_history
    // for an actual discontinuity.
    void reset_accumulation(bool reset_sample_counter = true);
    // Explicit invalidation for callers that know the scene history is
    // discontinuous. HARD starts the next frame from an empty cache, whereas
    // RADIANCE_ONLY retains sample ownership/first hits and clears radiance
    // accumulation counts.
    void invalidate_history(history_reset_reason reason);

    const render_target& get_output() const;
    // RGB stores the c_s-weighted second raw radiance moment; alpha stores
    // the total effective sample count sum(c_s) for the resolved pixel.
    render_target get_moments() const;
    render_target get_stable_depth() const;
    render_target get_stable_hit() const;
    cache_view get_current_cache() const;
    // Record an explicit shader-write -> shader-read dependency for the
    // immutable cache view returned by get_current_cache(). Downstream stages
    // must write to separate outputs rather than modifying these images.
    void record_cache_read_barrier(vk::CommandBuffer cmd) const;
    int get_camera_index() const;

protected:
    void update(uint32_t frame_index) override;

private:
    friend class ssc_stereo_stage;

    struct cache_textures
    {
        std::optional<texture> mask;
        std::optional<texture> first_hit;
        std::optional<texture> radiance;
        // Four 16-byte fields per reservoir. Fixed slot tiles are followed by
        // optional rows for compact spatial results.
        std::optional<texture> reservoir_ris;
        std::optional<texture> reservoir_reconnection;
        std::optional<texture> reservoir_radiance;
        std::optional<texture> reservoir_rng;
        std::optional<texture> last_reservoir_update_frame;
    };

    void init_pipelines(uint32_t dense_rows);
    void clear_uint_texture(
        vk::CommandBuffer cmd,
        const texture& tex,
        const std::array<uint32_t, 4>& value
    );
    void barrier(
        vk::CommandBuffer cmd,
        const texture& tex,
        vk::AccessFlags before,
        vk::AccessFlags after
    ) const;
    void barrier_cache(
        vk::CommandBuffer cmd,
        const cache_textures& cache,
        vk::AccessFlags before,
        vk::AccessFlags after
    ) const;
    void buffer_barrier(
        vk::CommandBuffer cmd,
        vk::Buffer buffer,
        vk::AccessFlags before,
        vk::AccessFlags after,
        vk::PipelineStageFlags before_stage =
            vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlags after_stage =
            vk::PipelineStageFlagBits::eAllCommands
    );
    void bind_reservoirs(
        push_descriptor_set& set, const cache_textures& input, const cache_textures& output
    );
    void bind_debug_stats(push_descriptor_set& set);
    void consume_debug_stats(uint32_t frame_index);
    void record_reproject(vk::CommandBuffer cmd);
    void record_reproject_copy(vk::CommandBuffer cmd);
    void record_primary_depth(vk::CommandBuffer cmd);
    void record_primary_slope(vk::CommandBuffer cmd);
    void record_primary_analysis(vk::CommandBuffer cmd);
    void record_first_hit(vk::CommandBuffer cmd);
    void record_shade_histogram(vk::CommandBuffer cmd);
    void record_shade_threshold(vk::CommandBuffer cmd);
    void record_shade_mask(vk::CommandBuffer cmd);
    void record_shade_finalize(vk::CommandBuffer cmd);
    void record_shade(vk::CommandBuffer cmd);
    void record_restir_phase_a(vk::CommandBuffer cmd);
    void record_restir_spatial(vk::CommandBuffer cmd);
    void record_fallback(vk::CommandBuffer cmd);
    void record_resolve(vk::CommandBuffer cmd);

    scene_stage* scene_data;
    gbuffer_target gbuffer_output;
    render_target output_target;
    options opt;

    cache_textures cache[2];
    uint32_t cache_parity = 0;
    uint32_t sample_index = 0;
    uint64_t valid_history_frame = UINT64_MAX;
    bool pending_hard_reset = false;
    bool pending_radiance_reset = false;
    bool pending_reservoir_reset = false;
    bool history_valid_this_frame = false;

    // Transient, full-resolution resources.
    std::optional<texture> reprojection_owner;
    std::optional<texture> primary_depth_min;
    std::optional<texture> primary_depth_max;
    std::optional<texture> primary_depth_slope;
    std::optional<texture> primary_analysis;
    std::optional<texture> geometry_risk_mask;
    std::optional<texture> new_visible_mask;
    std::optional<texture> shading_histogram;
    std::optional<texture> shading_threshold;
    std::array<std::optional<texture>, 2> shading_importance_min;
    std::array<std::optional<texture>, 2> shading_importance_max;
    std::optional<texture> shade_mask;
    std::optional<texture> lattice_ranges;
    std::optional<texture> lattice_offsets;
    vkm<vk::Buffer> shade_worklist;
    vkm<vk::Buffer> shade_worklist_state;
    bool compact_shading = false;
    uint32_t shade_worklist_capacity = 0u;
    // Number of display-sized tiles per row in the 2D reservoir atlas.
    // A grid avoids exceeding maxImageDimension2D at common slot counts.
    uint32_t reservoir_atlas_columns = 1u;

    // GPU diagnostics are compiled and allocated only when debug_stats is
    // enabled. Download buffers follow the context frame ring so the host can
    // consume a completed slot without introducing an additional wait.
    vkm<vk::Buffer> debug_stats_buffer;
    std::array<
        vkm<vk::Buffer>, MAX_FRAMES_IN_FLIGHT
    > debug_stats_download;
    struct debug_stats_slot
    {
        uint64_t submitted_frame = 0u;
        bool history_valid = false;
        bool pending = false;
    };
    std::array<
        debug_stats_slot, MAX_FRAMES_IN_FLIGHT
    > debug_stats_slots;

    // Persistent resolve products used by the optional stereo stage.
    std::optional<texture> moments;
    std::optional<texture> stable_depth;
    std::optional<texture> stable_hit;

    compute_pipeline reproject;
    push_descriptor_set reproject_set;
    compute_pipeline reproject_copy;
    push_descriptor_set reproject_copy_set;
    compute_pipeline primary_depth_pipeline;
    push_descriptor_set primary_depth_set;
    compute_pipeline primary_slope_pipeline;
    push_descriptor_set primary_slope_set;
    compute_pipeline primary_analysis_pipeline;
    push_descriptor_set primary_analysis_set;
    rt_pipeline first_hit;
    push_descriptor_set first_hit_set;
    compute_pipeline shade_histogram_pipeline;
    push_descriptor_set shade_histogram_set;
    compute_pipeline shade_threshold_pipeline;
    push_descriptor_set shade_threshold_set;
    compute_pipeline shade_mask_pipeline;
    push_descriptor_set shade_mask_set;
    compute_pipeline shade_finalize_pipeline;
    push_descriptor_set shade_finalize_set;
    rt_pipeline shade;
    push_descriptor_set shade_set;
    rt_pipeline restir_phase_a;
    push_descriptor_set restir_phase_a_set;
    bool parallel_spatial = false;
    bool packed_reservoirs = false;
    compute_pipeline spatial_compute;
    rt_pipeline restir_spatial;
    push_descriptor_set restir_spatial_set;
    rt_pipeline fallback;
    push_descriptor_set fallback_set;
    compute_pipeline resolve;
    push_descriptor_set resolve_set;

    timer stage_timer;
    timer reproject_timer;
    timer owner_timer;
    timer copy_timer;
    timer primary_timer;
    timer shade_timer;
    timer schedule_timer;
    timer phase_a_timer;
    timer spatial_timer;
    timer resolve_timer;
};

class ssc_stereo_stage: public single_device_stage
{
public:
    struct options
    {
        float sharpness = 0.0f;
        float depth_epsilon = 1e-2f;
        // Enables debug-only cache integrity, failure fallback, and
        // left/right symmetry validation. The normal fusion path does not
        // allocate these resources or record the additional dispatches.
        bool debug_stats = false;
    };

    ssc_stereo_stage(
        device& dev,
        scene_stage& ss,
        const ssc_stage& left,
        const ssc_stage& right,
        render_target left_output,
        render_target right_output,
        const options& opt = {}
    );

protected:
    void update(uint32_t frame_index) override;

private:
    void consume_debug_stats(uint32_t frame_index);

    scene_stage* scene_data;
    const ssc_stage* left;
    const ssc_stage* right;
    render_target output[2];
    options opt;

    compute_pipeline blend;
    push_descriptor_set blend_set;
    compute_pipeline cache_hash;
    push_descriptor_set cache_hash_set;
    compute_pipeline validate;
    push_descriptor_set validate_set;

    vkm<vk::Buffer> debug_stats_buffer;
    std::array<
        vkm<vk::Buffer>, MAX_FRAMES_IN_FLIGHT
    > debug_stats_download;
    struct debug_stats_slot
    {
        uint64_t submitted_frame = 0u;
        bool pending = false;
    };
    std::array<
        debug_stats_slot, MAX_FRAMES_IN_FLIGHT
    > debug_stats_slots;

    timer stage_timer;
};

}

#endif
