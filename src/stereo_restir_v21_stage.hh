#ifndef TAURAY_STEREO_RESTIR_V21_STAGE_HH
#define TAURAY_STEREO_RESTIR_V21_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "restir_stage.hh"
#include "sampler.hh"
#include "stage.hh"
#include "texture.hh"
#include "timer.hh"

#include <fstream>

namespace tr
{

class scene_stage;

// Same-frame, target-driven cross-eye reuse for two immutable native ReSTIR
// fields. This stage deliberately owns its fused reservoirs so that they can
// never alias the native temporal ping-pong storage.
class stereo_restir_v21_stage: public single_device_stage
{
public:
    struct options
    {
        restir_stage::options native;
        bool stereo_reuse = true;
        bool reverse_fusion_order = false; // Determinism regression hook.
        // Statistics are completely disabled (including GPU allocations and
        // shader instrumentation) when this is empty.
        std::string stats_output;
        // Optional directory for one uint32 status mask per eye and frame.
        // This enables only the readback required by the masks; shader
        // counters remain disabled unless stats_output is also set.
        std::string status_output;
        uint32_t global_seed = 0;
        // CPU diagnostics only. This value is deliberately never sent to a
        // shader or used by correspondence/fusion.
        float recentering_distance = INFINITY;
    };

    struct fused_reservoir_view
    {
        const texture* ris_data = nullptr;
        const texture* reconnection_data = nullptr;
        const texture* reconnection_radiance = nullptr;
        const texture* rng_seeds = nullptr;
        const texture* correspondence = nullptr;
        const texture* status = nullptr;
        uvec2 size = uvec2(0);
    };

    stereo_restir_v21_stage(
        device& dev,
        scene_stage& scene_data,
        const gbuffer_target& left,
        const gbuffer_target& right,
        const restir_stage& left_native,
        const restir_stage& right_native,
        const options& opt
    );

    fused_reservoir_view get_fused_reservoir_view(unsigned eye) const noexcept;

    // Called after the context has completed all in-flight frames. Normal
    // frame-slot reuse drains statistics automatically; this drains the tail.
    void flush_statistics();

protected:
    void update(uint32_t frame_index) override;

private:
    struct fused_reservoir_textures
    {
        std::optional<texture> ris_data;
        std::optional<texture> reconnection_data;
        std::optional<texture> reconnection_radiance;
        std::optional<texture> rng_seeds;
    };

    void bind_correspondence_resources(
        push_descriptor_set& set,
        const gbuffer_target& target,
        const gbuffer_target& source,
        unsigned target_eye
    );
    void bind_fusion_resources(
        push_descriptor_set& set,
        const gbuffer_target& target,
        const gbuffer_target& source,
        const restir_stage& target_native,
        const restir_stage& source_native,
        unsigned target_eye
    );
    void dispatch_correspondence(
        vk::CommandBuffer cmd,
        uint32_t frame_index,
        unsigned target_eye
    );
    void dispatch_fusion(
        vk::CommandBuffer cmd,
        uint32_t frame_index,
        unsigned target_eye,
        bool hash_only = false
    );
    void dispatch_confidence_commit(
        vk::CommandBuffer cmd,
        unsigned target_eye
    );
    void dispatch_fallback_verification(
        vk::CommandBuffer cmd,
        uint32_t frame_index,
        unsigned target_eye,
        bool snapshot
    );

    void prepare_statistics(vk::CommandBuffer cmd, uint32_t frame_index);
    void record_statistics_readback(vk::CommandBuffer cmd, uint32_t frame_index);
    void consume_statistics(uint32_t frame_index);

    scene_stage* scene_data;
    gbuffer_target views[2];
    const restir_stage* native[2];
    options opt;

    compute_pipeline correspondence_pipeline;
    push_descriptor_set correspondence_set;
    compute_pipeline fusion_pipeline;
    push_descriptor_set fusion_set;
    compute_pipeline confidence_commit_pipeline;
    push_descriptor_set confidence_commit_set;
    compute_pipeline fallback_verification_pipeline;
    push_descriptor_set fallback_verification_set;
    sampler nearest_sampler;

    std::optional<texture> correspondence[2];
    std::optional<texture> status[2];
    fused_reservoir_textures fused[2];
    std::optional<texture> native_color_snapshot[2];

    // Counters 0..11 contain the mutually-exclusive outcome accounting,
    // 12..15 hash the immutable native reservoir and 16..19 hash the complete
    // fused reservoir. 20..22 independently verify invalid-pixel fallback;
    // 23 is reserved. Keeping all diagnostics in one per-frame readback makes
    // dispatch-order and bitwise fallback determinism directly testable.
    static constexpr uint32_t STAT_COUNTERS_PER_EYE = 24;
    struct statistics_slot
    {
        vkm<vk::Buffer> counters;
        vkm<vk::Buffer> status;
        vkm<vk::Buffer> depth;
        bool pending = false;
        uint32_t frame_number = 0;
        mat4 projection_inverse[2] = {mat4(1), mat4(1)};
    };
    statistics_slot statistics[MAX_FRAMES_IN_FLIGHT];
    std::ofstream statistics_output;
    size_t statistics_pixel_count = 0;

    timer stage_timer;
    timer correspondence_timer[2];
    timer fusion_timer[2];
};

}

#endif
