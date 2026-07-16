#ifndef TAURAY_STEREO_RESTIR_V2_FUSION_STAGE_HH
#define TAURAY_STEREO_RESTIR_V2_FUSION_STAGE_HH

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "gbuffer.hh"
#include "sampler.hh"
#include "stage.hh"
#include "stereo_restir_v2_native_stage.hh"
#include "texture.hh"
#include "timer.hh"

namespace tr
{

class scene_stage;

class stereo_restir_v2_fusion_stage: public single_device_stage
{
public:
    enum reconnection_criterion
    {
        LEGACY_HYBRID = 0
    };

    struct options
    {
        bool stereo_reuse = true;
        reconnection_criterion reconnect = LEGACY_HYBRID;
    };

    stereo_restir_v2_fusion_stage(
        device& dev,
        scene_stage& scene_data,
        stereo_restir_v2_native_stage& left_native,
        stereo_restir_v2_native_stage& right_native,
        const gbuffer_target& left_gbuffer,
        const gbuffer_target& right_gbuffer,
        const options& opt
    );

protected:
    void update(uint32_t frame_index) override;

private:
    scene_stage* scene_data;
    stereo_restir_v2_native_stage* left_native;
    stereo_restir_v2_native_stage* right_native;
    gbuffer_target left_gbuffer;
    gbuffer_target right_gbuffer;
    options opt;

    compute_pipeline fusion;
    push_descriptor_set fusion_set;
    sampler gbuffer_sampler;
    texture pair_lineage;
    timer stage_timer;
};

}

#endif
