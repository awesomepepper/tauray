#ifndef TAURAY_NRD_STAGE_HH
#define TAURAY_NRD_STAGE_HH

#include "stage.hh"
#include "gbuffer.hh"
#include <memory>

namespace tr
{

class scene_stage;

// NVIDIA NRD adapter for the demodulated ReSTIR PT output. Each instance owns
// one independent temporal history and therefore corresponds to exactly one
// view on one Vulkan device.
class nrd_stage: public single_device_stage
{
public:
    struct options
    {
        float denoising_range = 500000.0f;
        uint32_t max_history_frames = 30;
        bool validation = false;
    };

    nrd_stage(
        device& dev,
        scene_stage& scene,
        const gbuffer_target& input,
        uint32_t camera_index,
        const options& opt
    );
    ~nrd_stage();

    nrd_stage(const nrd_stage&) = delete;
    nrd_stage(nrd_stage&&) = delete;

    void reset_accumulation();

protected:
    void update(uint32_t frame_index) override;

private:
    struct state;
    std::unique_ptr<state> data;
};

}

#endif
