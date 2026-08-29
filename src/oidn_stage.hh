#ifndef TAURAY_OIDN_STAGE_HH
#define TAURAY_OIDN_STAGE_HH

#include "dependency.hh"
#include "gbuffer.hh"

#include <memory>
#include <string>

namespace tr
{

// Spatial Intel Open Image Denoise stage for one ReSTIR view. The OIDN
// logical device is shared by all views rendered on the same Vulkan device,
// while each view owns a reusable RT filter and its staging/interoperability
// resources.
class oidn_stage
{
public:
    enum class device_type
    {
        AUTO,
        CPU,
        CUDA
    };

    enum class quality
    {
        FAST,
        BALANCED,
        HIGH
    };

    struct options
    {
        device_type device = device_type::AUTO;
        quality filter_quality = quality::BALANCED;
        std::string weights_path;
    };

    class shared_device;

    static std::shared_ptr<shared_device>
    create_device(device& dev, const options& opt);

    oidn_stage(
        device& dev,
        const gbuffer_target& features,
        std::shared_ptr<shared_device> oidn_device,
        const options& opt
    );
    ~oidn_stage();

    oidn_stage(const oidn_stage&) = delete;
    oidn_stage(oidn_stage&&) = delete;
    oidn_stage& operator=(const oidn_stage&) = delete;
    oidn_stage& operator=(oidn_stage&&) = delete;

    dependencies run(dependencies deps);
    bool uses_cuda() const;

private:
    struct impl;
    std::unique_ptr<impl> state;
};

}

#endif
