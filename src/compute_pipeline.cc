#include "compute_pipeline.hh"
#include "misc.hh"
#include "log.hh"
#include <map>

namespace
{

#ifdef TAURAY_ENABLE_GPU_PROFILING
std::string pipeline_statistic_value(
    const vk::PipelineExecutableStatisticKHR& statistic
){
    switch(statistic.format)
    {
    case vk::PipelineExecutableStatisticFormatKHR::eBool32:
        return statistic.value.b32 ? "true" : "false";
    case vk::PipelineExecutableStatisticFormatKHR::eInt64:
        return std::to_string(statistic.value.i64);
    case vk::PipelineExecutableStatisticFormatKHR::eUint64:
        return std::to_string(statistic.value.u64);
    case vk::PipelineExecutableStatisticFormatKHR::eFloat64:
        return std::to_string(statistic.value.f64);
    }
    return "unknown";
}

void log_pipeline_statistics(
    tr::device& dev,
    vk::Pipeline pipeline,
    const std::string& debug_name
){
    if(
        !dev.has_pipeline_executable_properties ||
        debug_name.find("restir") == std::string::npos
    ) return;

    vk::PipelineInfoKHR pipeline_info(pipeline);
    uint32_t executable_count = 0;
    if(
        dev.logical.getPipelineExecutablePropertiesKHR(
            &pipeline_info, &executable_count, nullptr
        ) != vk::Result::eSuccess
    ) return;

    std::vector<vk::PipelineExecutablePropertiesKHR> properties(
        executable_count
    );
    if(
        dev.logical.getPipelineExecutablePropertiesKHR(
            &pipeline_info, &executable_count, properties.data()
        ) != vk::Result::eSuccess
    ) return;

    for(uint32_t i = 0; i < executable_count; ++i)
    {
        vk::PipelineExecutableInfoKHR executable_info(pipeline, i);
        uint32_t statistic_count = 0;
        if(
            dev.logical.getPipelineExecutableStatisticsKHR(
                &executable_info, &statistic_count, nullptr
            ) != vk::Result::eSuccess
        ) continue;

        std::vector<vk::PipelineExecutableStatisticKHR> statistics(
            statistic_count
        );
        if(
            dev.logical.getPipelineExecutableStatisticsKHR(
                &executable_info, &statistic_count, statistics.data()
            ) != vk::Result::eSuccess
        ) continue;

        TR_LOG(
            "GPU pipeline executable: ", debug_name, " / ",
            std::string(properties[i].name.data()), " (subgroup ",
            properties[i].subgroupSize, ")"
        );
        for(const auto& statistic: statistics)
        {
            TR_LOG(
                "  ", std::string(statistic.name.data()), " = ",
                pipeline_statistic_value(statistic), " (",
                std::string(statistic.description.data()), ")"
            );
        }
    }
}
#endif

}

namespace tr
{

compute_pipeline::compute_pipeline(device& dev)
:   basic_pipeline(dev, vk::PipelineBindPoint::eCompute)
{
}

void compute_pipeline::init(
    shader_source src,
    std::vector<tr::descriptor_set_layout*> layout
){
    basic_pipeline::init(get_push_constant_ranges(src), layout);
    if(src.data.empty())
        throw std::runtime_error("The shader source code is missing!");

    vkm<vk::ShaderModule> comp(*dev, dev->logical.createShaderModule({
        {}, src.data.size() * sizeof(uint32_t), src.data.data()
    }));

    vk::PipelineCreateFlags pipeline_flags{};
#ifdef TAURAY_ENABLE_GPU_PROFILING
    if(dev->has_pipeline_executable_properties)
        pipeline_flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
#endif
    vk::ComputePipelineCreateInfo pipeline_info(
        pipeline_flags, {{}, vk::ShaderStageFlagBits::eCompute, comp, "main"},
        pipeline_layout, {}, 0
    );

    pipeline = vkm(*dev, dev->logical.createComputePipeline(dev->pp_cache, pipeline_info).value);
#ifdef TAURAY_ENABLE_GPU_PROFILING
    if(!src.debug_name.empty())
        set_debug_object_name(*dev, *pipeline, src.debug_name.c_str());
    log_pipeline_statistics(*dev, *pipeline, src.debug_name);
#endif
}

}
