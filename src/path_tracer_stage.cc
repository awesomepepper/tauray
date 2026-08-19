#include "path_tracer_stage.hh"
#include "scene_stage.hh"
#include "misc.hh"
#include "environment_map.hh"

#include <cmath>
#include <stdexcept>

namespace
{
using namespace tr;

struct push_constant_buffer
{
    uint32_t samples;
    uint32_t previous_samples;
    float min_ray_dist;
    float indirect_clamping;
    float film_radius;
    float russian_roulette_delta;
    int antialiasing;
    float regularization_gamma;
};

// The minimum maximum size for push constant buffers is 128 bytes in vulkan.
static_assert(sizeof(push_constant_buffer) <= 128);

unsigned get_path_tracer_pass_count(const path_tracer_stage::options& opt)
{
    if(opt.samples_per_pixel <= 0 || opt.samples_per_pass <= 0)
        throw std::invalid_argument(
            "Path tracing sample counts must be positive."
        );
    if(opt.samples_per_pixel % opt.samples_per_pass != 0)
        throw std::invalid_argument(
            "Path tracing samples_per_pixel must be divisible by samples_per_pass."
        );
    return unsigned(opt.samples_per_pixel / opt.samples_per_pass);
}

}

namespace tr
{

path_tracer_stage::path_tracer_stage(
    device& dev,
    scene_stage& ss,
    const gbuffer_target& output_target,
    const options& opt
    ):  rt_camera_stage(
        dev, ss, output_target, opt, "path tracing",
        get_path_tracer_pass_count(opt)
    ),
    desc(dev),
    gfx(dev),
    opt(opt),
    use_temporal_tables(bool(output_target.screen_motion))
{
    if(this->opt.max_ray_depth < 1)
        throw std::invalid_argument(
            "Path tracing requires max_ray_depth to be at least one."
        );
    if(!std::isfinite(this->opt.min_ray_dist) ||
       this->opt.min_ray_dist < 0.0f ||
       this->opt.min_ray_dist >= 1e18f)
        throw std::invalid_argument(
            "Path tracing min_ray_dist must be finite, non-negative and "
            "smaller than the renderer's maximum ray distance."
        );
    if(!std::isfinite(this->opt.film_radius) ||
       this->opt.film_radius < 0.0f ||
       !std::isfinite(this->opt.indirect_clamping) ||
       this->opt.indirect_clamping < 0.0f ||
       !std::isfinite(this->opt.regularization_gamma) ||
       this->opt.regularization_gamma < 0.0f)
    {
        throw std::invalid_argument(
            "Path tracing filter, clamping and regularization values must be finite and non-negative."
        );
    }
    if(!std::isfinite(this->opt.russian_roulette_delta) ||
       (this->opt.russian_roulette_delta != 0.0f &&
        this->opt.russian_roulette_delta <= 1.0f))
    {
        throw std::invalid_argument(
            "Path tracing Russian roulette delta must be zero or finite and greater than one."
        );
    }
    if(this->opt.active_viewport_count == 0 ||
       output_target.get_size() == uvec2(0) ||
       output_target.get_layer_count() < this->opt.active_viewport_count)
    {
        throw std::invalid_argument(
            "Path tracing requires a non-empty output with enough viewport layers."
        );
    }
    const uvec2 output_size = output_target.get_size();
    const unsigned output_layers = output_target.get_layer_count();
    output_target.visit([&](const render_target& attachment){
        if(attachment.size != output_size ||
           attachment.layer_count != output_layers ||
           attachment.msaa != vk::SampleCountFlagBits::e1)
        {
            throw std::invalid_argument(
                "Path tracing output attachments must have matching size/layers and no MSAA."
            );
        }
    });

    shader_source pl_rint("shader/rt_common_point_light.rint");
    shader_source shadow_chit("shader/rt_common_shadow.rchit");
    std::map<std::string, std::string> defines;
    output_target.get_storage_image_format_defines(defines);
    defines["MAX_BOUNCES"] = std::to_string(opt.max_ray_depth);
    defines["SAMPLES_PER_PASS"] = std::to_string(opt.samples_per_pass);

    if(opt.russian_roulette_delta > 0)
        defines["USE_RUSSIAN_ROULETTE"];

    if(opt.use_shadow_terminator_fix)
        defines["USE_SHADOW_TERMINATOR_FIX"];

    if(opt.use_white_albedo_on_first_bounce)
        defines["USE_WHITE_ALBEDO_ON_FIRST_BOUNCE"];

    if(opt.strict_irradiance_only)
        defines["STRICT_IRRADIANCE_ONLY"];

    if(opt.hide_lights)
        defines["HIDE_LIGHTS"];

    if(opt.transparent_background)
        defines["USE_TRANSPARENT_BACKGROUND"];

    if(opt.regularization_gamma != 0.0f)
        defines["PATH_SPACE_REGULARIZATION"];

    if(opt.depth_of_field)
        defines["USE_DEPTH_OF_FIELD"];

#define TR_GBUFFER_ENTRY(name, ...)\
    if(output_target.name) defines["USE_"+to_uppercase(#name)+"_TARGET"];
    TR_GBUFFER_ENTRIES
#undef TR_GBUFFER_ENTRY

    add_defines(opt.sampling_weights, defines);
    add_defines(opt.film, defines);
    add_defines(opt.mis_mode, defines);
    add_defines(opt.bounce_mode, defines);
    add_defines(opt.tri_light_mode, defines);

    get_common_defines(defines);

    std::map<std::string, std::string> rgen_defines = defines;
    if(use_temporal_tables)
        rgen_defines["TEMPORAL_TABLE_SET"] = "2";

    rt_shader_sources src = {
        {"shader/path_tracer.rgen", rgen_defines},
        {
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                {"shader/rt_common.rchit", defines},
                {"shader/rt_common.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                shadow_chit,
                {"shader/rt_common_shadow.rahit", defines}
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                {"shader/rt_common_point_light.rchit", defines},
                {},
                pl_rint
            },
            {
                vk::RayTracingShaderGroupTypeKHR::eProceduralHitGroup,
                shadow_chit,
                {},
                pl_rint
            }
        },
        {
            {"shader/rt_common.rmiss", defines},
            {"shader/rt_common_shadow.rmiss", defines}
        }
    };
    desc.add(src);
    std::vector<descriptor_set_layout*> layouts = {
        &desc, &ss.get_descriptors()
    };
    if(use_temporal_tables)
        layouts.push_back(&ss.get_temporal_tables());
    gfx.init(src, layouts);
}

void path_tracer_stage::record_command_buffer_pass(
    vk::CommandBuffer cb,
    uint32_t,
    uint32_t pass_index,
    uvec3 expected_dispatch_size,
    bool first_in_command_buffer
){
    if(first_in_command_buffer)
    {
        gfx.bind(cb);
        get_descriptors(desc);
        gfx.push_descriptors(cb, desc, 0);
        gfx.set_descriptors(cb, ss->get_descriptors(), 0, 1);
        if(use_temporal_tables)
            gfx.set_descriptors(cb, ss->get_temporal_tables(), 0, 2);
    }

    push_constant_buffer control{};

    control.film_radius = opt.film_radius;
    control.russian_roulette_delta = opt.russian_roulette_delta;
    control.min_ray_dist = opt.min_ray_dist;
    control.indirect_clamping = opt.indirect_clamping;
    control.regularization_gamma = opt.regularization_gamma;

    control.previous_samples = pass_index * opt.samples_per_pass;
    control.samples = opt.samples_per_pass;
    control.antialiasing = opt.film != film_filter::POINT ? 1 : 0;

    gfx.push_constants(cb, control);
    gfx.trace_rays(cb, expected_dispatch_size);
}

}
