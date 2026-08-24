#include "feature_stage.hh"
#include "scene_stage.hh"
#include "environment_map.hh"

namespace
{
using namespace tr;

struct push_constant_buffer
{
    vec4 default_value;
    float min_ray_dist;
};

static_assert(sizeof(push_constant_buffer) <= 128);

}

namespace tr
{

feature_stage::feature_stage(
    device& dev,
    scene_stage& ss,
    const gbuffer_target& output_target,
    const options& opt
):  rt_camera_stage(dev, ss, output_target, opt),
    desc(dev),
    gfx(dev),
    opt(opt)
{
    std::string feature;
    switch(opt.feat)
    {
    default:
    case feature_stage::ALBEDO:
        feature = "mat.albedo";
        break;
    case feature_stage::WORLD_NORMAL:
        feature = "vec4(v.mapped_normal, 1)";
        break;
    case feature_stage::WORLD_FLAT_NORMAL:
        feature = "vec4(v.hard_normal, 1)";
        break;
    case feature_stage::VIEW_NORMAL:
        feature = "vec4((cam.view * vec4(v.mapped_normal, 0)).xyz, 1)";
        break;
    case feature_stage::WORLD_POS:
        feature = "vec4(v.pos, 1)";
        break;
    case feature_stage::VIEW_POS:
        feature = "cam.view * vec4(v.pos, 1)";
        break;
    case feature_stage::DISTANCE:
        feature = "vec4(vec3(gl_HitTEXT), 1)";
        break;
    case feature_stage::WORLD_MOTION:
        feature = "vec4(v.pos-v.prev_pos, 1)";
        break;
    case feature_stage::VIEW_MOTION:
        feature = "vec4((cam.view * vec4(v.pos, 1) - prev_cam.view * vec4(v.prev_pos, 1)).xyz, 1)";
        break;
    case feature_stage::SCREEN_MOTION:
        feature = "vec4(get_camera_projection(prev_cam, v.prev_pos), 1)";
        break;
    case feature_stage::INSTANCE_ID:
        feature = "vec4(gl_InstanceID, gl_PrimitiveID, 0, 1)";
        break;
    case feature_stage::MATERIAL:
        feature =
            "vec4(mat.metallic, mat.roughness, mat.transmittance, mat.ior_out)";
        break;
    case feature_stage::GBUFFER_MATERIAL:
        // Match pack_gbuffer_material exactly so offline midpoint geometry and
        // synchronous eye captures share one channel contract.
        feature =
            "vec4(mat.metallic, mat.roughness, "
            "0.25 * mat.ior_out / mat.ior_in, mat.transmittance)";
        break;
    case feature_stage::SURFACE_KEY:
        // The headless output path is floating point. Split both uint32 key
        // components into exactly representable 16-bit words so analysis can
        // reconstruct the same flattened instance/primitive identity used by
        // the v2.1 raster G-buffer without losing high bits.
        feature =
            "vec4("
            "float(uint(instance_id) & 0xffffu), "
            "float(uint(instance_id) >> 16u), "
            "float(uint(gl_PrimitiveID) & 0xffffu), "
            "float(uint(gl_PrimitiveID) >> 16u))";
        break;
    }
    std::map<std::string, std::string> defines;
    rt_camera_stage::get_common_defines(defines);
    defines["FEATURE"] = feature;

    rt_shader_sources src = {
        {"shader/rt_feature.rgen", defines},
        {
            {
                vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup,
                {"shader/rt_feature.rchit", defines},
                {"shader/rt_feature.rahit"}
            }
        },
        {{"shader/rt_feature.rmiss"}}
    };
    desc.add(src);
    gfx.init(src, {&desc, &ss.get_descriptors()});
}

void feature_stage::record_command_buffer_pass(
    vk::CommandBuffer cb,
    uint32_t /*frame_index*/,
    uint32_t /*pass_index*/,
    uvec3 expected_dispatch_size,
    bool
){
    gfx.bind(cb);
    get_descriptors(desc);
    gfx.push_descriptors(cb, desc, 0);
    gfx.set_descriptors(cb, ss->get_descriptors(), 0, 1);

    push_constant_buffer control;
    control.default_value = opt.default_value;
    control.min_ray_dist = opt.min_ray_dist;

    gfx.push_constants(cb, control);
    gfx.trace_rays(cb, expected_dispatch_size);
}

}
