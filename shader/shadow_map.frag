#version 450
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_GOOGLE_include_directive : enable

#include "shadow_map_common.glsl"

layout(location = 0) in vec2 in_uv;

void main()
{
    instance o = instances.o[control.instance_id];
    bool alpha_mask = material_is_alpha_mask(o.mat);
    if(alpha_mask || control.alpha_clip < 1.0f)
    {
        float alpha = o.mat.albedo_factor.a;
        if(o.mat.albedo_tex_id >= 0)
            alpha *= texture(textures[nonuniformEXT(o.mat.albedo_tex_id)], in_uv).a;
        if(alpha_mask ? material_coverage(o.mat, alpha) == 0.0f :
            alpha < control.alpha_clip)
            discard;
    }
}
