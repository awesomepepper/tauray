#ifndef STEREO_RESTIR_V2_CORE_GLSL
#define STEREO_RESTIR_V2_CORE_GLSL

#ifndef TR_RESTIR
#define TR_RESTIR pc.config
#endif

#define SHADOW_MAPPING_PARAMS pc.config.sm_params

layout(binding = 0) uniform sampler2D depth_or_position_tex;
layout(binding = 1) uniform sampler2D normal_tex;
layout(binding = 2) uniform sampler2D flat_normal_tex;
layout(binding = 3) uniform sampler2D albedo_tex;
layout(binding = 4) uniform sampler2D curvature_tex;
layout(binding = 5) uniform sampler2D material_tex;


layout(binding = 6, rgba32ui) readonly uniform uimage2D in_reservoir_ris_data_tex;
layout(binding = 7, rgba32ui) readonly uniform uimage2D in_reservoir_reconnection_data_tex;
layout(binding = 8, rgba32f) readonly uniform image2D in_reservoir_reconnection_radiance_tex;
layout(binding = 9, rgba32ui) readonly uniform uimage2D in_reservoir_rng_seeds_tex;

#ifndef STEREO_RESTIR_V2_READ_ONLY
layout(binding = 10, rgba32ui) uniform uimage2D out_reservoir_ris_data_tex;
layout(binding = 11, rgba32ui) uniform uimage2D out_reservoir_reconnection_data_tex;
layout(binding = 12, rgba32f) uniform image2D out_reservoir_reconnection_radiance_tex;
layout(binding = 13, rgba32ui) uniform uimage2D out_reservoir_rng_seeds_tex;
#endif

layout(binding = 30, rgba32ui) readonly uniform uimage2D in_reservoir_path_record_tex;
#ifndef STEREO_RESTIR_V2_READ_ONLY
layout(binding = 31, rgba32ui) uniform uimage2D out_reservoir_path_record_tex;
#endif

#define SH_INTERPOLATION_TRILINEAR
#include "alias_table.glsl"
#include "math.glsl"
#include "random_sampler.glsl"
#include "ggx.glsl"
#include "stereo_restir_v2_bsdf.glsl"
#include "spherical_harmonics.glsl"
#include "ray_cone.glsl"

#ifdef RESTIR_TEMPORAL
layout(binding = 14) uniform sampler2D prev_depth_or_position_tex;
layout(binding = 15) uniform sampler2D prev_normal_tex;
layout(binding = 16) uniform sampler2D prev_flat_normal_tex;
layout(binding = 17) uniform sampler2D prev_albedo_tex;
layout(binding = 18) uniform sampler2D prev_curvature_tex;
layout(binding = 19) uniform sampler2D prev_material_tex;
layout(binding = 20) uniform sampler2D motion_tex;

#include "temporal_tables.glsl"
#endif

#include "gbuffer.glsl"
#include "projection.glsl"

struct domain
{
    sampled_material mat;
    vec3 pos;
    mat3 tbn;
    vec3 flat_normal;
    vec3 view;
    vec3 tview;
    ray_cone rc;
    float primary_camera_distance;
};

void initialize_miss_domain(vec3 origin, inout domain d)
{
    d.pos = origin;
    d.tbn = mat3(1.0f);
    d.flat_normal = vec3(0.0f, 0.0f, 1.0f);
    d.view = vec3(0.0f, 0.0f, -1.0f);
    d.tview = vec3(0.0f, 0.0f, 1.0f);
    d.rc = ray_cone(0.0f, 0.0f);
    d.primary_camera_distance = 0.0f;
}

sampled_material get_material(ivec2 p)
{
    sampled_material mat = sample_gbuffer_material(
        albedo_tex, material_tex, p
    );
    return mat;
}

vec3 sample_restir_normal(sampler2D tex, ivec2 p)
{
#ifdef RESTIR_NORMAL_IS_RG16_SNORM
    return octahedral_unpack_trusted(texelFetch(tex, p, 0).rg);
#else
    return sample_gbuffer_normal(tex, p);
#endif
}

vec3 sample_restir_flat_normal(sampler2D tex, ivec2 p)
{
#ifdef RESTIR_FLAT_NORMAL_IS_RG16_SNORM
    return octahedral_unpack_trusted(texelFetch(tex, p, 0).rg);
#else
    return sample_gbuffer_normal(tex, p);
#endif
}

vec3 unproject_gbuffer_depth(
    camera_data cam,
    ivec2 p,
    ivec2 size,
    float depth
){
    vec2 uv = (vec2(p) + 0.5f) / vec2(size);
    if(cam.projection_info.x < 0.0f)
    {
        float view_depth = linearize_depth(
            depth * 2.0f - 1.0f,
            cam.projection_info
        );
        vec3 view_pos = unproject_position(
            view_depth,
            vec2(uv.x, 1.0f - uv.y),
            cam.projection_info,
            cam.pan.xy
        );
        return mat3(cam.view_inverse) * view_pos + cam.view_inverse[3].xyz;
    }

    vec2 ndc = vec2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    vec4 world = cam.view_inverse * cam.proj_inverse *
        vec4(ndc, depth, 1.0f);
    return world.xyz / world.w;
}

vec3 unproject_view_depth(
    camera_data cam,
    vec2 projection_uv,
    float view_depth
){
    if(cam.projection_info.x < 0.0f)
    {
        vec3 view_pos = unproject_position(
            view_depth, projection_uv, cam.projection_info, cam.pan.xy
        );
        return mat3(cam.view_inverse) * view_pos +
            cam.view_inverse[3].xyz;
    }

    vec2 ndc = projection_uv * 2.0f - 1.0f;
    vec4 view_h = cam.proj_inverse * vec4(ndc, 0.0f, 1.0f);
    vec3 view_pos = view_h.xyz / view_h.w;

    view_pos.z = view_depth;

    vec4 world = cam.view_inverse * vec4(view_pos, 1.0f);
    return world.xyz / world.w;
}

bool get_pos(ivec2 p, camera_data cam, out vec3 pos)
{
#ifdef USE_POSITION
    pos = sample_gbuffer_position(depth_or_position_tex, p);
    return !all(lessThanEqual(abs(pos), vec3(FLT_MAX)));
#else
    ivec2 size = textureSize(depth_or_position_tex, 0);
    float depth = texelFetch(depth_or_position_tex, p, 0).r;
    if(!(depth >= 0.0f && depth < 1.0f))
    {
        pos = cam.origin.xyz;
        return true;
    }
    pos = unproject_gbuffer_depth(cam, p, size, depth);
    return !all(lessThanEqual(abs(pos), vec3(FLT_MAX)));
#endif
}

bool read_domain(camera_data cam, ivec2 p, out domain d)
{
    vec3 origin = cam.origin.xyz;

    d.mat = get_material(p);
    bool miss = get_pos(p, cam, d.pos);
    if(miss)
    {
        initialize_miss_domain(origin, d);
        return true;
    }

    d.tbn = create_tangent_space(sample_restir_normal(normal_tex, p));
#ifdef USE_FLAT_NORMAL
    d.flat_normal = sample_restir_flat_normal(flat_normal_tex, p);
#else
    d.flat_normal = d.tbn[2];
#endif

    vec3 camera_to_surface = d.pos - origin;
    float len2 = dot(camera_to_surface, camera_to_surface);
    if(!(len2 > 1e-20f && len2 <= FLT_MAX))
    {
        initialize_miss_domain(origin, d);
        return true;
    }
    float len = sqrt(len2);
    d.primary_camera_distance = len;
    d.view = camera_to_surface / len;
    d.tview = view_to_tangent_space(d.view, d.tbn);

    float curvature = sample_gbuffer_curvature(curvature_tex, p);
    if(!(abs(curvature) <= FLT_MAX)) curvature = 0.0f;
    d.rc = init_pixel_ray_cone(cam.projection_info, p, ivec2(TR_RESTIR.display_size));
    ray_cone_apply_dist(len, d.rc);
    ray_cone_apply_curvature(curvature, d.rc);

    return false;
}

// Used to correct for inaccurate depth buffer in the first bounce.
void bias_ray_origin(inout vec3 pos, bool exit_below, in domain d)
{
#ifndef USE_POSITION
    float s = sign(dot(d.view, d.flat_normal));
    if(exit_below) s = -s;
    pos -= s * d.flat_normal * TR_RESTIR.min_ray_dist *
        d.primary_camera_distance;
#endif
}

void bias_ray(inout vec3 pos, inout vec3 dir, inout float len, in domain d)
{
#ifndef USE_POSITION
    bool exit_below = dot(dir, d.flat_normal) < 0;
    vec3 target = pos + dir * len;
    bias_ray_origin(pos, exit_below, d);
    vec3 segment = target - pos;
    float len2 = dot(segment, segment);
    if(!(len2 > 1e-20f && len2 <= FLT_MAX))
    {
        dir = vec3(0.0f);
        len = 0.0f;
        return;
    }
    len = sqrt(len2);
    dir = segment / len;
#endif
}

#ifdef RESTIR_TEMPORAL
sampled_material get_prev_material(ivec2 p)
{
    sampled_material mat = sample_gbuffer_material(
        prev_albedo_tex, prev_material_tex, p
    );
    return mat;
}

bool get_prev_pos(ivec2 p, camera_data cam, out vec3 pos)
{
#ifdef USE_POSITION
    pos = sample_gbuffer_position(prev_depth_or_position_tex, p);
    return !all(lessThanEqual(abs(pos), vec3(FLT_MAX)));
#else
    ivec2 size = textureSize(prev_depth_or_position_tex, 0);
    float depth = texelFetch(prev_depth_or_position_tex, p, 0).r;
    if(!(depth >= 0.0f && depth < 1.0f))
    {
        pos = cam.origin.xyz;
        return true;
    }
    pos = unproject_gbuffer_depth(cam, p, size, depth);
    return !all(lessThanEqual(abs(pos), vec3(FLT_MAX)));
#endif
}

bool read_prev_domain(camera_data cam, ivec2 p, domain cur_domain, out domain d)
{
    vec3 origin = cam.origin.xyz;

#ifdef ASSUME_SAME_MATERIAL_IN_TEMPORAL
    d.mat = cur_domain.mat;
#else
    d.mat = get_prev_material(p);
#endif

    bool miss = get_prev_pos(p, cam, d.pos);
    if(miss)
    {
        initialize_miss_domain(origin, d);
        return true;
    }

    d.tbn = create_tangent_space(sample_restir_normal(prev_normal_tex, p));
#ifdef USE_FLAT_NORMAL
    d.flat_normal = sample_restir_flat_normal(prev_flat_normal_tex, p);
#else
    d.flat_normal = d.tbn[2];
#endif

    vec3 camera_to_surface = d.pos - origin;
    float len2 = dot(camera_to_surface, camera_to_surface);
    if(!(len2 > 1e-20f && len2 <= FLT_MAX))
    {
        initialize_miss_domain(origin, d);
        return true;
    }
    float len = sqrt(len2);
    d.primary_camera_distance = len;
    d.view = camera_to_surface / len;
    d.tview = view_to_tangent_space(d.view, d.tbn);

    float curvature = sample_gbuffer_curvature(prev_curvature_tex, p);
    if(!(abs(curvature) <= FLT_MAX)) curvature = 0.0f;
    d.rc = init_pixel_ray_cone(cam.projection_info, p, ivec2(TR_RESTIR.display_size));
    ray_cone_apply_dist(len, d.rc);
    ray_cone_apply_curvature(curvature, d.rc);

    return false;
}
#endif

reservoir unpack_reservoir(
    uvec4 ris_data,
    uvec4 reconnection_data,
    vec4 reconnection_radiance,
    uvec4 rng_seeds,
    uvec4 path_record
){
    reservoir r;

    r.target_function_value = uintBitsToFloat(ris_data.r);
    r.ucw = uintBitsToFloat(ris_data.g);
    r.output_sample.base_path_jacobian_part = uintBitsToFloat(ris_data.b);

    uint confidence_path_length = ris_data[3];
    r.confidence = bitfieldExtract(confidence_path_length, 0, 15);
    r.output_sample.nee_terminal = bitfieldExtract(confidence_path_length, 15, 1) == 1 ? true : false;
    r.output_sample.head_lobe = bitfieldExtract(confidence_path_length, 16, 2);
    r.output_sample.tail_lobe = bitfieldExtract(confidence_path_length, 18, 2);
    r.output_sample.head_length = bitfieldExtract(confidence_path_length, 20, 6);
    r.output_sample.tail_length = bitfieldExtract(confidence_path_length, 26, 6);

    r.output_sample.vertex.hit_info.x = uintBitsToFloat(reconnection_data[0]);
    r.output_sample.vertex.hit_info.y = uintBitsToFloat(reconnection_data[1]);
    r.output_sample.vertex.instance_id = r.ucw <= 0 ? NULL_INSTANCE_ID : reconnection_data[2];
    r.output_sample.vertex.primitive_id = reconnection_data[3];

    r.output_sample.vertex.radiance_estimate = reconnection_radiance.rgb;
    r.output_sample.tail_nee_pdf = reconnection_radiance.a;

    vec2 incident_dir = vec2(
        uintBitsToFloat(rng_seeds[2]),
        uintBitsToFloat(rng_seeds[3])
    );
    if(!all(lessThanEqual(abs(incident_dir), vec2(FLT_MAX))))
        incident_dir = vec2(0.0f);
    r.output_sample.vertex.incident_direction = octahedral_unpack(incident_dir);

    r.output_sample.head_rng_seed = rng_seeds[0];
    r.output_sample.tail_rng_seed = rng_seeds[1];

    r.output_sample.packed_lobes = path_record.x;
    r.output_sample.bsdf_lobe_count = bitfieldExtract(path_record.y, 0, 5);
    r.output_sample.reconnect_index = bitfieldExtract(path_record.y, 5, 5);
    r.output_sample.endpoint_technique = bitfieldExtract(path_record.y, 10, 2);
    r.output_sample.support_flags = bitfieldExtract(path_record.y, 12, 8);
    uint record_version = bitfieldExtract(path_record.y, 20, 4);
    r.output_sample.source_lobe_probability = uintBitsToFloat(path_record.z);
    r.output_sample.path_signature = path_record.w;

    uint expected_lobe_count = r.output_sample.head_length +
        r.output_sample.tail_length + (r.output_sample.nee_terminal ? 0u : 1u);
    bool has_reconnection = r.output_sample.vertex.instance_id != NULL_INSTANCE_ID &&
        r.output_sample.vertex.instance_id != UNCONNECTED_PATH_ID;
    bool reconnect_record_valid = has_reconnection ?
        r.output_sample.reconnect_index == min(r.output_sample.head_length, 31u) :
        r.output_sample.reconnect_index == 31u;
    bool endpoint_record_valid =
        r.output_sample.endpoint_technique != STEREO_V2_ENDPOINT_INVALID &&
        ((r.output_sample.nee_terminal &&
          r.output_sample.endpoint_technique == STEREO_V2_ENDPOINT_NEE) ||
         (!r.output_sample.nee_terminal &&
          r.output_sample.endpoint_technique != STEREO_V2_ENDPOINT_NEE));
    uint expected_signature = r.output_sample.packed_lobes ^
        (r.output_sample.bsdf_lobe_count * 0x9E3779B9u) ^
        (r.output_sample.endpoint_technique * 0x85EBCA6Bu);
    bool probability_valid =
        !isnan(r.output_sample.source_lobe_probability) &&
        !isinf(r.output_sample.source_lobe_probability) &&
        r.output_sample.source_lobe_probability > 0.0f;
    bool support_flags_valid = (r.output_sample.support_flags &
        (STEREO_V2_PATH_TRANSMISSION |
         STEREO_V2_PATH_NEAR_DELTA |
         STEREO_V2_PATH_MEDIUM |
         STEREO_V2_PATH_OVERFLOW |
         STEREO_V2_PATH_INVALID_TECHNIQUE)) == 0u;
    bool record_valid = record_version == STEREO_V2_PATH_RECORD_VERSION &&
        r.output_sample.bsdf_lobe_count <= 16u &&
        r.output_sample.bsdf_lobe_count == expected_lobe_count &&
        reconnect_record_valid && endpoint_record_valid &&
        r.output_sample.path_signature == expected_signature &&
        probability_valid && support_flags_valid;
    if(!record_valid)
        r.output_sample.support_flags &= ~STEREO_V2_PATH_ELIGIBLE;

    r.sum_weight = 0.0f;

    return r;
}

reservoir read_reservoir(ivec2 p, uvec2 size)
{
    return unpack_reservoir(
        imageLoad(in_reservoir_ris_data_tex, p),
        RESTIR_HAS_RECONNECTION_DATA ?
            imageLoad(in_reservoir_reconnection_data_tex, p) : uvec4(0),
        RESTIR_HAS_RECONNECTION_DATA ?
            imageLoad(in_reservoir_reconnection_radiance_tex, p) : uvec4(0),
        RESTIR_HAS_SEEDS ? imageLoad(in_reservoir_rng_seeds_tex, p) : uvec4(0),
        imageLoad(in_reservoir_path_record_tex, p)
    );
}

float read_confidence(ivec2 p, uvec2 size)
{
    uint ris = imageLoad(in_reservoir_ris_data_tex, p).w;
    return bitfieldExtract(ris, 0, 15);
}

#ifndef STEREO_RESTIR_V2_READ_ONLY
reservoir read_out_reservoir(ivec2 p, uvec2 size)
{
    return unpack_reservoir(
        imageLoad(out_reservoir_ris_data_tex, p),
        RESTIR_HAS_RECONNECTION_DATA ?
            imageLoad(out_reservoir_reconnection_data_tex, p) : uvec4(0),
        RESTIR_HAS_RECONNECTION_DATA ?
            imageLoad(out_reservoir_reconnection_radiance_tex, p) : uvec4(0),
        RESTIR_HAS_SEEDS ? imageLoad(out_reservoir_rng_seeds_tex, p) : uvec4(0),
        imageLoad(out_reservoir_path_record_tex, p)
    );
}

void write_reservoir(reservoir r, ivec2 p, uvec2 size)
{
    if(!(r.confidence >= 0.0f && r.confidence <= FLT_MAX))
        r.confidence = 0.0f;
    else
        r.confidence = floor(
            min(r.confidence, TR_RESTIR.max_confidence) + 0.5f
        );
    uint reconnection_info = 0;
    reconnection_info = bitfieldInsert(reconnection_info, int(r.confidence), 0, 15);
    reconnection_info = bitfieldInsert(reconnection_info, r.output_sample.nee_terminal ? 1 : 0, 15, 1);
    reconnection_info = bitfieldInsert(reconnection_info, r.output_sample.head_lobe, 16, 2);
    reconnection_info = bitfieldInsert(reconnection_info, r.output_sample.tail_lobe, 18, 2);
    reconnection_info = bitfieldInsert(reconnection_info, r.output_sample.head_length, 20, 6);
    reconnection_info = bitfieldInsert(reconnection_info, r.output_sample.tail_length, 26, 6);
    if(!(r.ucw >= 0.0f && r.ucw <= FLT_MAX))
        r.ucw = 0;

    uvec4 ris_data = uvec4(
        floatBitsToUint(r.target_function_value),
        floatBitsToUint(r.ucw),
        floatBitsToUint(r.output_sample.base_path_jacobian_part),
        reconnection_info
    );
    imageStore(out_reservoir_ris_data_tex, p, ris_data);

    if(RESTIR_HAS_RECONNECTION_DATA)
    {
        uvec4 reconnection_data = uvec4(
            floatBitsToUint(r.output_sample.vertex.hit_info.x),
            floatBitsToUint(r.output_sample.vertex.hit_info.y),
            r.output_sample.vertex.instance_id,
            r.output_sample.vertex.primitive_id
        );
        imageStore(out_reservoir_reconnection_data_tex, p, reconnection_data);
        imageStore(out_reservoir_reconnection_radiance_tex, p, vec4(
            r.output_sample.vertex.radiance_estimate, r.output_sample.tail_nee_pdf
        ));
    }

    if(RESTIR_HAS_SEEDS)
    {
        uvec2 rng_seeds = uvec2(
            r.output_sample.head_rng_seed,
            r.output_sample.tail_rng_seed
        );
        vec3 incident_direction = r.output_sample.vertex.incident_direction;
        float incident_length2 = dot(incident_direction, incident_direction);
        if(!(incident_length2 > 1e-20f &&
             incident_length2 <= FLT_MAX))
        {
            incident_direction = vec3(0.0f, 0.0f, 1.0f);
        }
        vec2 incident_dir = octahedral_pack(incident_direction);
        imageStore(out_reservoir_rng_seeds_tex, p, uvec4(rng_seeds,
            floatBitsToUint(incident_dir.x),
            floatBitsToUint(incident_dir.y)
        ));
    }

    uint path_meta = 0u;
    path_meta = bitfieldInsert(path_meta, int(min(r.output_sample.bsdf_lobe_count, 31u)), 0, 5);
    path_meta = bitfieldInsert(path_meta, int(min(r.output_sample.reconnect_index, 31u)), 5, 5);
    path_meta = bitfieldInsert(path_meta, int(r.output_sample.endpoint_technique & 3u), 10, 2);
    path_meta = bitfieldInsert(path_meta, int(r.output_sample.support_flags & 0xFFu), 12, 8);
    path_meta = bitfieldInsert(path_meta, int(STEREO_V2_PATH_RECORD_VERSION), 20, 4);
    imageStore(out_reservoir_path_record_tex, p, uvec4(
        r.output_sample.packed_lobes,
        path_meta,
        floatBitsToUint(r.output_sample.source_lobe_probability),
        r.output_sample.path_signature
    ));
}
#endif

int self_shadow(vec3 view, vec3 flat_normal, vec3 light_dir, sampled_material mat)
{
    return dot(flat_normal, light_dir) * dot(view, flat_normal) < 0 && mat.transmittance == 0.0f ? 0 : 1;
}

void update_regularization(float bsdf_pdf, inout float regularization)
{
#ifdef PATH_SPACE_REGULARIZATION
    // Regularization strategy inspired by "Optimised Path Space Regularisation", 2021 Weier et al.
    // I'm using the BSDF PDF instead of roughness, which seems to be more
    // effective at reducing fireflies.
    if(bsdf_pdf != 0.0f)
        regularization *= max(1 - PATH_SPACE_REGULARIZATION / pow(bsdf_pdf, 0.25f), 0.0f);
#endif
}

void apply_regularization(float regularization, inout sampled_material mat)
{
#ifdef PATH_SPACE_REGULARIZATION
    mat.roughness = 1.0f - ((1.0f - mat.roughness) * regularization);
#endif
}

vec3 get_bounce_throughput_from_bsdf(
    uint bounce_index,
    domain src,
    vec3 dir,
    bsdf_lobes lobes,
    vec3 bsdf,
    inout vec4 primary_bsdf
){
#ifdef DEMODULATE_OUTPUT
    if(bounce_index == 0)
    {
        float transmission = lobes.transmission + lobes.diffuse;
        float reflection = lobes.dielectric_reflection + lobes.metallic_reflection;
        float scale = transmission + reflection;
        float inv_scale = scale == 0 ? 0 : 1.0f / scale;

        primary_bsdf.rgb = vec3(scale);
        primary_bsdf.a = scale <= 0 ? 0 : reflection * inv_scale;
        bsdf = vec3(1.0f);
    }
#endif
    return bsdf * self_shadow(-src.view, src.flat_normal, dir, src.mat);
}

vec3 get_bounce_throughput(
    uint bounce_index,
    domain src,
    vec3 dir,
    bsdf_lobes lobes,
    inout vec4 primary_bsdf
){
    return get_bounce_throughput_from_bsdf(
        bounce_index, src, dir, lobes, modulate_bsdf(src.mat, lobes),
        primary_bsdf
    );
}

struct sum_contribution
{
    vec3 diffuse;
#ifdef DEMODULATE_OUTPUT
    vec3 reflection;
#endif
};

sum_contribution init_sum_contribution(vec3 emission)
{
    sum_contribution sc;
#ifdef DEMODULATE_OUTPUT
    sc.diffuse = vec3(0);
    sc.reflection = vec3(0);
#else
    sc.diffuse = emission;
#endif
    return sc;
}

void add_contribution(inout sum_contribution sc, vec4 contrib, float weight)
{
#ifdef DEMODULATE_OUTPUT
    vec3 color = contrib.rgb * weight;
    sc.diffuse += color * (1.0f - contrib.a);
    sc.reflection += color * contrib.a;
#else
    sc.diffuse += contrib.rgb * weight;
#endif
}

bool stereo_v2_finite_float(float v)
{
    return finite_value(v);
}

bool stereo_v2_finite_vec2(vec2 v)
{
    return finite_value(v);
}

bool stereo_v2_finite_vec3(vec3 v)
{
    return finite_value(v);
}

bool stereo_v2_valid_shift_jacobian(float jacobian)
{
#ifdef USE_RECONNECTION_SHIFT
    // reconnection_shift_map maps every NaN or infinity to zero before it
    // reports success, so positivity is the only remaining caller predicate.
    return jacobian > 0.0f;
#else
    return jacobian > 0.0f && jacobian <= FLT_MAX;
#endif
}

// The caller has already established a finite positive center distance and a
// finite non-negative squared radius.  Avoid repeating the geometry work and
// guards in sample_point_light_pdf() for reconnection vertices.
float stereo_v2_point_light_pdf_prevalidated(float dist2, float radius2)
{
    if(radius2 <= 0.0f)
        return 0.0f;
    if(radius2 >= dist2)
        return 1.0f / (4.0f * M_PI);

    float radius_ratio = radius2 / dist2;
    float root = sqrt(max(1.0f - radius_ratio, 0.0f));
    float one_minus_cutoff = radius_ratio / (1.0f + root);
    if(one_minus_cutoff <= 0.0f)
        return 0.0f;
    float result = 1.0f / (2.0f * M_PI * one_minus_cutoff);
    return stereo_v2_finite_float(result) ? result : 0.0f;
}

#ifdef RAY_TRACING
#include "rt_common.glsl"

#ifdef SHADE_ALL_EXPLICIT_LIGHTS
#define SHADOW_MAPPING_SCREEN_COORD vec2(gl_GlobalInvocationID.xy)
#include "shadow_mapping.glsl"
vec3 shade_explicit_lights(
    int instance_id,
    vec3 view,
    vertex_data vd,
    sampled_material mat,
    uint bounce_index
){
    mat3 tbn = create_tangent_space(vd.mapped_normal);
    vec3 tview = view_to_tangent_space(view, tbn);

    vec3 contrib = vec3(0);
#ifdef SHADE_FAKE_INDIRECT
    // Only last bounce gets fake indirect light.
    if(bounce_index == MAX_BOUNCES-1)
    {
        vec3 ref_dir = reflect(view, vd.mapped_normal);
        vec3 incoming_diffuse = vec3(0);
        vec3 incoming_reflection = vec3(0);

        int sh_grid_index = instances.o[instance_id].sh_grid_index;
        if(sh_grid_index >= 0)
        {
            sh_grid sg = sh_grids.grids[sh_grid_index];
            vec3 sample_pos = (sg.pos_from_world * vec4(vd.pos, 1)).xyz;
            vec3 sh_normal = normalize((mat3(sg.normal_from_world) * vd.mapped_normal).xyz);
            vec3 sh_ref = normalize((mat3(sg.normal_from_world) * ref_dir).xyz);

            sample_and_filter_sh_grid(
                sh_grid_data[nonuniformEXT(sh_grid_index)], sg.grid_clamp,
                sample_pos, sh_normal, sh_ref, sqrt(mat.roughness),
                incoming_diffuse, incoming_reflection
            );
        }
        float cos_v = max(dot(vd.mapped_normal, -view), 0.0f);

        // The fresnel value must be attenuated, because we are actually integrating
        // over all directions instead of just one specific direction here. This is
        // an approximated function, though.
        float fresnel = fresnel_schlick_attenuated(cos_v, mat.f0, mat.roughness);
        float kd = (1.0f - fresnel) * (1.0f - mat.metallic) * (1.0f - mat.transmittance);
        contrib += kd * incoming_diffuse * mat.albedo.rgb;

        vec2 bi = texture(brdf_integration, vec2(cos_v, sqrt(mat.roughness))).xy;
        contrib += incoming_reflection * mix(vec3(mat.f0 * bi.x + bi.y), mat.albedo.rgb, mat.metallic);
    }
#endif

    for(uint i = 0; i < scene_metadata.point_light_count; ++i)
    {
        point_light pl = point_lights.lights[i];
        vec3 light_dir;
        float light_dist;
        vec3 light_color;
        get_point_light_info(pl, vd.pos, light_dir, light_dist, light_color);
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        ggx_brdf(light_dir * tbn, tview, mat, lobes);
        float shadow = 1.0f;
        if(pl.shadow_map_index >= 0 && dot(vd.mapped_normal, light_dir) > 0)
            shadow = calc_point_shadow(
                pl.shadow_map_index, vd.pos, vd.hard_normal, light_dir
            );
        if(dot(vd.hard_normal, light_dir) < 0)
            shadow = 0.0f;

        contrib += light_color * shadow * modulate_bsdf(mat, lobes);
    }

    for(uint i = 0; i < scene_metadata.directional_light_count; ++i)
    {
        directional_light dl = directional_lights.lights[i];
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        ggx_brdf(-dl.dir * tbn, tview, mat, lobes);

        float shadow = 1.0f;
        if(dl.shadow_map_index >= 0 && dot(vd.mapped_normal, -dl.dir) > 0)
            shadow = calc_directional_shadow(
                dl.shadow_map_index, vd.pos, vd.hard_normal, -dl.dir
            );
        if(dot(vd.hard_normal, dl.dir) > 0)
            shadow = 0.0f;

        contrib += dl.color * shadow * modulate_bsdf(mat, lobes);
    }
    return contrib;
}
#endif

float stereo_v2_visibility_position_epsilon(vec3 p)
{
    float scale = max(max(abs(p.x), max(abs(p.y), abs(p.z))), 1.0f);
    return max(TR_RESTIR.min_ray_dist, scale * 9.5367431640625e-7f);
}

bool stereo_v2_prepare_visibility_segment(
    inout vec3 pos,
    inout vec3 dir,
    inout float dist,
    vec3 source_normal,
    vec3 target_normal,
    out float ray_min,
    out float ray_max
){
    ray_min = TR_RESTIR.min_ray_dist;
    ray_max = -1.0f;

    if(!(dist > 0.0f && dist <= FLT_MAX))
        return false;

    vec3 target = pos + dir * dist;
    float source_side = dot(source_normal, dir) >= 0.0f ? 1.0f : -1.0f;
    pos += source_normal * source_side *
        stereo_v2_visibility_position_epsilon(pos);

    float target_n2 = dot(target_normal, target_normal);
    if(target_n2 > 1e-20f && target_n2 <= FLT_MAX)
    {
        float side = dot(target_normal, -dir) >= 0.0f ? 1.0f : -1.0f;
        target += target_normal * side *
            stereo_v2_visibility_position_epsilon(target);
    }

    vec3 segment = target - pos;
    float segment_len2 = dot(segment, segment);
    if(!(segment_len2 > 0.0f && segment_len2 <= FLT_MAX))
        return false;

    dist = sqrt(segment_len2);
    dir = segment / dist;
    ray_max = dist - TR_RESTIR.min_ray_dist;
    if(!(ray_max <= FLT_MAX))
    {
        ray_max = -1.0f;
        return false;
    }
    if(ray_max <= ray_min)
    {
        ray_max = 0.0f;
        return false;
    }
    return true;
}

float test_visibility(
    uint seed,
    vec3 pos,
    vec3 dir,
    float dist,
    vec3 flat_normal,
    vec3 target_normal
){
    float ray_min, ray_max;
    if(!stereo_v2_prepare_visibility_segment(
        pos, dir, dist, flat_normal, target_normal, ray_min, ray_max
    )) return ray_max < 0.0f ? 0.0f : 1.0f;

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq,
        tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsTerminateOnFirstHitEXT,
#else
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
#endif
        VISIBILITY_RAY_MASK,
        pos,
        ray_min,
        dir,
        ray_max
    );

    return trace_ray_query_visibility(rq);
}

float test_visibility(uint seed, vec3 pos, vec3 dir, float dist, vec3 flat_normal)
{
    return test_visibility(seed, pos, dir, dist, flat_normal, vec3(0));
}

#ifdef RESTIR_TEMPORAL
float test_prev_visibility(
    uint seed,
    vec3 pos,
    vec3 dir,
    float dist,
    vec3 flat_normal,
    vec3 target_normal
){
    float ray_min, ray_max;
    if(!stereo_v2_prepare_visibility_segment(
        pos, dir, dist, flat_normal, target_normal, ray_min, ray_max
    )) return ray_max < 0.0f ? 0.0f : 1.0f;

    rayQueryEXT rq;

#if defined(ASSUME_UNCHANGED_ACCELERATION_STRUCTURES) || defined(STEREO_RESTIR_TEMPORAL_SOURCE)
    rayQueryInitializeEXT(rq,
        tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsTerminateOnFirstHitEXT,
#else
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
#endif
        VISIBILITY_RAY_MASK,
        pos,
        ray_min,
        dir,
        ray_max
    );
#else
    rayQueryInitializeEXT(rq,
        prev_tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsTerminateOnFirstHitEXT,
#else
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
#endif
        VISIBILITY_RAY_MASK,
        pos,
        ray_min,
        dir,
        ray_max
    );
#endif

    return trace_ray_query_visibility_prev(rq);
}

float test_prev_visibility(uint seed, vec3 pos, vec3 dir, float dist, vec3 flat_normal)
{
    return test_prev_visibility(seed, pos, dir, dist, flat_normal, vec3(0));
}
#endif

struct resolved_vertex
{
    vec3 dir;
    float dist;
    vec3 normal; // 0 for zero-radius point light sources
    // If the vertex is emissive, this holds the emission. If not, treat the value as undefined.
    vec3 emission;

    bsdf_lobes lobes;
    float bsdf_pdf;
    float nee_pdf;
};

bool stereo_v2_finish_reconnection_vertex(
    uint head_lobe,
    domain to_domain,
    inout float regularization,
    inout resolved_vertex to
){
    to.lobes = bsdf_lobes(0,0,0,0);
    vec3 tdir = to.dir * to_domain.tbn;
    to.bsdf_pdf = ggx_bsdf_lobe_pdf(
        head_lobe, tdir, to_domain.tview, to_domain.mat, to.lobes
    );
    vec4 lobe_values = vec4(
        to.lobes.transmission, to.lobes.diffuse,
        to.lobes.dielectric_reflection, to.lobes.metallic_reflection
    );
    if(!(to.bsdf_pdf >= 0.0f && to.bsdf_pdf <= FLT_MAX) ||
       !all(greaterThanEqual(lobe_values, vec4(0.0f))) ||
       !all(lessThanEqual(lobe_values, vec4(FLT_MAX))))
        return false;
    update_regularization(to.bsdf_pdf, regularization);
    return true;
}

bool resolve_reconnection_vertex(
    inout restir_sample rs,
    bool rv_is_in_past,
    domain to_domain,
    inout float regularization,
    out resolved_vertex to
){
    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);
    uint bounce_index = rs.head_length;

    // if rv_is_in_past, to is cur. Otherwise, to is prev.
    if(rs.vertex.instance_id == NULL_INSTANCE_ID)
        return false;

    to.nee_pdf = 0;
    if(rs.vertex.instance_id == POINT_LIGHT_INSTANCE_ID)
    {
        uint primitive_id = rs.vertex.primitive_id;
        uint point_light_count = scene_metadata.point_light_count;
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(rv_is_in_past)
        {
            if(rs.vertex.primitive_id >= point_light_forward_map.array.length())
                return false;
            primitive_id = point_light_forward_map.array[rs.vertex.primitive_id];
        }
        else
        {
            if(rs.vertex.primitive_id >= point_light_backward_map.array.length())
                return false;
            primitive_id = point_light_backward_map.array[rs.vertex.primitive_id];
        }

        const bool prev = !rv_is_in_past;
        if(prev)
            point_light_count = uint(prev_point_lights.lights.length());
        if(primitive_id == 0xFFFFFFFFu || primitive_id >= point_light_count)
            return false;
        if(rv_is_in_past)
            rs.vertex.primitive_id = primitive_id;
#else
        const bool prev = false;
#endif
#ifdef RESTIR_TEMPORAL
        point_light pl;
#ifdef STEREO_RESTIR_TEMPORAL_SOURCE
        pl = point_lights.lights[primitive_id];
#else
        if(prev) pl = prev_point_lights.lights[primitive_id];
        else pl = point_lights.lights[primitive_id];
#endif
#else
        point_light pl = point_lights.lights[primitive_id];
#endif
        vec3 pos = pl.pos;

        vec3 center_dir = pos - to_domain.pos;
        float dist2 = dot(center_dir, center_dir);

        float radius = pl.radius;
        float radius2 = radius * radius;
        if(!(dist2 > 1e-20f && dist2 <= FLT_MAX) ||
           !(radius2 <= FLT_MAX))
            return false;

        float local_point_pdf =
            stereo_v2_point_light_pdf_prevalidated(dist2, radius2);
        bool finite_area_light = radius2 > 0.0f &&
            (!rs.nee_terminal || local_point_pdf > 0.0f);
        if(finite_area_light)
        {
            to.normal = octahedral_unpack(rs.vertex.hit_info * 2.0f - 1.0f);
            if(!stereo_v2_finite_vec3(to.normal))
                return false;
            pos.xyz += radius * to.normal;
        }
        else to.normal = vec3(0);

        to.nee_pdf = local_point_pdf * point_prob /
            max(point_light_count, 1u);

        to.emission = pl.color;
        if(finite_area_light) to.emission /= M_PI * radius2;
        to.emission *= get_spotlight_intensity(pl, normalize(center_dir));
        if(!finite_area_light) to.emission /= dist2;

        vec3 target_dir = pos - to_domain.pos;
        float target_dist2 = dot(target_dir, target_dir);
        if(!(target_dist2 > 1e-20f && target_dist2 <= FLT_MAX) ||
           !(to.nee_pdf >= 0.0f && to.nee_pdf <= FLT_MAX) ||
           !stereo_v2_finite_vec3(to.emission))
            return false;
        to.dist = sqrt(target_dist2);
        to.dir = target_dir / to.dist;
    }
    else if(
        rs.vertex.instance_id == ENVMAP_INSTANCE_ID
#ifdef SHADE_ALL_EXPLICIT_LIGHTS
        || rs.vertex.instance_id == MISS_INSTANCE_ID
#endif
    )
    {
        to.dir = octahedral_unpack(rs.vertex.hit_info * 2.0f - 1.0f);
        to.dist = TR_RESTIR.max_ray_dist;
        to.normal = vec3(0);
        to.emission = rs.vertex.radiance_estimate;
        to.nee_pdf = uintBitsToFloat(rs.vertex.primitive_id);
    }
    else if(rs.vertex.instance_id == DIRECTIONAL_LIGHT_INSTANCE_ID)
    {
        to.dir = octahedral_unpack(rs.vertex.hit_info * 2.0f - 1.0f);
        to.dist = TR_RESTIR.max_ray_dist;
        to.normal = vec3(0);

#if defined(RESTIR_TEMPORAL) && !defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        to.emission = vec3(0);
        for(uint i = 0; i < scene_metadata.directional_light_count; ++i)
        {
            directional_light dl = directional_lights.lights[i];
            float directional_pdf;
            to.emission += evaluate_directional_light(
                dl, to.dir, directional_pdf
            );
            to.emission += evaluate_delta_directional_light(dl, to.dir);
        }
#else
        to.emission = rs.vertex.radiance_estimate;
#endif
        to.nee_pdf = uintBitsToFloat(rs.vertex.primitive_id);
    }
#ifndef SHADE_ALL_EXPLICIT_LIGHTS
    else if(rs.vertex.instance_id == MISS_INSTANCE_ID)
    {
        to.dir = octahedral_unpack(rs.vertex.hit_info * 2.0f - 1.0f);
        to.dist = TR_RESTIR.max_ray_dist;
        to.normal = vec3(0);

#if defined(RESTIR_TEMPORAL) && !defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        to.emission = scene_metadata.environment_factor.rgb;
        if(scene_metadata.environment_proj >= 0)
        {
            vec2 uv = environment_world_direction_to_uv(to.dir);
            to.emission *= texture(environment_map_tex, uv).rgb;
        }

        for(uint i = 0; i < scene_metadata.directional_light_count; ++i)
        {
            directional_light dl = directional_lights.lights[i];
            float directional_pdf;
            // A delta direction has zero measure in a camera/BSDF miss.
            to.emission += evaluate_directional_light(
                dl, to.dir, directional_pdf
            );
        }
#else
        to.emission = rs.vertex.radiance_estimate;
#endif
        to.nee_pdf = uintBitsToFloat(rs.vertex.primitive_id);
    }
#endif
    else
    { // Regular mesh triangle
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(rv_is_in_past)
        {
            if(rs.vertex.instance_id >= instance_forward_map.array.length())
                return false;
            uint current_id =
                instance_forward_map.array[rs.vertex.instance_id];
            if(current_id == 0xFFFFFFFFu ||
               current_id >= scene_metadata.instance_count)
                return false;
            rs.vertex.instance_id = current_id;
        }
        else
        {
            if(rs.vertex.instance_id >= instance_backward_map.array.length() ||
               instance_backward_map.array[rs.vertex.instance_id] ==
                   0xFFFFFFFFu)
                return false;
        }
        if(rs.vertex.instance_id >= scene_metadata.instance_count)
            return false;
#endif
        // This value is not written when emissive-triangle NEE is disabled.
        float pdf = 0.0f;
        vertex_data vd;
#if !defined(SHADE_ALL_EXPLICIT_LIGHTS) || defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        if(!get_reconnection_vertex(
            rs.vertex.hit_info,
            int(rs.vertex.instance_id),
            int(rs.vertex.primitive_id),
            to_domain.pos,
            vd,
            pdf
        ))
            return false;
#else
        vd = get_interpolated_vertex(
            vec3(0),
            rs.vertex.hit_info,
            int(rs.vertex.instance_id),
            int(rs.vertex.primitive_id)
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
            , to_domain.pos, pdf
#endif
        );
#endif
        vec3 cur_pos = vd.pos;
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(!rv_is_in_past)
            vd.pos = vd.prev_pos;
#endif

        vec3 target_delta = vd.pos - to_domain.pos;
        float target_dist2 = dot(target_delta, target_delta);
        if(!(target_dist2 > 1e-20f && target_dist2 <= FLT_MAX))
            return false;
        to.dist = sqrt(target_dist2);
        to.dir = target_delta / to.dist;
        to.normal = vd.hard_normal;
        to.nee_pdf = pdf * triangle_prob / max(scene_metadata.tri_light_count, 1u);

#if !defined(SHADE_ALL_EXPLICIT_LIGHTS) || defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        // Normal operation: just find the emissiveness of the vertex.
        // TODO: Allow mesh triangle material changes?
        to.emission = rs.vertex.radiance_estimate;
        return stereo_v2_finish_reconnection_vertex(
            rs.head_lobe, to_domain, regularization, to
        );
#else
        vd.back_facing = dot(vd.hard_normal, to.dir) > 0;
        if(vd.back_facing)
        {
            vd.smooth_normal = -vd.smooth_normal;
            vd.hard_normal = -vd.hard_normal;
        }
        vd.mapped_normal = vd.smooth_normal;

        to.lobes = bsdf_lobes(0,0,0,0);
        vec3 tdir = to.dir * to_domain.tbn;
        to.bsdf_pdf = ggx_bsdf_lobe_pdf(rs.head_lobe, tdir, to_domain.tview, to_domain.mat, to.lobes);
        update_regularization(to.bsdf_pdf, regularization);

        ray_cone rc = to_domain.rc;
        ray_cone_apply_dist(to.dist, rc);
        vec2 puvdx;
        vec2 puvdy;
        ray_cone_gradients(
            rc,
            to.dir,
            vd.hard_normal,
            cur_pos,
            vd.uv.xy,
            vd.triangle_pos,
            vd.triangle_uv,
            puvdx, puvdy
        );

        sampled_material mat = sample_material(int(rs.vertex.instance_id), vd, puvdx, puvdy);
        apply_regularization(regularization, mat);
        to.emission = mat.emission + shade_explicit_lights(int(rs.vertex.instance_id), to.dir, vd, mat, bounce_index);

        vec4 explicit_lobe_values = vec4(
            to.lobes.transmission, to.lobes.diffuse,
            to.lobes.dielectric_reflection, to.lobes.metallic_reflection
        );
        return stereo_v2_finite_vec3(to.emission) &&
            stereo_v2_finite_float(to.bsdf_pdf) && to.bsdf_pdf >= 0.0f &&
            all(greaterThanEqual(explicit_lobe_values, vec4(0.0f))) &&
            all(lessThanEqual(explicit_lobe_values, vec4(FLT_MAX)));
#endif
    }

    if(!stereo_v2_finite_vec3(to.dir) ||
       !stereo_v2_finite_float(to.dist) || to.dist <= 0.0f ||
       !stereo_v2_finite_vec3(to.normal) ||
       !stereo_v2_finite_vec3(to.emission) ||
       !stereo_v2_finite_float(to.nee_pdf) || to.nee_pdf < 0.0f)
        return false;

    return stereo_v2_finish_reconnection_vertex(
        rs.head_lobe, to_domain, regularization, to
    );
}
#endif

bool allow_initial_reconnection(sampled_material mat)
{
#ifdef USE_RECONNECTION_SHIFT
    return true;
#elif defined(USE_RANDOM_REPLAY_SHIFT)
    return false;
#elif defined(USE_HYBRID_SHIFT)
    // TODO: Better reconnection heuristics, but I'm not sure what's legal to
    // take into account...
    return mat.roughness > 0.05f;
#endif
}

bool allow_reconnection(
    float dist,
    sampled_material mat,
    bool bounces,
    inout bool as_head
){
#ifdef USE_RECONNECTION_SHIFT
    as_head = true;
    return true;
#elif defined(USE_RANDOM_REPLAY_SHIFT)
    as_head = false;
    return false;
#elif defined(USE_HYBRID_SHIFT)
    bool head = as_head;
    as_head = bounces ? mat.roughness > 0.05f : true;
    // Don't allow reconnection to transient objects.
    if(bounces && (mat.flags & MATERIAL_FLAG_TRANSIENT) != 0) as_head = false;
    return head && as_head && (dist > TR_RESTIR.reconnection_scale || !bounces);
#endif
}

#ifdef RAY_TRACING
bool get_intersection_info(
    vec3 ray_origin,
    vec3 ray_direction,
    ray_cone rc,
    hit_info payload,
    uint bounce_index,
    bool in_past,
    float regularization,
    out intersection_info info,
    out reconnection_vertex candidate
){
#if defined(RESTIR_TEMPORAL) && defined(ASSUME_UNCHANGED_ACCELERATION_STRUCTURES)
    in_past = false;
#endif
    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);

    info.light = vec3(0);
    info.envmap_pdf = 0.0f;
    info.local_pdf = 0.0f;

    candidate.instance_id = NULL_INSTANCE_ID;
    candidate.primitive_id = 0;
    candidate.hit_info = vec2(0);
    candidate.radiance_estimate = vec3(0);
    candidate.incident_direction = vec3(0, 0, 1);

    if(payload.instance_id >= 0)
    { // Mesh
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(in_past)
        {
            // Translate previous mesh to current frame
            if(uint(payload.instance_id) >=
               instance_forward_map.array.length())
            {
                candidate.instance_id = NULL_INSTANCE_ID;
                candidate.primitive_id = 0;
                candidate.hit_info = vec2(0);
                candidate.radiance_estimate = vec3(0);
                return false;
            }
            uint new_id = instance_forward_map.array[payload.instance_id];
            if(new_id == 0xFFFFFFFFu ||
               new_id >= scene_metadata.instance_count)
            {
                candidate.instance_id = NULL_INSTANCE_ID;
                candidate.primitive_id = 0;
                candidate.hit_info = vec2(0);
                candidate.radiance_estimate = vec3(0);
                return false;
            }
            payload.instance_id = int(new_id);
        }
#endif

        float pdf = 0.0f;
        info.vd = get_interpolated_vertex(
            ray_direction, payload.barycentrics,
            payload.instance_id,
            payload.primitive_id
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
            , ray_origin, pdf
#endif
        );
        vec3 cur_pos = info.vd.pos;
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(in_past) info.vd.pos = info.vd.prev_pos;
#endif

        ray_cone_apply_dist(distance(ray_origin, info.vd.pos), rc);
        vec2 puvdx;
        vec2 puvdy;
        ray_cone_gradients(
            rc,
            ray_direction,
            info.vd.hard_normal,
            cur_pos,
            info.vd.uv.xy,
            info.vd.triangle_pos,
            info.vd.triangle_uv,
            puvdx, puvdy
        );
        info.mat = sample_material(payload.instance_id, info.vd, puvdx, puvdy);

        apply_regularization(regularization, info.mat);

        info.local_pdf = any(greaterThan(info.mat.emission, vec3(0))) ? pdf : 0;

        candidate.instance_id = payload.instance_id;
        candidate.primitive_id = payload.primitive_id;
        candidate.hit_info = payload.barycentrics;
        candidate.radiance_estimate = info.mat.emission;

#ifdef SHADE_ALL_EXPLICIT_LIGHTS
        candidate.radiance_estimate += shade_explicit_lights(
            payload.instance_id, ray_direction, info.vd, info.mat, bounce_index
        );
#endif

        return true;
    }
#ifndef SHADE_ALL_EXPLICIT_LIGHTS
    else if(payload.primitive_id >= 0)
    { // Point light
        // Point lights are unhittable with SHADE_ALL_EXPLICIT_LIGHTS, as ray
        // flags cull them.
        point_light pl;
#if defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
        if(in_past)
        {
            uint previous_id = uint(payload.primitive_id);
            if(previous_id >= point_light_forward_map.array.length() ||
               previous_id >= prev_point_lights.lights.length())
            {
                candidate.instance_id = NULL_INSTANCE_ID;
                candidate.primitive_id = 0;
                candidate.hit_info = vec2(0);
                candidate.radiance_estimate = vec3(0);
                return false;
            }
            pl = prev_point_lights.lights[previous_id];
            uint new_id = point_light_forward_map.array[previous_id];
            if(new_id == 0xFFFFFFFFu ||
               new_id >= scene_metadata.point_light_count)
            {
                candidate.instance_id = NULL_INSTANCE_ID;
                candidate.primitive_id = 0;
                candidate.hit_info = vec2(0);
                candidate.radiance_estimate = vec3(0);
                return false;
            }
            payload.primitive_id = int(new_id);
        }
        else
#endif
        {
            if(uint(payload.primitive_id) >= scene_metadata.point_light_count)
                return false;
            pl = point_lights.lights[payload.primitive_id];
        }

        vec3 hit_pos = ray_origin + ray_direction * payload.barycentrics.x;
        vec3 center_delta = pl.pos - ray_origin;
        vec3 surface_delta = hit_pos - pl.pos;
        float center_dist2 = dot(center_delta, center_delta);
        float surface_dist2 = dot(surface_delta, surface_delta);
        float radius2 = pl.radius * pl.radius;
        if(!(radius2 > 0.0f && radius2 <= FLT_MAX) ||
           !(center_dist2 > 1e-20f && center_dist2 <= FLT_MAX) ||
           !(surface_dist2 > 1e-20f && surface_dist2 <= FLT_MAX))
            return false;
        info.light = get_spotlight_intensity(
            pl, center_delta * inversesqrt(center_dist2)
        ) * pl.color / (radius2 * M_PI);
        info.local_pdf =
            stereo_v2_point_light_pdf_prevalidated(center_dist2, radius2);
        info.vd.hard_normal = surface_delta * inversesqrt(surface_dist2);
        info.vd.pos = hit_pos;

        if(!stereo_v2_finite_vec3(info.light))
            return false;

        candidate.instance_id = POINT_LIGHT_INSTANCE_ID;
        candidate.primitive_id = payload.primitive_id;
        candidate.hit_info = octahedral_pack(info.vd.hard_normal) * 0.5f + 0.5f;
        candidate.radiance_estimate = info.light;
        return false;
    }
#endif
    else
    { // Miss
        vec4 color = scene_metadata.environment_factor;
        if(scene_metadata.environment_proj >= 0)
        {
            vec2 uv = environment_world_direction_to_uv(ray_direction);
            color.rgb *= texture(environment_map_tex, uv).rgb;
        }
        info.light += color.rgb;

        info.envmap_pdf = scene_metadata.environment_proj >= 0 ? sample_environment_map_pdf(ray_direction) : 0.0f;
        info.local_pdf = 0;
#ifndef SHADE_ALL_EXPLICIT_LIGHTS
        for(uint i = 0; i < scene_metadata.directional_light_count; ++i)
        {
            directional_light dl = directional_lights.lights[i];
            float directional_pdf;
            info.light += evaluate_directional_light(
                dl, ray_direction, directional_pdf
            );
            info.local_pdf += directional_pdf;
        }
#endif

        candidate.instance_id = MISS_INSTANCE_ID;
        candidate.primitive_id = floatBitsToUint(
            info.local_pdf * dir_prob / max(scene_metadata.directional_light_count, 1u) + info.envmap_pdf * envmap_prob
        );
        candidate.hit_info = octahedral_pack(ray_direction) * 0.5f + 0.5f;
        candidate.radiance_estimate = info.light;
        info.vd.pos = ray_origin + TR_RESTIR.max_ray_dist * ray_direction;
        info.vd.hard_normal = vec3(0);
        return false;
    }
}

hit_info trace_ray(
    uint seed,
    vec3 origin,
    vec3 dir
){
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq,
        tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsNoneEXT,
#else
        gl_RayFlagsOpaqueEXT,
#endif
        RAY_MASK,
        origin,
        TR_RESTIR.min_ray_dist,
        dir,
        TR_RESTIR.max_ray_dist
    );

    return trace_ray_query(rq, seed);
}

#ifdef RESTIR_TEMPORAL
hit_info trace_prev_ray(
    uint seed,
    vec3 origin,
    vec3 dir
){
    rayQueryEXT rq;

#if defined(ASSUME_UNCHANGED_ACCELERATION_STRUCTURES) || defined(STEREO_RESTIR_TEMPORAL_SOURCE)
    rayQueryInitializeEXT(rq,
        tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsNoneEXT,
#else
        gl_RayFlagsOpaqueEXT,
#endif
        RAY_MASK,
        origin,
        TR_RESTIR.min_ray_dist,
        dir,
        TR_RESTIR.max_ray_dist
    );
    return trace_ray_query(rq, seed);
#else
    rayQueryInitializeEXT(rq,
        prev_tlas,
#ifdef STOCHASTIC_ALPHA_BLENDING
        gl_RayFlagsNoneEXT,
#else
        gl_RayFlagsOpaqueEXT,
#endif
        RAY_MASK,
        origin,
        TR_RESTIR.min_ray_dist,
        dir,
        TR_RESTIR.max_ray_dist
    );
    return trace_ray_query_prev(rq, seed);
#endif
}
#endif

struct light_sample
{
    bool infinitesimal;
    vec3 color;
    vec3 dir;
    float dist;
    float pdf;
    uint instance_id;
    uint primitive_id;
    vec2 hit_info;
    vec3 normal;
};

// Warning: does NOT update the seed! You need to do that yourself.
light_sample sample_light(
    uvec4 rand32,
    ray_cone rc,
    vec3 pos,
    float min_dist,
    float max_dist
){
    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);

    light_sample ls;
    ls.infinitesimal = true;
    ls.color = vec3(0);
    ls.dir = vec3(0);
    ls.dist = max_dist;
    ls.pdf = 0.0f;
    ls.instance_id = NULL_INSTANCE_ID;
    ls.primitive_id = 0;
    ls.hit_info = vec2(0);
    ls.normal = vec3(0);

    vec4 u = vec4(rand32) * INV_UINT32_MAX;

    float local_pdf = 0.0f;
    if((u.x -= point_prob) < 0)
    { // Point light
        ls.instance_id = POINT_LIGHT_INSTANCE_ID;
        float weight = 0;
        random_sample_point_light(pos, u.y, int(scene_metadata.point_light_count), weight, ls.primitive_id);

        ls.pdf = point_prob / weight;

        point_light pl = point_lights.lights[ls.primitive_id];
        sample_point_light(pl, u.zw, pos, ls.dir, ls.dist, ls.color, local_pdf);

        if(local_pdf <= 0.0f)
        {
            // Delta point lights do not have a surface normal.  Avoid
            // normalizing and octahedrally packing the zero vector.
            ls.normal = vec3(0);
            ls.hit_info = vec2(0);
        }
        else
        {
            vec3 p = pos + ls.dir * ls.dist;
            ls.normal = normalize(p - pl.pos);
            ls.hit_info = octahedral_pack(ls.normal) * 0.5f + 0.5f;
        }
    }
    else if((u.x -= triangle_prob) < 0)
    { // triangle light
        int selected_index = clamp(int(u.y*scene_metadata.tri_light_count), 0, int(scene_metadata.tri_light_count-1));

        ls.pdf = triangle_prob / max(scene_metadata.tri_light_count, 1);

        tri_light tl = tri_lights.lights[selected_index];

        ls.instance_id = tl.instance_id;
        ls.primitive_id = tl.primitive_id;

        vec3 A = tl.pos[0]-pos;
        vec3 B = tl.pos[1]-pos;
        vec3 C = tl.pos[2]-pos;

        vec3 edge_ab = B-A;
        vec3 edge_ac = C-A;
        vec3 geometric_cross = cross(edge_ab, edge_ac);
        float area2 = length(geometric_cross);
        float edge_scale2 = max(dot(edge_ab, edge_ab), dot(edge_ac, edge_ac));
        bool valid_triangle =
            stereo_v2_finite_vec3(A) && stereo_v2_finite_vec3(B) &&
            stereo_v2_finite_vec3(C) && stereo_v2_finite_float(area2) &&
            stereo_v2_finite_float(edge_scale2) &&
            area2 > max(1e-12f, edge_scale2 * 1e-7f);

        vec3 bary = vec3(0);
        if(valid_triangle)
        {
            ls.dir = sample_triangle_light(u.zw, A, B, C, local_pdf);
            ls.dist = ray_plane_intersection_dist(ls.dir, A, B, C);
            bary = get_barycentric_coords(ls.dir*ls.dist, A, B, C);
            ls.hit_info = bary.yz;
            ls.normal = normalize(cross(
                tl.pos[2] - tl.pos[0],
                tl.pos[1] - tl.pos[0]
            ));

            ls.color = r9g9b9e5_to_rgb(tl.emission_factor);
            valid_triangle =
                stereo_v2_finite_float(local_pdf) && local_pdf > 0.0f &&
                stereo_v2_finite_vec3(ls.dir) &&
                stereo_v2_finite_float(ls.dist) && ls.dist > 2.0f*min_dist &&
                all(greaterThanEqual(bary, vec3(-1e-4f))) &&
                all(lessThanEqual(bary, vec3(1.0001f))) &&
                stereo_v2_finite_vec3(ls.normal) &&
                stereo_v2_finite_vec3(ls.color);
        }

        if(valid_triangle && tl.emission_tex_id >= 0)
        { // Textured emissive triangle, so read texture.
            vec2 uvs[3] = {
                unpackHalf2x16(tl.uv[0]),
                unpackHalf2x16(tl.uv[1]),
                unpackHalf2x16(tl.uv[2])
            };
            vec2 uv = bary.x * uvs[0] + bary.y * uvs[1] + bary.z * uvs[2];
            ray_cone_apply_dist(ls.dist, rc);
            vec2 puvdx;
            vec2 puvdy;
            ray_cone_gradients(
                rc,
                ls.dir,
                ls.normal,
                pos + ls.dir * ls.dist,
                uv,
                tl.pos,
                uvs,
                puvdx,
                puvdy
            );
            ls.color *= textureGrad(
                textures[nonuniformEXT(tl.emission_tex_id)],
                uv, puvdx, puvdy
            ).rgb;
            valid_triangle = stereo_v2_finite_vec2(uv) &&
                stereo_v2_finite_vec2(puvdx) &&
                stereo_v2_finite_vec2(puvdy) &&
                stereo_v2_finite_vec3(ls.color);
        }

        if(!valid_triangle)
        {
            ls.instance_id = NULL_INSTANCE_ID;
            local_pdf = 0.0f;
            ls.pdf = 0.0f;
            ls.color = vec3(0);
            ls.dir = vec3(0);
            ls.dist = max_dist;
            ls.hit_info = vec2(0);
            ls.normal = vec3(0);
        }
    }
    else if((u.x -= envmap_prob) < 0)
    { // Envmap
        rand32 += uvec4(12); // Make 'values' not correlate with future RNG samples
        pcg4d(rand32);
        ls.color = sample_environment_map(rand32.xyz, ls.dir, ls.dist, local_pdf);

        ls.instance_id = ENVMAP_INSTANCE_ID;
        ls.primitive_id = floatBitsToUint(local_pdf * envmap_prob);
        ls.hit_info = octahedral_pack(ls.dir) * 0.5f + 0.5f;
        ls.dist = max_dist;

        ls.pdf = envmap_prob;
    }
    else if((u.x -= dir_prob) < 0)
    { // Directional light
        int selected_index = clamp(
            int(u.y * scene_metadata.directional_light_count),
            0, int(scene_metadata.directional_light_count)-1
        );
        directional_light dl = directional_lights.lights[selected_index];

        sample_directional_light(dl, u.zw, ls.dir, ls.color, local_pdf);
        ls.instance_id = DIRECTIONAL_LIGHT_INSTANCE_ID;
        ls.primitive_id = floatBitsToUint(local_pdf * dir_prob);
        ls.hit_info = octahedral_pack(ls.dir) * 0.5f + 0.5f;

        ls.pdf = dir_prob / scene_metadata.directional_light_count;
    }

    ls.infinitesimal = local_pdf <= 0;
    if(!ls.infinitesimal) ls.pdf *= local_pdf;

    if(ls.instance_id != NULL_INSTANCE_ID &&
       (!stereo_v2_finite_vec3(ls.color) ||
        !stereo_v2_finite_vec3(ls.dir) ||
        !(ls.dist > 0.0f && ls.dist <= FLT_MAX) ||
        !(ls.pdf > 0.0f && ls.pdf <= FLT_MAX) ||
        !stereo_v2_finite_vec2(ls.hit_info) ||
        !stereo_v2_finite_vec3(ls.normal)))
    {
        ls.instance_id = NULL_INSTANCE_ID;
        ls.infinitesimal = true;
        ls.color = vec3(0);
        ls.dir = vec3(0);
        ls.dist = max_dist;
        ls.pdf = 0.0f;
        ls.primitive_id = 0;
        ls.hit_info = vec2(0);
        ls.normal = vec3(0);
    }

    return ls;
}

bool allow_terminal_reconnection(inout bool as_head)
{
#ifdef USE_RECONNECTION_SHIFT
    as_head = true;
    return true;
#elif defined(USE_RANDOM_REPLAY_SHIFT)
    as_head = false;
    return false;
#elif defined(USE_HYBRID_SHIFT)
    bool head = as_head;
    as_head = true;
    return head;
#endif
}

float calculate_light_pdf(
    uint instance_id,
    uint primitive_id,
    float local_pdf,
    float envmap_pdf
){
    float point_prob, triangle_prob, dir_prob, envmap_prob;
    get_nee_sampling_probabilities(point_prob, triangle_prob, dir_prob, envmap_prob);

    if(instance_id == MISS_INSTANCE_ID)
    {
        return local_pdf * dir_prob / max(scene_metadata.directional_light_count, 1u) + envmap_pdf * envmap_prob;
    }
    else if(instance_id == NULL_INSTANCE_ID || local_pdf == 0)
        return 0;
    else if(instance_id == POINT_LIGHT_INSTANCE_ID)
    {
        return local_pdf * point_prob / max(scene_metadata.point_light_count, 1u);
    }
    else
    { // Tri light
        return local_pdf * triangle_prob / max(scene_metadata.tri_light_count, 1u);
    }
    return 0;
}

bool generate_nee_vertex(
    uvec4 rand32,
    domain d,
    out reconnection_vertex vertex,
    out vec3 vertex_normal,
    out vec3 vertex_dir,
    out float vertex_dist,
    out float nee_pdf
){
    light_sample ls = sample_light(
        rand32,
        d.rc,
        d.pos,
        TR_RESTIR.min_ray_dist,
        TR_RESTIR.max_ray_dist
    );

    if(ls.instance_id == POINT_LIGHT_INSTANCE_ID && ls.infinitesimal)
        ls.color /= ls.dist * ls.dist;

    vertex.instance_id = ls.instance_id;
    vertex.primitive_id = ls.primitive_id;
    vertex.hit_info = ls.hit_info;
    vertex.radiance_estimate = ls.color;
    // Incident direction is not reported from here, it's filled by the caller
    // afterwards.
    vertex.incident_direction = vec3(0, 0, 1);
    vertex_normal = ls.normal;
    vertex_dir = ls.dir;
    vertex_dist = ls.dist;
    nee_pdf = ls.pdf;

    return ls.infinitesimal;
}

bool generate_bsdf_vertex(
    uvec4 rand32,
    vec3 dir,
    bool in_past,
    domain cur_domain,
    uint bounce_index,
    float regularization,
    // Geometry is valid for every non-null vertex; material/TBN continuation
    // data is valid only when true is returned.
    out domain next_domain,
    out reconnection_vertex vertex,
    out float nee_pdf
){
    intersection_info info;
    hit_info hi;
#ifdef RESTIR_TEMPORAL
    if(in_past) hi = trace_prev_ray(rand32.w, cur_domain.pos, dir);
    else
#endif
        hi = trace_ray(rand32.w, cur_domain.pos, dir);

#if !defined(ASSUME_UNCHANGED_ACCELERATION_STRUCTURES) && defined(RESTIR_TEMPORAL) && !defined(STEREO_RESTIR_TEMPORAL_SOURCE)
    const bool get_in_past = in_past;
#else
    const bool get_in_past = false;
#endif
    bool bounces = get_intersection_info(cur_domain.pos, dir, cur_domain.rc, hi, bounce_index, get_in_past, regularization, info, vertex);

#if defined(NEE_SAMPLE_POINT_LIGHTS) || defined(NEE_SAMPLE_EMISSIVE_TRIANGLES) || defined(NEE_SAMPLE_DIRECTIONAL_LIGHTS) || defined(NEE_SAMPLE_ENVMAP)
    nee_pdf = calculate_light_pdf(
        vertex.instance_id, vertex.primitive_id, info.local_pdf, info.envmap_pdf
    );
#else
    nee_pdf = 0;
#endif

    // Terminal vertices still provide the geometric endpoint needed by a
    // reconnection Jacobian; only material/TBN continuation data is absent.
    if(vertex.instance_id != NULL_INSTANCE_ID)
    {
        next_domain.pos = info.vd.pos;
        next_domain.flat_normal = info.vd.hard_normal;
        next_domain.view = dir;
    }

    if(!bounces || bounce_index == MAX_BOUNCES-1)
        return false;

    next_domain.mat = info.mat;
    next_domain.mat.emission = vertex.radiance_estimate;
    next_domain.rc = cur_domain.rc;
    ray_cone_apply_dist(distance(cur_domain.pos, next_domain.pos), next_domain.rc);
    // TODO: Apply curvature?
    next_domain.tbn = create_tangent_space(info.vd.mapped_normal);
    next_domain.tview = view_to_tangent_space(next_domain.view, next_domain.tbn);
    next_domain.primary_camera_distance = cur_domain.primary_camera_distance;

    return true;
}

bool replay_path_nee_leaf(
    int bounce_index,
    inout uint path_seed,
    inout vec3 path_throughput,
    inout vec4 primary_bsdf,
    inout domain src,
    bool in_past,
    inout bool head_allows_reconnection,
    inout bool reconnected
){
    ray_cone_apply_roughness(src.mat.roughness, src.rc);

    vec3 candidate_dir = vec3(0);
    vec3 candidate_normal = vec3(0);
    float candidate_dist = 0.0f;
    float nee_pdf = 0.0f;
    uvec4 rand32 = pcg1to4(path_seed);
    reconnection_vertex vertex;
    bool extremity = generate_nee_vertex(rand32, src, vertex, candidate_normal, candidate_dir, candidate_dist, nee_pdf);

    if(bounce_index == 0)
        bias_ray(src.pos, candidate_dir, candidate_dist, src);

    if(vertex.instance_id == NULL_INSTANCE_ID)
        return false;

    reconnected = allow_reconnection(candidate_dist, src.mat, false, head_allows_reconnection);

    rand32.w += 7u;
    vec3 tdir = candidate_dir * src.tbn;
    bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
    float bsdf_pdf = ggx_bsdf_pdf(tdir, src.tview, src.mat, lobes);

    path_throughput *= get_bounce_throughput(
        bounce_index, src, candidate_dir, lobes, primary_bsdf
    ) / nee_pdf;
    path_throughput *=
#ifdef RESTIR_TEMPORAL
        in_past ? test_prev_visibility(
            rand32.w, src.pos, candidate_dir, candidate_dist,
            src.flat_normal, candidate_normal
        ) :
#endif
        test_visibility(
            rand32.w, src.pos, candidate_dir, candidate_dist,
            src.flat_normal, candidate_normal
        );

    src.mat.emission = vertex.radiance_estimate;
    return true;
}

uint stereo_v2_classify_bsdf_endpoint(uint instance_id)
{
    if(instance_id == NULL_INSTANCE_ID)
        return STEREO_V2_ENDPOINT_INVALID;
    if(instance_id == MISS_INSTANCE_ID || instance_id == ENVMAP_INSTANCE_ID)
        return STEREO_V2_ENDPOINT_ENVIRONMENT;
    return STEREO_V2_ENDPOINT_EMISSIVE;
}

bool replay_path_bsdf_bounce(
    int bounce_index,
    inout uint path_seed,
    inout vec3 path_throughput,
    inout vec4 primary_bsdf,
    inout float regularization,
    inout domain src,
    bool in_past,
    inout bool head_allows_reconnection,
    inout bool reconnected,
    out uint endpoint_technique
){
    endpoint_technique = STEREO_V2_ENDPOINT_INVALID;
    uvec4 rand32 = pcg1to4(path_seed);

    vec4 u = vec4(rand32) * INV_UINT32_MAX;
    vec3 tdir = vec3(0,0,1);
    bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
    uint sampled_lobe = 0;
    float bsdf_pdf = 0;
    float bsdf_mis_pdf = 0;
    stereo_v2_bsdf_sample_lobe(u, src.tview, src.mat, tdir, lobes, bsdf_pdf, bsdf_mis_pdf, sampled_lobe);

    // Do not submit a zero or non-finite ray after an unsupported/malformed
    // fixed replay event. replay_path() turns this into a premature end.
    float tdir_length2 = dot(tdir, tdir);
    vec3 sampled_throughput = modulate_bsdf(src.mat, lobes);
    if(!stereo_v2_replay_valid ||
       !(tdir_length2 > 1e-20f && tdir_length2 <= FLT_MAX) ||
       !(bsdf_pdf >= 0.0f && bsdf_pdf <= FLT_MAX) ||
       !(bsdf_mis_pdf >= 0.0f && bsdf_mis_pdf <= FLT_MAX) ||
       !all(greaterThanEqual(sampled_throughput, vec3(0.0f))) ||
       !all(lessThanEqual(sampled_throughput, vec3(FLT_MAX))))
        return false;

    if(bounce_index == 0)
        bias_ray_origin(src.pos, sampled_lobe == MATERIAL_LOBE_TRANSMISSION, src);

    update_regularization(bsdf_pdf, regularization);
    ray_cone_apply_roughness(sampled_lobe == MATERIAL_LOBE_DIFFUSE ? 1.0f : src.mat.roughness, src.rc);
    if(bsdf_pdf == 0) bsdf_pdf = 1;
    vec3 dir = src.tbn * tdir;

    path_throughput *= get_bounce_throughput_from_bsdf(
        bounce_index, src, dir, lobes, sampled_throughput, primary_bsdf
    ) / bsdf_pdf;

    float nee_pdf;
    domain dst;
    reconnection_vertex vertex;

    bool bounces = generate_bsdf_vertex(rand32, dir, in_past, src, bounce_index, regularization, dst, vertex, nee_pdf);
    if(!bounces)
    {
        endpoint_technique = stereo_v2_classify_bsdf_endpoint(vertex.instance_id);
        src.mat.emission = vertex.radiance_estimate;
        reconnected = false;
        return false;
    }
    reconnected = allow_reconnection(
        distance(src.pos, dst.pos), dst.mat, true, head_allows_reconnection
    );
    src = dst;
    return bounces;
}

// Will return false if the path ends before the given bounce count was reached.
// Set end_nee = true if the last bounce is selected via next event estimation
// instead of BSDF sampling.
//
// Return value:
// 0 - ended in a normal vertex
// 1 - ended in a terminal vertex
// 2 - ended prematurely
//
// If you expect reconnection after replay_path, only 0 is a valid path. If you
// expect to trace the entire path, both 0 and 1 are valid paths.
int replay_path(
    inout domain src,
    uint seed,
    int path_length,
    bool end_nee,
    bool fail_on_reconnect,
    bool fail_on_last_unconnected,
    bool in_past,
    inout float regularization,
    out vec3 throughput,
    out vec4 primary_bsdf,
    out uint endpoint_technique
){
    throughput = vec3(1.0f);
    primary_bsdf = vec4(0);
    endpoint_technique = STEREO_V2_ENDPOINT_INVALID;

    int end_state = 0;

    bool head_allows_reconnection = allow_initial_reconnection(src.mat);
    for(int bounce = 0; bounce < min(end_nee ? path_length-1 : path_length, MAX_BOUNCES); ++bounce)
    {
        // Eat NEE sample
        if(!RESTIR_DI)
            pcg1to4(seed);

        bool reconnected = false;
        uint bounce_endpoint;
        bool bounces = replay_path_bsdf_bounce(
            bounce, seed, throughput, primary_bsdf, regularization, src,
            in_past, head_allows_reconnection, reconnected, bounce_endpoint
        );

        if(!stereo_v2_replay_valid)
            return 2;

        if(fail_on_reconnect && reconnected)
            return 2;

        if(!bounces)
        {
            if(bounce == path_length-1)
            {
                end_state = 1;
                endpoint_technique = bounce_endpoint;
            }
            else end_state = 2;
            break;
        }
    }

    if(fail_on_last_unconnected && !head_allows_reconnection)
        return 2;

    if(end_nee && end_state == 0)
    {
        // NEE paths are always terminal.
        bool reconnected = false;
        bool success = replay_path_nee_leaf(path_length-1, seed, throughput, primary_bsdf, src, in_past, head_allows_reconnection, reconnected);
        if(!success || (fail_on_reconnect && reconnected))
            end_state = 2;
        else
        {
            end_state = 1;
            endpoint_technique = STEREO_V2_ENDPOINT_NEE;
        }
    }
    return end_state;
}

void update_tail_radiance(domain tail_domain, float regularization, bool end_nee, uint tail_length, uint tail_rng_seed, inout vec3 radiance, inout vec3 tail_dir)
{
    vec3 path_throughput = vec3(1.0f);

    for(int bounce = 0; bounce < min(end_nee ? tail_length-1 : tail_length, MAX_BOUNCES); ++bounce)
    {
        // Eat NEE sample
        pcg1to4(tail_rng_seed);

        uvec4 rand32 = pcg1to4(tail_rng_seed);

        vec4 u = vec4(rand32) * INV_UINT32_MAX;
        vec3 tdir = vec3(0,0,1);
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        uint sampled_lobe = 0;
        float bsdf_pdf = 0.0f;
        float bsdf_mis_pdf = 0;
        stereo_v2_bsdf_sample_lobe(u, tail_domain.tview, tail_domain.mat, tdir, lobes, bsdf_pdf, bsdf_mis_pdf, sampled_lobe);
        float tdir_length2 = dot(tdir, tdir);
        vec3 sampled_throughput = modulate_bsdf(tail_domain.mat, lobes);
        if(!stereo_v2_replay_valid ||
           !(tdir_length2 > 1e-20f && tdir_length2 <= FLT_MAX) ||
           !(bsdf_pdf >= 0.0f && bsdf_pdf <= FLT_MAX) ||
           !(bsdf_mis_pdf >= 0.0f && bsdf_mis_pdf <= FLT_MAX) ||
           !all(greaterThanEqual(sampled_throughput, vec3(0.0f))) ||
           !all(lessThanEqual(sampled_throughput, vec3(FLT_MAX))))
            return;
        vec3 dir = tail_domain.tbn * tdir;
        update_regularization(bsdf_pdf, regularization);

        if(bsdf_pdf == 0) bsdf_pdf = 1;

        if(bounce != 0)
        {
            path_throughput *= sampled_throughput;
#ifdef USE_PRIMARY_SAMPLE_SPACE
            path_throughput /= bsdf_pdf;
#endif
        }
        //else tail_dir = tail_domain.tbn * tdir;

        domain dst;
        reconnection_vertex vertex;
        float nee_pdf;
        bool bounces = generate_bsdf_vertex(rand32, dir, false, tail_domain, bounce, regularization, dst, vertex, nee_pdf);

        // Terminal rays define vertex.radiance_estimate, not dst.
        radiance = path_throughput * vertex.radiance_estimate;
        if(!bounces)
            return;

        tail_domain = dst;
    }

    if(end_nee)
    {
        // NEE paths are always terminal.
        vec3 candidate_dir = vec3(0);
        vec3 candidate_normal = vec3(0);
        float candidate_dist = 0.0f;
        float nee_pdf = 0.0f;
        uvec4 rand32 = pcg1to4(tail_rng_seed);
        reconnection_vertex vertex;
        bool extremity = generate_nee_vertex(rand32, tail_domain, vertex, candidate_normal, candidate_dir, candidate_dist, nee_pdf);

        if(vertex.instance_id == NULL_INSTANCE_ID)
            return;

        rand32.w += 7u;

        float visibility =
            self_shadow(-tail_domain.view, tail_domain.flat_normal, candidate_dir, tail_domain.mat) *
            test_visibility(
                rand32.w, tail_domain.pos, candidate_dir, candidate_dist,
                tail_domain.flat_normal, candidate_normal
            );

        path_throughput *= visibility;
        if(tail_length <= 1)
            ; //tail_dir = candidate_dir;
        else
        {
            vec3 tdir = candidate_dir * tail_domain.tbn;
            bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
            ggx_bsdf(tdir, tail_domain.tview, tail_domain.mat, lobes);
            path_throughput *= modulate_bsdf(tail_domain.mat, lobes);
#ifdef USE_PRIMARY_SAMPLE_SPACE
            path_throughput /= nee_pdf;
#endif
        }
        radiance = path_throughput * vertex.radiance_estimate;

    }
}

bool reconnection_shift_map(
    inout uint seed,
    inout restir_sample rs,
#ifdef RESTIR_TEMPORAL
    // If true, rs is defined in the current frame and is shifted into the
    // previous frame.
    // If false, rs is defined in the previous frame and is shifted into the
    // current frame.
    bool cur_to_prev,
#endif
    domain to_domain,
    bool do_visibility_test,
    bool update_sample,
    out float jacobian,
    out vec3 contribution,
    out vec4 primary_bsdf
){
#ifndef RESTIR_TEMPORAL
    const bool cur_to_prev = false;
#endif

    jacobian = 1;
    contribution = vec3(0);
    primary_bsdf = vec4(0);

    if(rs.vertex.instance_id == NULL_INSTANCE_ID || rs.vertex.instance_id == UNCONNECTED_PATH_ID)
        return false;

    ray_cone_apply_roughness(rs.head_lobe == MATERIAL_LOBE_DIFFUSE ? 1.0f : to_domain.mat.roughness, to_domain.rc);

    float regularization = 1;
    resolved_vertex to;
    if(!resolve_reconnection_vertex(rs, !cur_to_prev, to_domain, regularization, to))
    {
        // Failed to reconnect, vertex may have ceased to exist.
        return false;
    }

    bias_ray(to_domain.pos, to.dir, to.dist, to_domain);

    vec3 emission = to.emission;
    if(rs.tail_length >= 1)
    {
        // The reconnection vertex wasn't the last path vertex, so we need the
        // full material data too now.
        float nee_pdf;
        vertex_data vd = get_interpolated_vertex(
            to.dir,
            rs.vertex.hit_info,
            int(rs.vertex.instance_id),
            int(rs.vertex.primitive_id)
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
            , to_domain.pos, nee_pdf
#endif
        );

        ray_cone rc = to_domain.rc;
        ray_cone_apply_dist(to.dist, rc);
        vec2 puvdx;
        vec2 puvdy;
        ray_cone_gradients(
            rc,
            to.dir,
            vd.hard_normal,
            vd.pos,
            vd.uv.xy,
            vd.triangle_pos,
            vd.triangle_uv,
            puvdx, puvdy
        );

        sampled_material mat = sample_material(int(rs.vertex.instance_id), vd, puvdx, puvdy);
        apply_regularization(regularization, mat);
        ray_cone_apply_roughness(rs.tail_lobe == MATERIAL_LOBE_DIFFUSE ? 1.0f : mat.roughness, rc);

        mat3 tbn = create_tangent_space(vd.mapped_normal);
        vec3 tview = -to.dir * tbn;
        vec3 incident_dir = rs.vertex.incident_direction * tbn;

        // Turn radiance into emission
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        float pdf = ggx_bsdf_lobe_pdf(rs.tail_lobe, incident_dir, tview, mat, lobes);
        update_regularization(pdf, regularization);
        vec3 bsdf = modulate_bsdf(mat, lobes);

        // Optionally, update radiance based on tail path in the timeframe of
        // to_domain. This is only needed for temporal reuse.
#if defined(RESTIR_TEMPORAL) && !defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        if(!cur_to_prev)
        {
            domain tail_domain;
            tail_domain.mat = mat;
            tail_domain.pos = vd.pos;
            tail_domain.tbn = tbn;
            tail_domain.flat_normal = vd.hard_normal;
            tail_domain.view = to.dir;
            tail_domain.tview = tview;
            tail_domain.rc = rc;
            update_tail_radiance(tail_domain, regularization, rs.nee_terminal, rs.tail_length, rs.tail_rng_seed, rs.vertex.radiance_estimate, rs.vertex.incident_direction);
        }
#endif

        emission = bsdf * rs.vertex.radiance_estimate;
    }

    contribution =
        get_bounce_throughput(0, to_domain, to.dir, to.lobes, primary_bsdf) * emission;

    if(do_visibility_test)
    {
#ifdef RESTIR_TEMPORAL
        contribution *= cur_to_prev ?
            test_prev_visibility(
                seed, to_domain.pos, to.dir, to.dist,
                to_domain.flat_normal, to.normal
            ) :
            test_visibility(
                seed, to_domain.pos, to.dir, to.dist,
                to_domain.flat_normal, to.normal
            );
#else
        contribution *= test_visibility(
            seed, to_domain.pos, to.dir, to.dist,
            to_domain.flat_normal, to.normal
        );
#endif
    }

    float half_jacobian = reconnection_shift_half_jacobian(to.dir, to.dist, to.normal);

    jacobian = half_jacobian / rs.base_path_jacobian_part;
    if(isinf(jacobian) || isnan(jacobian)) jacobian = 0;

    if(update_sample)
    {
        rs.base_path_jacobian_part = half_jacobian;
    }
    return true;
}

bool random_replay_shift_map(
    inout uint seed,
    inout restir_sample rs,
#ifdef RESTIR_TEMPORAL
    // If true, rs is defined in the current frame and is shifted into the
    // previous frame.
    // If false, rs is defined in the previous frame and is shifted into the
    // current frame.
    bool cur_to_prev,
#endif
    domain to_domain,
    bool update_sample,
    out float jacobian,
    out vec3 contribution,
    out vec4 primary_bsdf
){
#ifndef RESTIR_TEMPORAL
    const bool cur_to_prev = false;
#endif

    jacobian = 1;
    contribution = vec3(0);
    primary_bsdf = vec4(0);

    if(rs.vertex.instance_id == NULL_INSTANCE_ID)
        return false;

    vec3 throughput = vec3(1);
    float regularization = 1.0f;
    bool fixed_replay = (rs.support_flags & STEREO_V2_PATH_ELIGIBLE) != 0u;
    if(fixed_replay)
        stereo_v2_begin_fixed_replay(
            rs.packed_lobes, rs.bsdf_lobe_count, 0u, true
        );
    uint replayed_endpoint;
    int replay_status = replay_path(
        to_domain,
        rs.head_rng_seed,
        int(rs.head_length + 1 + rs.tail_length),
        rs.nee_terminal,
        false,
        false,
        cur_to_prev,
        regularization,
        throughput,
        primary_bsdf,
        replayed_endpoint
    );
    float replay_probability = stereo_v2_target_lobe_probability;
    bool replay_valid = !fixed_replay ||
        stereo_v2_fixed_replay_consumed(rs.bsdf_lobe_count);
    if(fixed_replay)
        stereo_v2_end_fixed_replay();
    if(replay_status == 2 || !replay_valid ||
       (fixed_replay && replayed_endpoint != rs.endpoint_technique))
    {
        // Failed to replay path here, so contribution is zero.
        return false;
    }
    if(fixed_replay)
    {
        if(isnan(rs.source_lobe_probability) ||
           isinf(rs.source_lobe_probability) ||
           rs.source_lobe_probability <= 0.0f)
            return false;
        jacobian = replay_probability / rs.source_lobe_probability;
        if(isnan(jacobian) || isinf(jacobian) || jacobian <= 0.0f)
            return false;
        if(update_sample)
            rs.source_lobe_probability = replay_probability;
    }
    contribution = throughput * to_domain.mat.emission;
    return true;
}

bool hybrid_shift_map(
    inout uint seed,
    inout restir_sample rs,
#ifdef RESTIR_TEMPORAL
    // If true, rs is defined in the current frame and is shifted into the
    // previous frame.
    // If false, rs is defined in the previous frame and is shifted into the
    // current frame.
    bool cur_to_prev,
#endif
    domain to_domain,
    bool do_visibility_test,
    bool update_sample,
    out float jacobian,
    out vec3 contribution,
    out vec4 primary_bsdf
){
#ifndef RESTIR_TEMPORAL
    const bool cur_to_prev = false;
#endif

    jacobian = 1;
    contribution = vec3(0);
    primary_bsdf = vec4(0);

    if(rs.vertex.instance_id == NULL_INSTANCE_ID)
        return false;

    vec3 throughput = vec3(1);
    float regularization = 1.0f;
    bool has_reconnection = rs.vertex.instance_id != UNCONNECTED_PATH_ID;
    bool fixed_replay = (rs.support_flags & STEREO_V2_PATH_ELIGIBLE) != 0u;
    float replay_probability = 1.0f;
    if(!has_reconnection || rs.head_length != 0)
    {
        if(fixed_replay)
            stereo_v2_begin_fixed_replay(
                rs.packed_lobes, rs.bsdf_lobe_count, 0u, true
            );
        uint replayed_endpoint;
        int replay_status = replay_path(
            to_domain,
            rs.head_rng_seed,
            int(rs.head_length) + (has_reconnection ? 0 : 1),
            !has_reconnection && rs.nee_terminal,
            true,
            has_reconnection,
            cur_to_prev,
            regularization,
            throughput,
            primary_bsdf,
            replayed_endpoint
        );
        replay_probability = stereo_v2_target_lobe_probability;
        uint expected_replayed_lobes = has_reconnection ?
            rs.head_length : rs.bsdf_lobe_count;
        bool replay_valid = !fixed_replay ||
            stereo_v2_fixed_replay_consumed(expected_replayed_lobes);
        if(fixed_replay)
            stereo_v2_end_fixed_replay();

        if(!replay_valid)
            return false;

        if(!has_reconnection)
        { // This path has no reconnection so it's just a random replay path.
            if(replay_status == 2) // Failed to replay path
                return false;
            if(fixed_replay && replayed_endpoint != rs.endpoint_technique)
                return false;
            if(fixed_replay)
            {
                if(isnan(rs.source_lobe_probability) ||
                   isinf(rs.source_lobe_probability) ||
                   rs.source_lobe_probability <= 0.0f)
                    return false;
                jacobian = replay_probability / rs.source_lobe_probability;
                if(isnan(jacobian) || isinf(jacobian) || jacobian <= 0.0f)
                    return false;
                if(update_sample)
                    rs.source_lobe_probability = replay_probability;
            }
            contribution = throughput * to_domain.mat.emission;
            return true;
        }
        else if(replay_status != 0) // Failed to replay path
            return false;
    }

    if(!allow_initial_reconnection(to_domain.mat))
        return false;

    if(fixed_replay)
    {
        bool head_supported = rs.head_lobe == MATERIAL_LOBE_ALL ?
            stereo_v2_nee_surface_supported(to_domain.mat) :
            stereo_v2_event_supported(rs.head_lobe, to_domain.mat);
        if(!head_supported)
            return false;
    }

    ray_cone_apply_roughness(rs.head_lobe == MATERIAL_LOBE_DIFFUSE ? 1.0f : to_domain.mat.roughness, to_domain.rc);

    resolved_vertex to;
    if(!resolve_reconnection_vertex(rs, !cur_to_prev, to_domain, regularization, to))
    {
        // Failed to reconnect, vertex may have ceased to exist.
        return false;
    }

    if(rs.head_length == 0)
        bias_ray(to_domain.pos, to.dir, to.dist, to_domain);

    float v0_pdf = rs.head_lobe == MATERIAL_LOBE_ALL ? to.nee_pdf : to.bsdf_pdf;
    float v1_pdf = 1.0f;

    vec3 emission = to.emission;
    if(rs.tail_length >= 1)
    {
        // The reconnection vertex wasn't the last path vertex, so we need the
        // full material data too now.
        float nee_pdf;
        vertex_data vd = get_interpolated_vertex(
            to.dir,
            rs.vertex.hit_info,
            int(rs.vertex.instance_id),
            int(rs.vertex.primitive_id)
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
            , to_domain.pos, nee_pdf
#endif
        );

        ray_cone rc = to_domain.rc;
        ray_cone_apply_dist(to.dist, rc);
        vec2 puvdx;
        vec2 puvdy;
        ray_cone_gradients(
            rc,
            to.dir,
            vd.hard_normal,
            vd.pos,
            vd.uv.xy,
            vd.triangle_pos,
            vd.triangle_uv,
            puvdx, puvdy
        );

        sampled_material mat = sample_material(int(rs.vertex.instance_id), vd, puvdx, puvdy);
        apply_regularization(regularization, mat);
        if(fixed_replay)
        {
            bool tail_supported = rs.tail_lobe == MATERIAL_LOBE_ALL ?
                stereo_v2_nee_surface_supported(mat) :
                stereo_v2_event_supported(rs.tail_lobe, mat);
            if(!tail_supported)
                return false;
        }
        ray_cone_apply_roughness(rs.tail_lobe == MATERIAL_LOBE_DIFFUSE ? 1.0f : mat.roughness, rc);
        mat3 tbn = create_tangent_space(vd.mapped_normal);

        bool allowed = true;
        if(!allow_reconnection(to.dist, mat, true, allowed))
            return false;

        vec3 tview = -to.dir * tbn;
        vec3 incident_dir = rs.vertex.incident_direction * tbn;

        // Turn radiance into to.emission
        bsdf_lobes lobes = bsdf_lobes(0,0,0,0);
        float bsdf_pdf = ggx_bsdf_lobe_pdf(rs.tail_lobe, incident_dir, tview, mat, lobes);
        v1_pdf = rs.tail_lobe == MATERIAL_LOBE_ALL ? rs.tail_nee_pdf : bsdf_pdf;
        update_regularization(bsdf_pdf, regularization);
        vec3 bsdf = modulate_bsdf(mat, lobes);

        // Optionally, update radiance based on tail path in the timeframe of
        // to_domain. This is only needed for temporal reuse.
#if defined(RESTIR_TEMPORAL) && !defined(ASSUME_UNCHANGED_RECONNECTION_RADIANCE)
        if(!cur_to_prev)
        {
            // Tail replay in the current implementation does not yet expose
            // its target discrete probability product. Keep the Native sample
            // valid, but prevent this updated record from entering stereo
            // fusion until full fixed-lobe tail replay is implemented.
            rs.support_flags &= ~STEREO_V2_PATH_ELIGIBLE;
            domain tail_domain;
            tail_domain.mat = mat;
            tail_domain.pos = vd.pos;
            tail_domain.tbn = tbn;
            tail_domain.flat_normal = vd.hard_normal;
            tail_domain.view = to.dir;
            tail_domain.tview = tview;
            tail_domain.rc = rc;
            update_tail_radiance(tail_domain, regularization, rs.nee_terminal, rs.tail_length, rs.tail_rng_seed, rs.vertex.radiance_estimate, rs.vertex.incident_direction);
        }
#endif

        emission = bsdf * rs.vertex.radiance_estimate;
        if(isnan(v1_pdf) || isinf(v1_pdf) || v1_pdf == 0)
        {
            v1_pdf = 0;
            emission = vec3(0);
        }
        else emission /= v1_pdf;
    }
    else
    {
        bool allowed = true;
        if(!allow_reconnection(to.dist, to_domain.mat, false, allowed))
            return false;
    }

    contribution = throughput * get_bounce_throughput(rs.head_length, to_domain, to.dir, to.lobes, primary_bsdf) * emission;

    if(isnan(v0_pdf) || isinf(v0_pdf) || v0_pdf == 0)
        contribution = vec3(0);
    else contribution /= v0_pdf;

    if(do_visibility_test)
    {
#ifdef RESTIR_TEMPORAL
        contribution *= cur_to_prev ?
            test_prev_visibility(
                seed, to_domain.pos, to.dir, to.dist,
                to_domain.flat_normal, to.normal
            ) :
            test_visibility(
                seed, to_domain.pos, to.dir, to.dist,
                to_domain.flat_normal, to.normal
            );
#else
        contribution *= test_visibility(
            seed, to_domain.pos, to.dir, to.dist,
            to_domain.flat_normal, to.normal
        );
#endif
    }

    float half_jacobian = v0_pdf * v1_pdf * reconnection_shift_half_jacobian(to.dir, to.dist, to.normal);

    jacobian = half_jacobian / rs.base_path_jacobian_part;
    if(fixed_replay)
    {
        if(isnan(rs.source_lobe_probability) ||
           isinf(rs.source_lobe_probability) ||
           rs.source_lobe_probability <= 0.0f)
            return false;
        jacobian *= replay_probability / rs.source_lobe_probability;
    }
    if(isinf(jacobian) || isnan(jacobian) || jacobian <= 0.0f)
        return false;

    if(update_sample)
    {
        rs.base_path_jacobian_part = half_jacobian;
        if(fixed_replay)
            rs.source_lobe_probability = replay_probability;
    }
    return true;
}

bool shift_map(
    inout uint seed,
    inout restir_sample rs,
#ifdef RESTIR_TEMPORAL
    // If true, rs is defined in the current frame and is shifted into the
    // previous frame.
    // If false, rs is defined in the previous frame and is shifted into the
    // current frame.
    bool cur_to_prev,
#endif
    domain to_domain,
    bool do_visibility_test,
    bool update_sample,
    out float jacobian,
    out vec3 contribution,
    out vec4 primary_bsdf
){
#ifdef USE_RECONNECTION_SHIFT
    return reconnection_shift_map(
        seed, rs,
#ifdef RESTIR_TEMPORAL
        cur_to_prev,
#endif
        to_domain, do_visibility_test, update_sample,
        jacobian, contribution, primary_bsdf
    );
#elif defined(USE_RANDOM_REPLAY_SHIFT)
    return random_replay_shift_map(
        seed, rs,
#ifdef RESTIR_TEMPORAL
        cur_to_prev,
#endif
        to_domain, update_sample,
        jacobian, contribution, primary_bsdf
    );
#else
    return hybrid_shift_map(
        seed, rs,
#ifdef RESTIR_TEMPORAL
        cur_to_prev,
#endif
        to_domain, do_visibility_test, update_sample,
        jacobian, contribution, primary_bsdf
    );
#endif
}
#endif

struct spatial_candidate_sampler
{
    vec3 view_pos;
    vec3 view_tangent;
    vec3 view_bitangent;
    vec4 proj_info;
};

spatial_candidate_sampler init_spatial_candidate_sampler(
    camera_data cam, vec3 pos, mat3 tbn, float max_plane_dist
){
    spatial_candidate_sampler scs;
    scs.view_pos = (cam.view * vec4(pos, 1)).xyz;
    scs.view_tangent = (mat3(cam.view) * tbn[0]) * max_plane_dist * 2.0f;
    scs.view_bitangent = (mat3(cam.view) * tbn[1]) * max_plane_dist * 2.0f;
    scs.proj_info.xy = cam.projection_info.zw;
    scs.proj_info.y = -scs.proj_info.y;
    scs.proj_info.zw = cam.pan.xy;
    return scs;
}

ivec2 spatial_candidate_pos(
    ivec2 p,
    ivec2 size,
    spatial_candidate_sampler scs,
    uint camera_index,
    uint sample_index,
    uint candidate_index,
    uint attempt_index
){
    uvec4 seed = uvec4(p, camera_index, sample_index) + attempt_index;
    vec2 u = generate_single_uniform_random(seed).xy;
    u = weyl(u.xy, int(candidate_index));

#ifdef NEIGHBOR_SAMPLE_ORIENTED_DISKS
    vec2 range = vec2(
        TR_RESTIR.min_spatial_radius,
        TR_RESTIR.max_spatial_radius - TR_RESTIR.min_spatial_radius
    );
    vec2 s = sample_ring(u, range.x, range.y);
    vec3 q = scs.view_pos + scs.view_tangent * s.x + scs.view_bitangent * s.y;
    if(!stereo_v2_finite_vec3(q) || abs(q.z) <= 1e-20f)
        return p;
    vec2 projected =
        (0.5f - q.xy / (scs.proj_info.xy * q.z) -
         0.5f * scs.proj_info.zw) * size;
    if(!stereo_v2_finite_vec2(projected))
        return p;
    return ivec2(mirror_wrap(round(projected), vec2(0), vec2(size)-0.01f));
#else
    vec2 range = vec2(
        TR_RESTIR.min_spatial_radius,
        TR_RESTIR.max_spatial_radius - TR_RESTIR.min_spatial_radius
    ) * size.x;
    vec2 s = sample_ring(u, range.x, range.y);
    return ivec2(mirror_wrap(p+round(s), vec2(0), vec2(size)-0.01f));
#endif
}

ivec2 spatial_candidate_pos(
    uint key,
    ivec2 p,
    ivec2 size,
    spatial_candidate_sampler scs,
    uint camera_index,
    uint sample_index,
    uint candidate_index
){
    return spatial_candidate_pos(
        p, size, scs, camera_index, sample_index, candidate_index, (key >> (candidate_index*2u))&3
    );
}

#ifdef RESTIR_TRUSTED_SPATIAL_MIS
// The spatial trace caller validates every target, UCW and Jacobian once before
// entering this trusted path. Packed confidences are finite and non-negative,
// and total_confidence includes canonical_confidence.
float mis_canonical_trusted(
    float canonical_confidence,
    float other_confidence,
    float total_confidence,
    float canonical_target_function_value,
    float canonical_in_other_target_function_value,
    float jacobian_canonical_to_other
){
    float w = canonical_confidence * canonical_target_function_value;
    float denominator = w +
        (total_confidence - canonical_confidence) *
        canonical_in_other_target_function_value *
        jacobian_canonical_to_other;
    if(!(denominator > 0.0f && denominator <= FLT_MAX))
        return 0.0f;

    return (other_confidence / total_confidence) * w / denominator;
}

float mis_noncanonical_trusted(
    float canonical_confidence,
    float other_confidence,
    float total_confidence,
    float other_target_function_value,
    float other_in_canonical_target_function_value,
    float jacobian_other_to_canonical
){
    float w = (total_confidence - canonical_confidence) *
        other_target_function_value;
    float denominator = w + canonical_confidence *
        other_in_canonical_target_function_value *
        jacobian_other_to_canonical;
    if(!(denominator > 0.0f && denominator <= FLT_MAX))
        return 0.0f;

    return (other_confidence / total_confidence) * w / denominator;
}

#else
// General entry points remain available to callers that have not established
// the spatial trace invariants above.
float mis_canonical(
    float canonical_confidence,
    float other_confidence,
    float total_confidence,
    float canonical_target_function_value,
    float canonical_in_other_target_function_value,
    float jacobian_canonical_to_other
){
    if(isnan(canonical_confidence) || isinf(canonical_confidence) ||
       isnan(other_confidence) || isinf(other_confidence) ||
       isnan(total_confidence) || isinf(total_confidence) ||
       isnan(canonical_target_function_value) ||
       isinf(canonical_target_function_value) ||
       isnan(canonical_in_other_target_function_value) ||
       isinf(canonical_in_other_target_function_value) ||
       isnan(jacobian_canonical_to_other) ||
       isinf(jacobian_canonical_to_other) ||
       canonical_confidence < 0.0f || other_confidence < 0.0f ||
       total_confidence <= 0.0f || canonical_target_function_value <= 0.0f ||
       canonical_in_other_target_function_value < 0.0f ||
       jacobian_canonical_to_other < 0.0f)
        return 0.0f;

    float w = canonical_confidence * canonical_target_function_value;
    float denominator = w +
        max(total_confidence - canonical_confidence, 0.0f) *
        canonical_in_other_target_function_value *
        jacobian_canonical_to_other;
    if(isnan(w) || isinf(w) || isnan(denominator) ||
       isinf(denominator) || denominator <= 0.0f)
        return 0.0f;

    float result = (other_confidence / total_confidence) * w / denominator;
    return !isnan(result) && !isinf(result) && result >= 0.0f ?
        result : 0.0f;
}

float mis_noncanonical(
    float canonical_confidence,
    float other_confidence,
    float total_confidence,
    float other_target_function_value,
    float other_in_canonical_target_function_value,
    float jacobian_other_to_canonical
){
    if(isnan(canonical_confidence) || isinf(canonical_confidence) ||
       isnan(other_confidence) || isinf(other_confidence) ||
       isnan(total_confidence) || isinf(total_confidence) ||
       isnan(other_target_function_value) ||
       isinf(other_target_function_value) ||
       isnan(other_in_canonical_target_function_value) ||
       isinf(other_in_canonical_target_function_value) ||
       isnan(jacobian_other_to_canonical) ||
       isinf(jacobian_other_to_canonical) ||
       canonical_confidence < 0.0f || other_confidence < 0.0f ||
       total_confidence <= 0.0f || other_target_function_value <= 0.0f ||
       other_in_canonical_target_function_value < 0.0f ||
       jacobian_other_to_canonical < 0.0f)
        return 0.0f;

    float w = max(total_confidence - canonical_confidence, 0.0f) *
        other_target_function_value;
    float denominator = w + canonical_confidence *
        other_in_canonical_target_function_value *
        jacobian_other_to_canonical;
    if(isnan(w) || isinf(w) || isnan(denominator) ||
       isinf(denominator) || denominator <= 0.0f)
        return 0.0f;

    float result = (other_confidence / total_confidence) * w / denominator;
    return !isnan(result) && !isinf(result) && result >= 0.0f ?
        result : 0.0f;
}
#endif

// https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s22699-fast-denoising-with-self-stabilizing-recurrent-blurs.pdf
float disocclusion_detect(vec3 normal1, vec3 pos1, vec3 pos2, float inv_max_plane_dist)
{
    return clamp(1.0f - abs(dot(normal1, pos2-pos1)) * inv_max_plane_dist, 0.0f, 1.0f);
}

#endif
