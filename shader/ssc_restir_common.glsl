#ifndef SSC_RESTIR_COMMON_GLSL
#define SSC_RESTIR_COMMON_GLSL

// Shared ABI and utilities for the two SSC ReSTIR V1 ray-generation passes.
//
// Reservoirs use the native four-image hybrid codec from restir_core.glsl.
// Each image is a 2D tiled atlas. reservoir_atlas_columns controls the layout:
//     tile = (slot % columns, slot / columns)
//     atlas = pixel + tile * display_size
// Bindings 6..9 are the read atlas and bindings 10..13 are the write atlas.
// Reprojection materializes history at stable slot coordinates for Phase A.
// The four-candidate compact path writes Phase A scratch in worklist order.
// Spatial uses the same order in the persistent strip, with fixed-slot overflow.

#ifndef MAX_BOUNCES
#error "SSC ReSTIR requires MAX_BOUNCES"
#endif
#ifndef CANONICAL_SAMPLES
#error "SSC ReSTIR requires CANONICAL_SAMPLES"
#endif
#ifndef RAY_MASK
#error "SSC ReSTIR requires RAY_MASK"
#endif
#ifndef VISIBILITY_RAY_MASK
#error "SSC ReSTIR requires VISIBILITY_RAY_MASK"
#endif

// V1 deliberately exposes only the hybrid shift mapping. Ignore a shift mode
// inherited from another renderer configuration.
#ifdef USE_RECONNECTION_SHIFT
#undef USE_RECONNECTION_SHIFT
#endif
#ifdef USE_RANDOM_REPLAY_SHIFT
#undef USE_RANDOM_REPLAY_SHIFT
#endif
#ifndef USE_HYBRID_SHIFT
#define USE_HYBRID_SHIFT
#endif

// SSC reconstruction consumes already modulated radiance. Keeping the native
// demodulated split here would require two per-slot radiance records.
#ifdef DEMODULATE_OUTPUT
#undef DEMODULATE_OUTPUT
#endif

// SSC V1 always samples explicit lights through the canonical path. Disabling
// the alternate raster-shadow path keeps these ray-generation passes
// independent of scene-raster descriptor set 2. restir_config still embeds the
// same scalar-layout parameter block for ABI compatibility.
#ifdef SHADE_ALL_EXPLICIT_LIGHTS
#undef SHADE_ALL_EXPLICIT_LIGHTS
#endif
struct shadow_mapping_parameters
{
    vec2 shadow_map_atlas_pixel_margin;
    float pcss_minimum_radius;
    float noise_scale;
    int pcf_samples;
    int omni_pcf_samples;
    int pcss_samples;
    int pad[1];
};
#define SCENE_RASTER_GLSL

#define RAY_TRACING
#include "restir.glsl"

layout(push_constant, scalar) uniform ssc_restir_push_constant_buffer
{
    restir_config config;
    uint sample_index;
    uint camera_index;
    uint slots;
    uint spatial_mode;
    uint baseline_size;
    uint spatial_samples;
    uint adaptive_samples;
    uint adaptive_max_probes;
    uint history_valid;
    uint rng_seed;
    uint reservoir_atlas_columns;
    float regularization_gamma;
} pc;

// Bindings 0..13 are declared by restir_core.glsl. The six sampled G-buffer
// bindings 0..5 are not read by these entry points; 6..13 are the reservoir
// atlas ABI described above.
layout(binding = 14, set = 0, r32ui) uniform readonly uimage2D ssc_cache_mask;
layout(binding = 15, set = 0, rgba32ui) uniform readonly uimage2DArray ssc_cache_first_hit;
#ifdef SSC_PARALLEL_SPATIAL
layout(binding = 16, set = 0, rg32ui)
#else
layout(binding = 16, set = 0, r32ui)
#endif
uniform readonly uimage2D ssc_shading_update_mask;
layout(binding = 17, set = 0, r32ui) uniform readonly uimage2D ssc_new_visible_mask;
layout(binding = 18, set = 0, rgba32f) uniform readonly image2DArray
    ssc_input_radiance;

// Mode 2/3 baseline lattice ABI. ranges has extent (B*B+1, 1); offsets is a
// row-major 2D tile of the linear offset table. ranges[i] and ranges[i+1]
// delimit one delta group in that linear table.
layout(binding = 19, set = 0, r32ui) uniform readonly uimage2D ssc_lattice_ranges;
layout(binding = 20, set = 0, rg32i) uniform readonly iimage2D ssc_lattice_offsets;

#ifdef SSC_RESTIR_EXPLICIT_WORKLIST
layout(binding = 21, set = 0, scalar) readonly buffer ssc_restir_worklist_buffer
{
    uint entries[];
} ssc_restir_worklist;
#endif

#ifdef SSC_RESTIR_AGE_TELEMETRY
layout(binding = 22, set = 0, r32ui) uniform writeonly uimage2DArray
    ssc_last_reservoir_update_frame;
#endif

// Phase A: output=source-parity scratch (input is unused).
// Spatial: input=source-parity scratch, output=destination persistent cache.
layout(binding = 23, set = 0, rgba32f) uniform image2DArray
    ssc_output_radiance;

// The legacy SSC passes use binding 15 for this optional block. ReSTIR V1
// already reserves binding 15 for FirstHit, so its diagnostics live at 24.
#define SSC_STATS_BINDING 24
#include "ssc_stats.glsl"
#undef SSC_STATS_BINDING

// restir_core's optional explicit-light path was authored for compute shaders.
// The screen coordinate has the same meaning for these ray-generation passes.
// FirstHit reconstructs an exact world-space position, so the depth-G-buffer
// origin correction must stay disabled.
#ifndef USE_POSITION
#define USE_POSITION
#endif
#ifdef PATH_SPACE_REGULARIZATION
#undef PATH_SPACE_REGULARIZATION
#define PATH_SPACE_REGULARIZATION pc.regularization_gamma
#endif
#ifndef SSC_COMPUTE_SPATIAL
#define gl_GlobalInvocationID gl_LaunchIDEXT
#endif
#include "restir_core.glsl"
#ifndef SSC_COMPUTE_SPATIAL
#undef gl_GlobalInvocationID
#endif

const uint SSC_RESTIR_SPATIAL_RESTIR = 0u;
const uint SSC_RESTIR_SPATIAL_BASELINE_LATTICE = 1u;
const uint SSC_RESTIR_SPATIAL_BASELINE_LATTICE_ADAPTIVE = 2u;

const uint SSC_RESTIR_INVALID_ID = 0xFFFFFFFFu;
const float SSC_RESTIR_PLANE_QUALITY_THRESHOLD = 0.99f;

bool ssc_restir_finite(float v)
{
    return !isnan(v) && !isinf(v);
}

bool ssc_restir_finite(vec2 v)
{
    return !any(isnan(v)) && !any(isinf(v));
}

bool ssc_restir_finite(vec3 v)
{
    return !any(isnan(v)) && !any(isinf(v));
}

bool ssc_restir_finite(vec4 v)
{
    return !any(isnan(v)) && !any(isinf(v));
}

float ssc_restir_nonnegative_finite(float v)
{
    return ssc_restir_finite(v) ? max(v, 0.0f) : 0.0f;
}

bool ssc_restir_update_reservoir(
    float random_value,
    inout reservoir r,
    float target_value,
    float resampling_weight,
    float confidence
){
    target_value = ssc_restir_nonnegative_finite(target_value);
    resampling_weight = ssc_restir_nonnegative_finite(resampling_weight);
    confidence = ssc_restir_nonnegative_finite(confidence);
    random_value = ssc_restir_finite(random_value) ?
        clamp(random_value, 0.0f, 1.0f) : 1.0f;

    float old_weight = ssc_restir_nonnegative_finite(r.sum_weight);
    float new_weight = old_weight + resampling_weight;
    bool select_sample = false;
    if(isinf(new_weight))
    {
        // Compare normalized weights when the mathematically correct sum is
        // outside FP32, then retain a saturated finite sum for the UCW.
        float scale = max(old_weight, resampling_weight);
        float normalized_old = old_weight / scale;
        float normalized_candidate = resampling_weight / scale;
        select_sample = random_value *
            (normalized_old + normalized_candidate) <
            normalized_candidate;
        r.sum_weight = 3.402823466e+38f;
    }
    else
    {
        r.sum_weight = new_weight;
        select_sample = random_value * r.sum_weight <
            resampling_weight;
    }
    r.confidence = min(
        ssc_restir_nonnegative_finite(r.confidence) + confidence,
        min(pc.config.max_confidence, 32767.0f)
    );

    if(resampling_weight > 0.0f && select_sample)
    {
        r.target_function_value = target_value;
        return true;
    }
    return false;
}

vec3 ssc_restir_finite_or_zero(vec3 v)
{
    return ssc_restir_finite(v) ? v : vec3(0.0f);
}

uint ssc_restir_slot_bits()
{
    return pc.slots == 0u ? 0u :
        (pc.slots >= 32u ? 0xFFFFFFFFu : ((1u << pc.slots) - 1u));
}

uint ssc_restir_visible_bits(uint mask_value)
{
    uint bits = ssc_restir_slot_bits();
    uint occupied = mask_value & bits;
    uint visible = (mask_value >> pc.slots) & bits;
    return occupied & visible;
}

bool ssc_restir_slot_visible(uint mask_value, uint slot)
{
    return slot < pc.slots &&
        (ssc_restir_visible_bits(mask_value) & (1u << slot)) != 0u;
}

bool ssc_restir_slot_updated(ivec2 pixel, uint slot)
{
    return slot < pc.slots &&
        (imageLoad(ssc_shading_update_mask, pixel).x & (1u << slot)) != 0u;
}

bool ssc_restir_slot_newly_visible(ivec2 pixel, uint slot)
{
    return slot < pc.slots &&
        (imageLoad(ssc_new_visible_mask, pixel).x & (1u << slot)) != 0u;
}

bool ssc_restir_in_bounds(ivec2 pixel)
{
    return all(greaterThanEqual(pixel, ivec2(0))) &&
        all(lessThan(pixel, ivec2(pc.config.display_size)));
}

ivec2 ssc_restir_reservoir_coord(ivec2 pixel, uint slot)
{
    uint columns = max(pc.reservoir_atlas_columns, 1u);
    uvec2 tile = uvec2(slot % columns, slot / columns);
    return pixel + ivec2(tile * pc.config.display_size);
}

bool ssc_restir_get_work_item(uvec3 launch_id, out ivec2 pixel, out uint slot)
{
#ifdef SSC_RESTIR_EXPLICIT_WORKLIST
    uint item = launch_id.x;
    if(item >= uint(ssc_restir_worklist.entries.length()) ||
       pc.config.display_size.x == 0u || pc.slots == 0u)
        return false;

    uint packed = ssc_restir_worklist.entries[item];
    uint pixel_index = packed / pc.slots;
    slot = packed % pc.slots;
    uint pixel_count = pc.config.display_size.x * pc.config.display_size.y;
    if(pixel_index >= pixel_count)
        return false;
    pixel = ivec2(
        pixel_index % pc.config.display_size.x,
        pixel_index / pc.config.display_size.x
    );
#else
    pixel = ivec2(launch_id.xy);
    slot = launch_id.z;
    if(!ssc_restir_in_bounds(pixel) || slot >= pc.slots)
        return false;
#endif

    // Checking U in both variants makes a stale/over-capacity worklist benign
    // and guarantees that U=0 records are never modified by either pass.
    return ssc_restir_slot_updated(pixel, slot);
}

void ssc_restir_mark_updated(ivec2 pixel, uint slot)
{
#ifdef SSC_RESTIR_AGE_TELEMETRY
    imageStore(
        ssc_last_reservoir_update_frame,
        ivec3(pixel, int(slot)),
        uvec4(pc.sample_index, 0u, 0u, 0u)
    );
#endif
}

bool ssc_restir_is_mesh(uvec4 hit)
{
    return hit.x != SSC_RESTIR_INVALID_ID;
}

bool ssc_restir_is_point_light(uvec4 hit)
{
    return hit.x == SSC_RESTIR_INVALID_ID &&
        hit.y != SSC_RESTIR_INVALID_ID;
}

bool ssc_restir_is_environment(uvec4 hit)
{
    return hit.x == SSC_RESTIR_INVALID_ID &&
        hit.y == SSC_RESTIR_INVALID_ID;
}

float ssc_restir_decode_unorm24(uint value)
{
    return float(value & 0x00FFFFFFu) / 16777215.0f;
}

vec2 ssc_restir_barycentrics(uvec4 hit)
{
    return vec2(
        ssc_restir_decode_unorm24(hit.z),
        ssc_restir_decode_unorm24(hit.w)
    );
}

vec3 ssc_restir_environment_direction(uvec4 hit)
{
    vec2 packed = vec2(
        ssc_restir_decode_unorm24(hit.z),
        ssc_restir_decode_unorm24(hit.w)
    ) * 2.0f - 1.0f;
    return octahedral_unpack(packed);
}

bool ssc_restir_mesh_topology_valid(uvec4 hit)
{
    if(!ssc_restir_is_mesh(hit) ||
       hit.x >= scene_metadata.instance_count)
        return false;

    uint index_count = uint(indices[nonuniformEXT(hit.x)].i.length());
    return index_count >= 3u && hit.y <= (index_count - 3u) / 3u;
}

// World position is independent of the view used to orient the surface normals.
bool ssc_restir_hit_position(
    camera_data cam,
    uvec4 hit,
    out vec3 position
){
    if(!ssc_restir_mesh_topology_valid(hit))
        return false;

    vec3 origin = cam.origin.xyz;
    vec2 barycentrics = ssc_restir_barycentrics(hit);
    float ignored_pdf = 0.0f;
    position = get_interpolated_vertex(
        vec3(0.0f, 0.0f, 1.0f), barycentrics,
        int(hit.x), int(hit.y)
#ifdef NEE_SAMPLE_EMISSIVE_TRIANGLES
        , origin, ignored_pdf
#endif
    ).pos;
    return true;
}

bool ssc_restir_domain_at(
    camera_data cam, ivec2 pixel, uvec4 hit, vec3 position, out domain d
)
{
    vec3 origin = cam.origin.xyz;
    vec2 barycentrics = ssc_restir_barycentrics(hit);
    vec3 to_surface = position - origin;
    float distance_to_surface = length(to_surface);
    if(!ssc_restir_finite(distance_to_surface) ||
       distance_to_surface <= pc.config.min_ray_dist)
        return false;
    vec3 view = to_surface / distance_to_surface;

    ivec2 cone_pixel = pixel;
    vec3 projection = get_camera_projection(cam, position);
    if(ssc_restir_finite(projection) && projection.z > 0.0f &&
       all(greaterThanEqual(projection.xy, vec2(0.0f))) &&
       all(lessThan(projection.xy, vec2(1.0f))))
    {
        cone_pixel = clamp(
            ivec2(
                projection.x * float(pc.config.display_size.x),
                (1.0f - projection.y) * float(pc.config.display_size.y)
            ),
            ivec2(0),
            ivec2(pc.config.display_size) - 1
        );
    }
    ray_cone primary_cone = init_pixel_ray_cone(
        cam.projection_info,
        cone_pixel,
        ivec2(pc.config.display_size)
    );
    hit_info primary_hit = hit_info(
        int(hit.x), int(hit.y), barycentrics
    );
    intersection_info info;
    reconnection_vertex ignored_candidate;
    if(!get_intersection_info(
        origin,
        view,
        primary_cone,
        primary_hit,
        0u,
        false,
        1.0f,
        info,
        ignored_candidate
    ))
        return false;

    d.mat = info.mat;
    d.pos = info.vd.pos;
    d.tbn = create_tangent_space(info.vd.mapped_normal);
    d.flat_normal = info.vd.hard_normal;
    d.view = normalize(d.pos - origin);
    d.tview = view_to_tangent_space(d.view, d.tbn);
    d.rc = primary_cone;
    ray_cone_apply_dist(distance(origin, d.pos), d.rc);

#ifdef SHADE_ALL_EXPLICIT_LIGHTS
    d.mat.emission += shade_explicit_lights(
        int(hit.x), d.view, info.vd, d.mat, 0u
    );
#endif

    return ssc_restir_finite(d.pos) &&
        ssc_restir_finite(d.flat_normal) &&
        ssc_restir_finite(d.view);
}

bool ssc_restir_read_domain(camera_data cam, ivec2 pixel, uvec4 hit, out domain d)
{
    vec3 position;
    if(!ssc_restir_hit_position(cam, hit, position))
        return false;
    return ssc_restir_domain_at(cam, pixel, hit, position, d);
}

vec3 ssc_restir_terminal_radiance(uvec4 hit, camera_data cam)
{
    vec3 origin = cam.origin.xyz;
    if(ssc_restir_is_point_light(hit))
    {
        if(hit.y >= scene_metadata.point_light_count)
            return vec3(0.0f);
        point_light light = point_lights.lights[hit.y];
        vec3 to_light = light.pos - origin;
        float distance_to_light = length(to_light);
        float radius2 = light.radius * light.radius;
        if(!ssc_restir_finite(distance_to_light) || distance_to_light <= 0.0f ||
           !ssc_restir_finite(radius2) || radius2 <= 0.0f)
            return vec3(0.0f);
        vec3 direction = to_light / distance_to_light;
        return ssc_restir_finite_or_zero(
            get_spotlight_intensity(light, direction) *
            light.color / (radius2 * M_PI)
        );
    }

    vec3 direction = normalize(ssc_restir_environment_direction(hit));
    if(!ssc_restir_finite(direction))
        return vec3(0.0f);

    vec3 radiance = scene_metadata.environment_factor.rgb;
    if(scene_metadata.environment_proj >= 0)
    {
        vec2 uv;
        uv.y = asin(-direction.y) / M_PI + 0.5f;
        uv.x = atan(direction.z, direction.x) / (2.0f * M_PI) + 0.5f;
        radiance *= texture(environment_map_tex, uv).rgb;
    }

#ifndef SHADE_ALL_EXPLICIT_LIGHTS
    for(uint i = 0u; i < scene_metadata.directional_light_count; ++i)
    {
        directional_light light = directional_lights.lights[i];
        if(light.dir_cutoff >= 1.0f)
            continue;
        float visible = step(light.dir_cutoff, dot(direction, -light.dir));
        radiance += visible * light.color /
            (2.0f * M_PI * (1.0f - light.dir_cutoff));
    }
#endif
    return ssc_restir_finite_or_zero(radiance);
}

bool ssc_restir_reservoir_valid(reservoir r)
{
    return r.confidence > 0.0f &&
        ssc_restir_finite(r.confidence) &&
        ssc_restir_finite(r.ucw) && r.ucw >= 0.0f &&
        ssc_restir_finite(r.target_function_value) &&
        r.target_function_value >= 0.0f;
}

void ssc_restir_sanitize_reservoir(inout reservoir r)
{
    if(!ssc_restir_finite(r.sum_weight) || r.sum_weight < 0.0f)
        r.sum_weight = 0.0f;
    if(!ssc_restir_finite(r.target_function_value) ||
       r.target_function_value < 0.0f)
        r.target_function_value = 0.0f;
    if(!ssc_restir_finite(r.confidence) || r.confidence < 0.0f)
        r.confidence = 0.0f;
    r.confidence = min(
        r.confidence,
        min(pc.config.max_confidence, 32767.0f)
    );
    if(!ssc_restir_finite(r.ucw) || r.ucw < 0.0f)
        r.ucw = 0.0f;

    if(!ssc_restir_finite(r.output_sample.base_path_jacobian_part) ||
       r.output_sample.base_path_jacobian_part <= 0.0f)
        r.output_sample.base_path_jacobian_part = 1.0f;
    if(!ssc_restir_finite(r.output_sample.vertex.radiance_estimate))
        r.output_sample.vertex.radiance_estimate = vec3(0.0f);
    if(!ssc_restir_finite(r.output_sample.vertex.incident_direction))
        r.output_sample.vertex.incident_direction = vec3(0.0f, 0.0f, 1.0f);
    if(!ssc_restir_finite(r.output_sample.tail_nee_pdf) ||
       r.output_sample.tail_nee_pdf < 0.0f)
        r.output_sample.tail_nee_pdf = 0.0f;

    // The native physical codec reserves six bits for each path length. Do not
    // silently wrap an unsupported path into a different replay sequence.
    if(r.output_sample.head_length > 63u ||
       r.output_sample.tail_length > 63u)
    {
        r.sum_weight = 0.0f;
        r.target_function_value = 0.0f;
        r.confidence = 0.0f;
        r.ucw = 0.0f;
        r.output_sample.vertex.instance_id = NULL_INSTANCE_ID;
    }

    if(r.confidence == 0.0f || r.target_function_value == 0.0f)
    {
        r.ucw = 0.0f;
        if(r.confidence == 0.0f)
            r.output_sample.vertex.instance_id = NULL_INSTANCE_ID;
    }
}

#ifdef SSC_PARALLEL_SPATIAL
#include "ssc_reservoir_address.glsl"
#endif

reservoir ssc_restir_read_input_at(ivec2 coord)
{
    reservoir r = read_reservoir(coord, pc.config.display_size);
    ssc_restir_sanitize_reservoir(r);
    return r;
}

#ifdef SSC_COMPUTE_SPATIAL
uint ssc_spatial_item()
{
    uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    return group * (gl_WorkGroupSize.x / SSC_SPATIAL_SAMPLES) +
        gl_LocalInvocationIndex / SSC_SPATIAL_SAMPLES;
}
#endif

reservoir ssc_restir_read_input_reservoir(ivec2 pixel, uint slot)
{
    ivec2 coord = ssc_restir_reservoir_coord(pixel, slot);
#ifdef SSC_COMPUTE_SPATIAL
    uvec2 refresh = imageLoad(ssc_shading_update_mask, pixel).xy;
    uint item = ssc_refresh_index(refresh, 1u << slot);
    coord = ssc_work_coord(item);
#endif
    return ssc_restir_read_input_at(coord);
}

void ssc_restir_write_output_reservoir(
    ivec2 pixel,
    uint slot,
    reservoir r
){
    ssc_restir_sanitize_reservoir(r);
    ivec2 coord = ssc_restir_reservoir_coord(pixel, slot);
#ifdef SSC_COMPUTE_SPATIAL
    coord = ssc_spatial_address(coord, ssc_spatial_item());
#elif defined(SSC_PARALLEL_SPATIAL)
    coord = ssc_work_coord(gl_LaunchIDEXT.x);
#endif
    write_reservoir(r, coord, pc.config.display_size);
}

// Reproduce native ReSTIR's candidate quality classes: 0 is invalid, 1 is a
// usable but suboptimal surface, and 2 passes the plane/reconnection tests.
// Slot-level donor resolution accepts only class 2; Mode 1 uses both nonzero
// classes while reproducing the native attempt ranking.
int ssc_restir_native_surface_quality(
    camera_data cam,
    domain receiver,
    domain candidate,
    out float score
){
    score = -1.0f;
    float max_plane_distance = get_frustum_size(cam, receiver.pos);
    if(!ssc_restir_finite(max_plane_distance) || max_plane_distance <= 0.0f)
        return 0;

    float plane_quality = disocclusion_detect(
        receiver.flat_normal,
        receiver.pos,
        candidate.pos,
        1.0f / max_plane_distance
    );
    if(!ssc_restir_finite(plane_quality))
        return 0;

    score = plane_quality;
    bool suboptimal =
        plane_quality < SSC_RESTIR_PLANE_QUALITY_THRESHOLD ||
        allow_initial_reconnection(receiver.mat) !=
            allow_initial_reconnection(candidate.mat);
    return suboptimal ? 1 : 2;
}

// Returns a non-negative strict compatibility score, or -1 for a pair that
// native ReSTIR would classify as suboptimal/invalid. It intentionally
// contains no ShadingUpdateMask access.
float ssc_restir_surface_compatibility(
    camera_data cam,
    domain receiver,
    domain candidate
){
    float score;
    if(ssc_restir_native_surface_quality(
        cam, receiver, candidate, score
    ) != 2)
        return -1.0f;
    return score;
}

// Native Mode-1 pixel selection is update-unaware. A neighbor SSC pixel may
// contain several slots, so resolve that ambiguity locally while retaining
// native ReSTIR's two candidate-quality levels.
int ssc_restir_best_native_quality(
    ivec2 pixel,
    camera_data cam,
    domain receiver
){
    if(!ssc_restir_in_bounds(pixel))
        return 0;

    uint candidates = ssc_restir_visible_bits(
        imageLoad(ssc_cache_mask, pixel).x
    );
    int best_quality = 0;
    while(candidates != 0u)
    {
        uint slot = uint(findLSB(candidates));
        candidates &= ~(1u << slot);
        if(slot >= pc.slots)
            continue;

        uvec4 hit = imageLoad(
            ssc_cache_first_hit,
            ivec3(pixel, int(slot))
        );
        domain candidate_domain;
        if(!ssc_restir_read_domain(
            cam, pixel, hit, candidate_domain
        ))
            continue;

        float score;
        int quality = ssc_restir_native_surface_quality(
            cam, receiver, candidate_domain, score
        );
        if(quality == 2)
            return 2;
        best_quality = max(best_quality, quality);
    }
    return best_quality;
}

// Ascending slot order breaks ties. A parallel candidate shifts in the winning
// domain immediately. The serial loop retains just its FirstHit until the shift.
uint ssc_restir_best_updated_slot(
    ivec2 pixel, camera_data cam, domain receiver, out uvec4 best_hit, out domain best_domain
){
    uint best_slot = SSC_RESTIR_INVALID_ID;
    float best_score = -1.0f;
    if(!ssc_restir_in_bounds(pixel))
        return best_slot;
    // Both mandatory and optional updates are selected from the visible mask.
    uint candidates = imageLoad(ssc_shading_update_mask, pixel).x;
#ifdef SSC_COMPUTE_SPATIAL
    float inv_max_plane_dist = 1.0f / get_frustum_size(cam, receiver.pos);
#endif
    while(candidates != 0u)
    {
        uint slot = uint(findLSB(candidates));
        candidates &= ~(1u << slot);
        if(slot >= pc.slots)
            continue;

        uvec4 hit = imageLoad(
            ssc_cache_first_hit,
            ivec3(pixel, int(slot))
        );
        domain candidate_domain;
#ifdef SSC_COMPUTE_SPATIAL
        vec3 position;
        if(!ssc_restir_hit_position(cam, hit, position))
            continue;
        // The material test can reject a slot, but cannot raise its plane score.
        float plane_quality = disocclusion_detect(
            receiver.flat_normal, receiver.pos, position, inv_max_plane_dist
        );
        if(plane_quality < SSC_RESTIR_PLANE_QUALITY_THRESHOLD || plane_quality <= best_score)
            continue;

        if(!ssc_restir_domain_at(cam, pixel, hit, position, candidate_domain))
            continue;
#else
        if(!ssc_restir_read_domain(cam, pixel, hit, candidate_domain))
            continue;
#endif
        float score = ssc_restir_surface_compatibility(cam, receiver, candidate_domain);
        if(score > best_score)
        {
            best_score = score;
            best_slot = slot;
            best_hit = hit;
            best_domain = candidate_domain;
            // Plane quality is clamped to one; later ties keep this slot.
            if(score == 1.0f)
                break;
        }
    }
    return best_slot;
}

ivec2 ssc_restir_lattice_neighbor(ivec2 receiver, uint candidate_index)
{
    uint baseline_size = max(pc.baseline_size, 1u);
    uint area = baseline_size * baseline_size;
    uint phase_index = pc.sample_index % area;
    uvec2 phase = uvec2(
        phase_index % baseline_size,
        phase_index / baseline_size
    );
    uvec2 residue = uvec2(receiver) % baseline_size;
    uvec2 delta = (phase + baseline_size - residue) % baseline_size;
    uint range_index = delta.y * baseline_size + delta.x;

    uint begin = imageLoad(
        ssc_lattice_ranges, ivec2(int(range_index), 0)
    ).x;
    uint end = imageLoad(
        ssc_lattice_ranges, ivec2(int(range_index + 1u), 0)
    ).x;
    if(end <= begin)
        return ivec2(-1);

    uvec4 hash = uvec4(
        uvec2(receiver),
        candidate_index ^ (pc.camera_index * 0x9E3779B9u),
        pc.sample_index + pc.rng_seed
    );
    pcg4d(hash);
    uint offset_index = begin + hash.x % (end - begin);
    int offset_texture_width = imageSize(ssc_lattice_offsets).x;
    ivec2 offset_coordinate = ivec2(
        int(offset_index % uint(offset_texture_width)),
        int(offset_index / uint(offset_texture_width))
    );
    ivec2 offset = imageLoad(
        ssc_lattice_offsets, offset_coordinate
    ).xy;
    return receiver + offset;
}

bool ssc_restir_native_neighbor(
    ivec2 receiver_pixel,
    camera_data cam,
    domain receiver_domain,
    spatial_candidate_sampler candidate_sampler,
    uint candidate_index,
    out ivec2 neighbor_pixel
){
    int found = 0;
    neighbor_pixel = receiver_pixel;

    // Exactly the native ReSTIR attempt budget and found-quality ordering.
    // Pixel ranking may inspect O/V surfaces, but deliberately cannot inspect
    // U. Once the first class-2 candidate is found, later attempts are ignored.
    [[unroll]] for(uint attempt = 0u;
        attempt < MAX_CANDIDATE_ATTEMPTS;
        ++attempt)
    {
        ivec2 candidate_pixel = spatial_candidate_pos(
            receiver_pixel,
            ivec2(pc.config.display_size),
            candidate_sampler,
            pc.camera_index,
            pc.sample_index,
            candidate_index,
            attempt
        );
        int local_found =
            found == 2 || candidate_pixel == receiver_pixel ? 0 :
            ssc_restir_best_native_quality(
                candidate_pixel, cam, receiver_domain
            );
        if(found < local_found)
        {
            found = local_found;
            neighbor_pixel = candidate_pixel;
        }
    }
    return found != 0;
}

bool ssc_restir_adaptive_neighbor(
    ivec2 receiver_pixel,
    spatial_candidate_sampler candidate_sampler,
    uint candidate_index,
    out ivec2 neighbor_pixel
){
    neighbor_pixel = receiver_pixel;
    for(uint attempt = 0u; attempt < pc.adaptive_max_probes; ++attempt)
    {
        ivec2 candidate_pixel = spatial_candidate_pos(
            receiver_pixel,
            ivec2(pc.config.display_size),
            candidate_sampler,
            pc.camera_index,
            pc.sample_index,
            candidate_index,
            attempt
        );
        if(candidate_pixel == receiver_pixel)
            continue;
        if(imageLoad(ssc_shading_update_mask, candidate_pixel).x == 0u)
            continue;
        neighbor_pixel = candidate_pixel;
        return true;
    }
    return false;
}

#endif
