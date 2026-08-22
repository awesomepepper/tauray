#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_control_flow_attributes : enable

layout(
    local_size_x = SELECTION_TILE_SIZE,
    local_size_y = SELECTION_TILE_SIZE,
    local_size_z = MAX_SPATIAL_SAMPLES
) in;

#ifdef RESTIR_HYBRID_STEREO_V2
#include "stereo_restir_v2.glsl"
#else
#include "restir.glsl"
#endif

layout(push_constant) uniform push_constant_buffer
{
    restir_config config;
    uint sample_index;
    uint camera_index;
} pc;

layout(binding = 18, rg32ui) writeonly uniform uimage2D spatial_selection;
layout(binding = 19, rgba32f) readonly uniform image2DArray spatial_candidates;
// Initially contains trace metadata and is overwritten with the exact layout
// consumed by spatial gather.
layout(binding = 20, rgba32f) uniform image2DArray mis_data;
#ifdef DEMODULATE_OUTPUT
layout(binding = 21, r32f) readonly uniform image2DArray spatial_candidate_jacobian;
#endif

#define RESTIR_TRUSTED_SPATIAL_MIS
#ifdef RESTIR_HYBRID_STEREO_V2
#define HYBRID_FINITE_FLOAT stereo_v2_finite_float
#include "stereo_restir_v2_core.glsl"
#else
#define HYBRID_FINITE_FLOAT restir_finite_float
#include "restir_core.glsl"
#endif

shared uint shared_selection_key
    [SELECTION_TILE_SIZE][SELECTION_TILE_SIZE][MAX_SPATIAL_SAMPLES];
shared float shared_floats
    [SELECTION_TILE_SIZE][SELECTION_TILE_SIZE][MAX_SPATIAL_SAMPLES];

void main()
{
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    bool in_bounds = all(lessThan(p, ivec2(pc.config.display_size)));
    const uint candidate_index = gl_LocalInvocationID.z;

    vec4 encoded_shift = in_bounds ? imageLoad(
        mis_data, ivec3(p, candidate_index)
    ) : vec4(0.0f);
    uvec4 shift_bits = floatBitsToUint(encoded_shift);
    bool is_active = (shift_bits.x & 0x80000000u) != 0u;
    bool candidate_available =
        (shift_bits.y & 0x80000000u) != 0u;
    uint local_key =
        ((shift_bits.z >> 31u) & 1u) |
        (((shift_bits.w >> 31u) & 1u) << 1u);
    vec4 shift_data = uintBitsToFloat(
        shift_bits & uvec4(0x7fffffffu)
    );

    reservoir canonical_pixel;
    if(is_active)
        canonical_pixel = read_reservoir(p, pc.config.display_size);

    reservoir candidate;
    if(candidate_available)
    {
        camera_data cam = camera.pairs[pc.camera_index].current;
        domain canonical_domain;
        bool canonical_miss = read_domain(cam, p, canonical_domain);
        const float max_plane_dist = get_frustum_size(
            cam, canonical_domain.pos
        );
        mat3 flat_tbn = create_tangent_space(
            canonical_domain.flat_normal
        );
        spatial_candidate_sampler scs = init_spatial_candidate_sampler(
            cam, canonical_domain.pos, flat_tbn, max_plane_dist
        );
        ivec2 local_s = spatial_candidate_pos(
            p, ivec2(pc.config.display_size), scs,
            pc.camera_index, pc.sample_index, candidate_index, local_key
        );
        candidate = read_reservoir(local_s, pc.config.display_size);
    }

    shared_selection_key
        [gl_LocalInvocationID.x][gl_LocalInvocationID.y][candidate_index] =
        candidate_available ? local_key << (candidate_index * 2u) : 0u;
    shared_floats
        [gl_LocalInvocationID.x][gl_LocalInvocationID.y][candidate_index] =
        candidate_available ? candidate.confidence : 0.0f;
    barrier();

    uint total_key = 0u;
    float total_confidence =
        is_active ? canonical_pixel.confidence : 0.0f;
    [[unroll]] for(uint i = 0u; i < MAX_SPATIAL_SAMPLES; ++i)
    {
        total_key |= shared_selection_key
            [gl_LocalInvocationID.x][gl_LocalInvocationID.y][i];
        total_confidence += shared_floats
            [gl_LocalInvocationID.x][gl_LocalInvocationID.y][i];
    }

    // Finish all confidence reads before reusing the shared float slot for
    // the canonical-direction MIS weight.
    barrier();

    if(is_active && candidate_available)
    {
        bool canonical_shift_valid = shift_data.y > 0.0f;
        bool candidate_shift_valid = shift_data.w > 0.0f;
        float canonical_resampling_mis_weight =
            canonical_shift_valid ? mis_canonical_trusted(
                canonical_pixel.confidence,
                candidate.confidence,
                total_confidence,
                canonical_pixel.target_function_value,
                shift_data.x,
                shift_data.y
            ) : 0.0f;
        shared_floats
            [gl_LocalInvocationID.x][gl_LocalInvocationID.y][candidate_index] =
            canonical_resampling_mis_weight;

        float candidate_resampling_mis_weight =
            candidate_shift_valid ? mis_noncanonical_trusted(
                canonical_pixel.confidence,
                candidate.confidence,
                total_confidence,
                candidate.target_function_value,
                shift_data.z,
                shift_data.w
            ) : 0.0f;
        float candidate_resampling_weight = sanitize_reservoir_weight(
            candidate_resampling_mis_weight *
            shift_data.w * candidate.ucw
        );
#ifdef DEMODULATE_OUTPUT
        float shifted_base_path_jacobian = imageLoad(
            spatial_candidate_jacobian, ivec3(p, candidate_index)
        ).r;
#else
        float shifted_base_path_jacobian = imageLoad(
            spatial_candidates, ivec3(p, candidate_index)
        ).a;
#endif
        imageStore(
            mis_data,
            ivec3(p, candidate_index),
            vec4(
                candidate.confidence,
                candidate_resampling_weight,
                candidate_shift_valid ? shifted_base_path_jacobian : 0.0f,
                candidate_shift_valid ? shift_data.z : 0.0f
            )
        );
    }
    else
    {
        shared_floats
            [gl_LocalInvocationID.x][gl_LocalInvocationID.y][candidate_index] =
            0.0f;
        if(in_bounds)
            imageStore(mis_data, ivec3(p, candidate_index), vec4(0.0f));
    }
    barrier();

    if(is_active)
    {
        float sum_resampling_mis_weight =
            HYBRID_FINITE_FLOAT(total_confidence) &&
            total_confidence > 0.0f ?
            canonical_pixel.confidence / total_confidence : 0.0f;
        [[unroll]] for(uint i = 0u; i < MAX_SPATIAL_SAMPLES; ++i)
            sum_resampling_mis_weight += shared_floats
                [gl_LocalInvocationID.x][gl_LocalInvocationID.y][i];

        if(candidate_index == 0u)
        {
            uvec2 selection = uvec2(
                total_key, floatBitsToUint(sum_resampling_mis_weight)
            );
            imageStore(
                spatial_selection, p, uvec4(selection, 0u, 0u)
            );
        }
    }
    else if(in_bounds && candidate_index == 0u)
        imageStore(spatial_selection, p, uvec4(0u));
}

#undef HYBRID_FINITE_FLOAT
