#ifndef RESTIR_RESERVOIR_STORAGE_GLSL
#define RESTIR_RESERVOIR_STORAGE_GLSL

// Each logical reservoir holds four 16-byte fields. The compact SSC path
// places them in a 2x2 tile so scattered history reads fetch adjacent data.
layout(binding = RESTIR_RESERVOIR_BINDING + 0, rgba32ui) readonly uniform uimage2D in_reservoir_ris_data_tex;
#ifndef SSC_PACKED_RESERVOIR
layout(binding = RESTIR_RESERVOIR_BINDING + 1, rgba32ui) readonly uniform uimage2D in_reservoir_reconnection_data_tex;
layout(binding = RESTIR_RESERVOIR_BINDING + 2, rgba32f) readonly uniform image2D in_reservoir_reconnection_radiance_tex;
layout(binding = RESTIR_RESERVOIR_BINDING + 3, rgba32ui) readonly uniform uimage2D in_reservoir_rng_seeds_tex;
#endif
layout(binding = RESTIR_RESERVOIR_BINDING + 4, rgba32ui) uniform uimage2D out_reservoir_ris_data_tex;
#ifndef SSC_PACKED_RESERVOIR
layout(binding = RESTIR_RESERVOIR_BINDING + 5, rgba32ui) uniform uimage2D out_reservoir_reconnection_data_tex;
layout(binding = RESTIR_RESERVOIR_BINDING + 6, rgba32f) uniform image2D out_reservoir_reconnection_radiance_tex;
layout(binding = RESTIR_RESERVOIR_BINDING + 7, rgba32ui) uniform uimage2D out_reservoir_rng_seeds_tex;
#endif

#ifdef SSC_PACKED_RESERVOIR
ivec2 ssc_packed_field(ivec2 record, ivec2 offset)
{
    return record * 2 + offset;
}
#define RESERVOIR_RIS(io, p) io ## _reservoir_ris_data_tex, ssc_packed_field((p), ivec2(0, 0))
#define RESERVOIR_RECONNECTION(io, p) io ## _reservoir_ris_data_tex, ssc_packed_field((p), ivec2(1, 0))
#define RESERVOIR_RADIANCE(io, p) io ## _reservoir_ris_data_tex, ssc_packed_field((p), ivec2(0, 1))
#define RESERVOIR_SEEDS(io, p) io ## _reservoir_ris_data_tex, ssc_packed_field((p), ivec2(1, 1))
#define DECODE_RESERVOIR_RADIANCE(v) uintBitsToFloat(v)
#define ENCODE_RESERVOIR_RADIANCE(v) floatBitsToUint(v)
#else
#define RESERVOIR_RIS(io, p) io ## _reservoir_ris_data_tex, (p)
#define RESERVOIR_RECONNECTION(io, p) io ## _reservoir_reconnection_data_tex, (p)
#define RESERVOIR_RADIANCE(io, p) io ## _reservoir_reconnection_radiance_tex, (p)
#define RESERVOIR_SEEDS(io, p) io ## _reservoir_rng_seeds_tex, (p)
#define DECODE_RESERVOIR_RADIANCE(v) (v)
#define ENCODE_RESERVOIR_RADIANCE(v) (v)
#endif
#endif
