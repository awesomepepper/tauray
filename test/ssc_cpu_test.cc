#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

// This test intentionally contains a small, CPU-only reference model instead
// of including ssc_stage.hh.  It keeps the bit layout and history rules
// testable without constructing Vulkan objects, and gives shader-side helpers
// an implementation-independent oracle.
constexpr uint32_t MAX_SLOTS = 16u;
constexpr uint32_t UNORM24_MAX = (1u << 24u) - 1u;

[[noreturn]] void fail(const char* expression, int line)
{
    std::ostringstream message;
    message << "SSC CPU test failed at line " << line << ": " << expression;
    throw std::runtime_error(message.str());
}

#define SSC_EXPECT(expression) \
    do { if(!(expression)) fail(#expression, __LINE__); } while(false)

uint32_t slot_bits(uint32_t slots)
{
    if(slots == 0u || slots > MAX_SLOTS)
        throw std::invalid_argument("SSC slot count must be in [1, 16]");
    return (1u << slots) - 1u;
}

uint32_t occupancy(uint32_t mask, uint32_t slots)
{
    return mask & slot_bits(slots);
}

uint32_t visibility(uint32_t mask, uint32_t slots)
{
    // A visibility bit without the matching occupancy bit is not active.
    return ((mask >> slots) & slot_bits(slots)) & occupancy(mask, slots);
}

uint32_t set_visible(uint32_t mask, uint32_t slots, uint32_t slot)
{
    if(slot >= slots) throw std::out_of_range("SSC slot");
    return mask | (1u << slot) | (1u << (slots + slot));
}

uint32_t set_invisible(uint32_t mask, uint32_t slots, uint32_t slot)
{
    if(slot >= slots) throw std::out_of_range("SSC slot");
    return (mask | (1u << slot)) & ~(1u << (slots + slot));
}

uint32_t disable_slot(uint32_t mask, uint32_t slots, uint32_t slot)
{
    if(slot >= slots) throw std::out_of_range("SSC slot");
    return mask & ~(1u << slot) & ~(1u << (slots + slot));
}

uint32_t first_free_slot(uint32_t mask, uint32_t slots)
{
    const uint32_t valid_bits = slot_bits(slots);
    const uint32_t unused = (~occupancy(mask, slots)) & valid_bits;
    if(unused != 0u)
    {
        for(uint32_t slot = 0; slot < slots; ++slot)
            if((unused & (1u << slot)) != 0u) return slot;
    }

    const uint32_t invisible =
        occupancy(mask, slots) & ~visibility(mask, slots);
    if(invisible != 0u)
    {
        for(uint32_t slot = 0; slot < slots; ++slot)
            if((invisible & (1u << slot)) != 0u) return slot;
    }

    // A full, visible cache has no genuinely free slot.  Slot zero is the
    // deterministic replacement fallback used by the shader reference model.
    return 0u;
}

uint32_t pack_unorm24(float value)
{
    const double clamped = std::max(0.0, std::min(1.0, double(value)));
    return uint32_t(std::llround(clamped * double(UNORM24_MAX)));
}

float unpack_unorm24(uint32_t value)
{
    return float(value & UNORM24_MAX) / float(UNORM24_MAX);
}

uint32_t float_bits(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(uint32_t value)
{
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

struct first_hit_reference
{
    uint32_t instance;
    uint32_t primitive;
    uint32_t data0;
    uint32_t data1;
};

constexpr uint32_t INVALID_ID = std::numeric_limits<uint32_t>::max();

first_hit_reference encode_mesh(
    uint32_t instance,
    uint32_t primitive,
    float bary_x,
    float bary_y
){
    return {
        instance,
        primitive,
        pack_unorm24(bary_x),
        pack_unorm24(bary_y)
    };
}

first_hit_reference encode_point_light(uint32_t light, float hit_distance)
{
    return {INVALID_ID, light, float_bits(hit_distance), 0u};
}

first_hit_reference encode_environment(float oct_x, float oct_y)
{
    return {
        INVALID_ID,
        INVALID_ID,
        pack_unorm24(oct_x),
        pack_unorm24(oct_y)
    };
}

bool is_mesh(const first_hit_reference& hit)
{
    return hit.instance != INVALID_ID;
}

bool is_point_light(const first_hit_reference& hit)
{
    return hit.instance == INVALID_ID && hit.primitive != INVALID_ID;
}

bool is_environment(const first_hit_reference& hit)
{
    return hit.instance == INVALID_ID && hit.primitive == INVALID_ID;
}

first_hit_reference attach_rng_seed(
    first_hit_reference hit,
    uint32_t seed
){
    seed &= 0xFFFFu;
    if(is_point_light(hit))
    {
        hit.data1 = (hit.data1 & 0xFFFF0000u) | seed;
    }
    else
    {
        hit.data0 = (hit.data0 & UNORM24_MAX) |
            ((seed & 0x00FFu) << 24u);
        hit.data1 = (hit.data1 & UNORM24_MAX) |
            ((seed & 0xFF00u) << 16u);
    }
    return hit;
}

uint32_t extract_rng_seed(const first_hit_reference& hit)
{
    if(is_point_light(hit))
        return hit.data1 & 0xFFFFu;
    return ((hit.data0 >> 24u) & 0x00FFu) |
        ((hit.data1 >> 16u) & 0xFF00u);
}

struct owner_reference
{
    bool occupied = false;
    bool visible = false;
    uint32_t source = INVALID_ID;
};

bool reserve_owner(
    std::vector<owner_reference>& owners,
    bool visible,
    uint32_t source,
    uint32_t& selected_slot
){
    for(uint32_t slot = 0u; slot < owners.size(); ++slot)
    {
        if(!owners[slot].occupied)
        {
            owners[slot] = {true, visible, source};
            selected_slot = slot;
            return true;
        }
    }
    if(!visible)
        return false;
    for(uint32_t slot = 0u; slot < owners.size(); ++slot)
    {
        if(!owners[slot].visible)
        {
            owners[slot] = {true, true, source};
            selected_slot = slot;
            return true;
        }
    }
    return false;
}

uint32_t packed_owner(bool visible, uint32_t source)
{
    uint32_t owner = (source + 1u) & 0x7FFFFFFFu;
    return visible ? owner | 0x80000000u : owner;
}

bool visible_owner_compare_exchange(
    uint32_t& owner_slot,
    uint32_t observed,
    uint32_t source
)
{
    const uint32_t previous = owner_slot;
    if(observed == 0u || (observed & 0x80000000u) != 0u)
        return false;
    if(previous == observed)
        owner_slot = packed_owner(true, source);
    return previous == observed;
}

bool forward_map_hit(
    first_hit_reference& hit,
    const std::vector<uint32_t>& instance_forward,
    const std::vector<uint32_t>& light_forward
){
    if(is_mesh(hit))
    {
        if(hit.instance >= instance_forward.size())
            return false;
        hit.instance = instance_forward[hit.instance];
        return hit.instance != INVALID_ID;
    }
    if(is_point_light(hit))
    {
        if(hit.primitive >= light_forward.size())
            return false;
        hit.primitive = light_forward[hit.primitive];
        return hit.primitive != INVALID_ID;
    }
    return true;
}

struct vec3_reference
{
    double x;
    double y;
    double z;
};

std::array<double, 3> project_pinhole(const vec3_reference& point)
{
    return {
        0.5 + 0.5 * point.x / point.z,
        0.5 + 0.5 * point.y / point.z,
        point.z
    };
}

vec3_reference unproject_pinhole(const std::array<double, 3>& projected)
{
    return {
        (projected[0] * 2.0 - 1.0) * projected[2],
        (projected[1] * 2.0 - 1.0) * projected[2],
        projected[2]
    };
}

struct histogram_threshold_reference
{
    uint32_t crossing_bin;
    double crossing_probability;
    uint32_t selected_before;
    uint32_t requested_regular;
    uint32_t baseline_regular;
    uint32_t mandatory_forced;
    uint32_t unavoidable_regular_over_budget;
};

histogram_threshold_reference histogram_threshold(
    const std::array<uint32_t, 13>& bins,
    uint32_t baseline,
    uint32_t mandatory,
    uint32_t pixel_count,
    double shading_rate
){
    const uint32_t requested_regular = uint32_t(std::llround(
        std::max(shading_rate, 0.0) * double(pixel_count)
    ));
    // Baseline samples are preselected regular work. Mandatory c_s=0 samples
    // are forced in addition to the complete regular budget.
    const uint32_t unavoidable_regular_over_budget =
        baseline > requested_regular ?
            baseline - requested_regular : 0u;
    double remaining = std::max(
        double(requested_regular) - double(baseline),
        0.0
    );
    uint32_t selected = 0u;
    for(uint32_t bin = 0u; bin < bins.size(); ++bin)
    {
        if(remaining >= double(bins[bin]))
        {
            remaining -= double(bins[bin]);
            selected += bins[bin];
            continue;
        }
        return {
            bin,
            bins[bin] == 0u ? 0.0 : remaining / double(bins[bin]),
            selected,
            requested_regular,
            baseline,
            mandatory,
            unavoidable_regular_over_budget
        };
    }
    return {
        13u, 0.0, selected, requested_regular,
        baseline, mandatory, unavoidable_regular_over_budget
    };
}

struct positive_float_range_reference
{
    uint32_t min_bits =
        float_bits(std::numeric_limits<float>::infinity());
    uint32_t max_bits = 0u;

    void include(float value)
    {
        if(!(value > 0.0f) || !std::isfinite(value))
            return;
        const uint32_t bits = float_bits(value);
        min_bits = std::min(min_bits, bits);
        max_bits = std::max(max_bits, bits);
    }

    bool valid() const
    {
        return max_bits != 0u && min_bits <= max_bits;
    }

    float minimum() const { return bits_float(min_bits); }
    float maximum() const { return bits_float(max_bits); }
};

float importance_from_count(float count)
{
    return std::max(
        1.0f / (1.0f + std::max(count, 0.0f)),
        std::numeric_limits<float>::min()
    );
}

uint32_t dynamic_log13_bin(
    float importance,
    const positive_float_range_reference& range
){
    if(!range.valid())
        return 0u;

    const float minimum = range.minimum();
    const float maximum = range.maximum();
    if(!(maximum > minimum * (1.0f + 1e-6f)))
        return importance >= maximum ? 0u : 12u;

    importance = std::clamp(importance, minimum, maximum);
    const double position =
        (std::log2(double(maximum)) - std::log2(double(importance))) /
        (std::log2(double(maximum)) - std::log2(double(minimum)));
    return std::min(
        uint32_t(std::floor(position * 13.0)),
        12u
    );
}

struct primary_depth_sample_reference
{
    bool visible;
    bool mesh;
    float depth;
    float slope;
};

struct primary_depth_summary_reference
{
    uint32_t min_bits =
        float_bits(std::numeric_limits<float>::infinity());
    uint32_t max_bits = 0u;
    uint32_t slope_bits = 0u;
};

primary_depth_summary_reference preprocess_primary_depth(
    const std::vector<primary_depth_sample_reference>& samples
){
    const uint32_t sentinel =
        float_bits(std::numeric_limits<float>::infinity());
    primary_depth_summary_reference result;

    // Pass one finalizes the positive-float depth range. Non-surface or
    // invalid visible records mark max with the +INF silhouette sentinel.
    for(const primary_depth_sample_reference& sample: samples)
    {
        if(!sample.visible)
            continue;
        if(!sample.mesh ||
           !(sample.depth > 0.0f) ||
           !std::isfinite(sample.depth))
        {
            result.max_bits = std::max(
                result.max_bits, sentinel
            );
            continue;
        }
        const uint32_t bits = float_bits(sample.depth);
        result.min_bits = std::min(result.min_bits, bits);
        result.max_bits = std::max(result.max_bits, bits);
    }

    // Pass two observes the final min. A far sample with a larger slope can
    // never race into the paired slope value.
    for(const primary_depth_sample_reference& sample: samples)
    {
        if(!sample.visible || !sample.mesh ||
           !(sample.depth > 0.0f) ||
           !std::isfinite(sample.depth) ||
           float_bits(sample.depth) != result.min_bits)
            continue;
        float slope = sample.slope;
        if(!(slope >= 0.0f) || !std::isfinite(slope))
            slope = sample.depth;
        result.slope_bits = std::max(
            result.slope_bits, float_bits(slope)
        );
    }
    return result;
}

float roughness_min_alpha(
    bool mesh,
    float metallic,
    float transmittance,
    float roughness
){
    if(!mesh ||
       (metallic <= 1e-3f &&
        transmittance <= 1e-3f &&
        roughness >= 0.999f))
        return 0.0f;
    roughness = std::max(0.0f, std::min(1.0f, roughness));
    return (1.0f - roughness) * 0.5f + roughness * 0.1f;
}

enum class reprojection_mode
{
    single_pass,
    two_pass
};

struct ssc_options_reference
{
    uint32_t slots = 12u;
    uint32_t max_history = 0u;
    reprojection_mode reprojection = reprojection_mode::two_pass;

    bool valid() const
    {
        return slots >= 1u && slots <= MAX_SLOTS;
    }
};

struct history_reference
{
    static constexpr uint64_t INVALID_FRAME =
        std::numeric_limits<uint64_t>::max();

    uint64_t valid_frame = INVALID_FRAME;

    bool can_reproject(uint64_t current_frame) const
    {
        return valid_frame != INVALID_FRAME &&
            valid_frame != std::numeric_limits<uint64_t>::max() &&
            current_frame == valid_frame + 1u;
    }

    // renderer::reset_accumulation() is called on every replay frame.  It must
    // not destroy SSC's temporal state, regardless of the sample-counter flag.
    void reset_accumulation(bool /*reset_sample_counter*/)
    {
    }

    void rendered(uint64_t frame)
    {
        valid_frame = frame;
    }

    void invalidate()
    {
        valid_frame = INVALID_FRAME;
    }
};

enum class pending_reset
{
    none,
    radiance_only,
    hard
};

struct invalidation_reference
{
    pending_reset pending = pending_reset::none;
    bool geometry_history = true;
    bool radiance_history = true;

    void reset_accumulation(bool /*reset_sample_counter*/)
    {
        // Renderer-level accumulation resets are intentionally ignored.
    }

    void invalidate_radiance()
    {
        if(pending != pending_reset::hard)
            pending = pending_reset::radiance_only;
    }

    void invalidate_hard()
    {
        pending = pending_reset::hard;
    }

    void apply()
    {
        if(pending == pending_reset::hard)
        {
            geometry_history = false;
            radiance_history = false;
        }
        else if(pending == pending_reset::radiance_only)
        {
            radiance_history = false;
        }
        pending = pending_reset::none;
    }
};

float history_blend_alpha(float previous_count, uint32_t max_history)
{
    if(previous_count <= 0.0f || max_history == 1u)
        return 1.0f;

    const float running_mean_alpha = 1.0f / (previous_count + 1.0f);
    if(max_history == 0u)
        return running_mean_alpha;
    return std::max(1.0f / float(max_history), running_mean_alpha);
}

int single_density_delta(int delta)
{
    return delta > 0 ? 1 : delta;
}

uint32_t lowest_bit(uint32_t mask)
{
    return mask & (0u - mask);
}

struct single_primary_plan_reference
{
    uint32_t trace_mask = 0u;
    bool emergency_trace = false;
    bool reuse_failed_validation_hit = false;
    uint32_t ray_count = 0u;
};

single_primary_plan_reference plan_single_primary(
    uint32_t analysis_trace,
    uint32_t uninitialized,
    bool no_visible_after_trace,
    bool selected_trace_is_validation
){
    single_primary_plan_reference result;
    const uint32_t candidates =
        uninitialized != 0u ? uninitialized : analysis_trace;
    result.trace_mask = lowest_bit(candidates);
    if(result.trace_mask != 0u)
        result.ray_count = 1u;

    if(no_visible_after_trace && result.trace_mask == 0u)
    {
        result.emergency_trace = true;
        result.ray_count = 1u;
    }
    else if(no_visible_after_trace && selected_trace_is_validation)
    {
        result.reuse_failed_validation_hit = true;
    }
    return result;
}

void test_mask_layout()
{
    for(uint32_t slots: {1u, 4u, 12u, 16u})
    {
        const uint32_t valid = slot_bits(slots);
        SSC_EXPECT((valid & (valid << slots)) == 0u);

        uint32_t mask = 0u;
        mask = set_visible(mask, slots, 0u);
        SSC_EXPECT((occupancy(mask, slots) & 1u) != 0u);
        SSC_EXPECT((visibility(mask, slots) & 1u) != 0u);

        if(slots > 1u)
        {
            mask = set_invisible(mask, slots, slots - 1u);
            SSC_EXPECT(
                (occupancy(mask, slots) & (1u << (slots - 1u))) != 0u
            );
            SSC_EXPECT(
                (visibility(mask, slots) & (1u << (slots - 1u))) == 0u
            );
        }

        mask = disable_slot(mask, slots, 0u);
        SSC_EXPECT((occupancy(mask, slots) & 1u) == 0u);
        SSC_EXPECT((visibility(mask, slots) & 1u) == 0u);
    }

    // Stray visibility bits must never make an unoccupied sample visible.
    SSC_EXPECT(visibility(1u << 7u, 4u) == 0u);

    uint32_t partial = 0u;
    partial = set_visible(partial, 4u, 0u);
    partial = set_visible(partial, 4u, 2u);
    SSC_EXPECT(first_free_slot(partial, 4u) == 1u);

    uint32_t full = 0u;
    for(uint32_t slot = 0u; slot < 4u; ++slot)
        full = set_visible(full, 4u, slot);
    full = set_invisible(full, 4u, 3u);
    SSC_EXPECT(first_free_slot(full, 4u) == 3u);
    full = set_visible(full, 4u, 3u);
    SSC_EXPECT(first_free_slot(full, 4u) == 0u);

    bool rejected = false;
    try { (void)slot_bits(17u); }
    catch(const std::invalid_argument&) { rejected = true; }
    SSC_EXPECT(rejected);
}

void test_unorm24()
{
    SSC_EXPECT(pack_unorm24(-1.0f) == 0u);
    SSC_EXPECT(pack_unorm24(0.0f) == 0u);
    SSC_EXPECT(pack_unorm24(1.0f) == UNORM24_MAX);
    SSC_EXPECT(pack_unorm24(2.0f) == UNORM24_MAX);
    SSC_EXPECT((pack_unorm24(0.5f) & ~UNORM24_MAX) == 0u);

    constexpr float values[] = {
        0.0f, 1.0f / 7.0f, 0.25f, 0.5f, 0.9876543f, 1.0f
    };
    const float max_error = 0.5f / float(UNORM24_MAX) +
        2.0f * std::numeric_limits<float>::epsilon();
    uint32_t previous = 0u;
    for(float value: values)
    {
        const uint32_t packed = pack_unorm24(value);
        SSC_EXPECT(packed >= previous);
        SSC_EXPECT(std::abs(unpack_unorm24(packed) - value) <= max_error);
        previous = packed;
    }

    // Upper tag/seed bits in the containing uint must not affect decoding.
    const uint32_t encoded = pack_unorm24(0.375f);
    SSC_EXPECT(
        unpack_unorm24(encoded | 0xAB000000u) == unpack_unorm24(encoded)
    );
}

void test_first_hit_pack_and_forward_maps()
{
    first_hit_reference mesh = encode_mesh(7u, 11u, 0.25f, 0.625f);
    SSC_EXPECT(is_mesh(mesh));
    SSC_EXPECT(!is_point_light(mesh));
    SSC_EXPECT(!is_environment(mesh));
    SSC_EXPECT(mesh.instance == 7u);
    SSC_EXPECT(mesh.primitive == 11u);
    SSC_EXPECT(std::abs(unpack_unorm24(mesh.data0) - 0.25f) < 1e-6f);
    SSC_EXPECT(std::abs(unpack_unorm24(mesh.data1) - 0.625f) < 1e-6f);

    first_hit_reference point = encode_point_light(3u, 12.5f);
    SSC_EXPECT(!is_mesh(point));
    SSC_EXPECT(is_point_light(point));
    SSC_EXPECT(!is_environment(point));
    SSC_EXPECT(point.primitive == 3u);
    SSC_EXPECT(bits_float(point.data0) == 12.5f);

    first_hit_reference environment = encode_environment(0.125f, 0.875f);
    SSC_EXPECT(!is_mesh(environment));
    SSC_EXPECT(!is_point_light(environment));
    SSC_EXPECT(is_environment(environment));
    SSC_EXPECT(
        std::abs(unpack_unorm24(environment.data0) - 0.125f) < 1e-6f
    );
    SSC_EXPECT(
        std::abs(unpack_unorm24(environment.data1) - 0.875f) < 1e-6f
    );

    for(uint32_t seed: {0u, 1u, 0x00FFu, 0xABCDu, 0xFFFFu})
    {
        const first_hit_reference seeded_mesh =
            attach_rng_seed(mesh, seed);
        SSC_EXPECT(extract_rng_seed(seeded_mesh) == seed);
        SSC_EXPECT(is_mesh(seeded_mesh));
        SSC_EXPECT(seeded_mesh.instance == mesh.instance);
        SSC_EXPECT(seeded_mesh.primitive == mesh.primitive);
        SSC_EXPECT(
            unpack_unorm24(seeded_mesh.data0) ==
                unpack_unorm24(mesh.data0)
        );
        SSC_EXPECT(
            unpack_unorm24(seeded_mesh.data1) ==
                unpack_unorm24(mesh.data1)
        );

        first_hit_reference point_with_spare_bits = point;
        point_with_spare_bits.data1 = 0x5A5A0000u;
        const first_hit_reference seeded_point =
            attach_rng_seed(point_with_spare_bits, seed);
        SSC_EXPECT(extract_rng_seed(seeded_point) == seed);
        SSC_EXPECT(is_point_light(seeded_point));
        SSC_EXPECT(seeded_point.instance == point.instance);
        SSC_EXPECT(seeded_point.primitive == point.primitive);
        SSC_EXPECT(seeded_point.data0 == point.data0);
        SSC_EXPECT((seeded_point.data1 & 0xFFFF0000u) == 0x5A5A0000u);

        const first_hit_reference seeded_environment =
            attach_rng_seed(environment, seed);
        SSC_EXPECT(extract_rng_seed(seeded_environment) == seed);
        SSC_EXPECT(is_environment(seeded_environment));
        SSC_EXPECT(
            unpack_unorm24(seeded_environment.data0) ==
                unpack_unorm24(environment.data0)
        );
        SSC_EXPECT(
            unpack_unorm24(seeded_environment.data1) ==
                unpack_unorm24(environment.data1)
        );
    }

    const std::vector<uint32_t> instance_forward = {
        2u, INVALID_ID, 0u, 1u, 4u, 3u, 5u, 6u
    };
    const std::vector<uint32_t> light_forward = {
        INVALID_ID, 3u, 1u, 0u
    };
    SSC_EXPECT(forward_map_hit(
        mesh, instance_forward, light_forward
    ));
    SSC_EXPECT(mesh.instance == 6u);
    SSC_EXPECT(forward_map_hit(
        point, instance_forward, light_forward
    ));
    SSC_EXPECT(point.primitive == 0u);
    SSC_EXPECT(forward_map_hit(
        environment, instance_forward, light_forward
    ));

    first_hit_reference removed_mesh =
        encode_mesh(1u, 0u, 0.0f, 0.0f);
    SSC_EXPECT(!forward_map_hit(
        removed_mesh, instance_forward, light_forward
    ));
    first_hit_reference removed_light =
        encode_point_light(0u, 1.0f);
    SSC_EXPECT(!forward_map_hit(
        removed_light, instance_forward, light_forward
    ));
    first_hit_reference out_of_range =
        encode_mesh(99u, 0u, 0.0f, 0.0f);
    SSC_EXPECT(!forward_map_hit(
        out_of_range, instance_forward, light_forward
    ));
}

void test_owner_reservation()
{
    std::vector<owner_reference> owners(4);
    uint32_t slot = INVALID_ID;
    SSC_EXPECT(reserve_owner(owners, false, 10u, slot));
    SSC_EXPECT(slot == 0u);
    SSC_EXPECT(reserve_owner(owners, true, 11u, slot));
    SSC_EXPECT(slot == 1u);
    SSC_EXPECT(reserve_owner(owners, false, 12u, slot));
    SSC_EXPECT(slot == 2u);
    SSC_EXPECT(reserve_owner(owners, true, 13u, slot));
    SSC_EXPECT(slot == 3u);

    // A visible reprojection may replace an invisible owner.
    SSC_EXPECT(reserve_owner(owners, true, 14u, slot));
    SSC_EXPECT(slot == 0u);
    SSC_EXPECT(owners[slot].visible);
    SSC_EXPECT(owners[slot].source == 14u);

    // Invisible work may neither replace visible work nor overfill a cache.
    SSC_EXPECT(!reserve_owner(owners, false, 15u, slot));

    // Once every slot is visible, even another visible owner is rejected.
    SSC_EXPECT(reserve_owner(owners, true, 16u, slot));
    SSC_EXPECT(slot == 2u);
    SSC_EXPECT(!reserve_owner(owners, true, 17u, slot));
}

void test_owner_visible_over_invisible_contention()
{
    std::array<uint32_t, 2> owners = {
        packed_owner(false, 100u),
        packed_owner(false, 101u)
    };

    // Two invocations observe the same invisible owner before either CAS.
    const uint32_t stale_observation = owners[0];
    SSC_EXPECT(visible_owner_compare_exchange(
        owners[0], stale_observation, 10u
    ));
    SSC_EXPECT(!visible_owner_compare_exchange(
        owners[0], stale_observation, 20u
    ));

    // The loser must continue to the next slot; it may not overwrite the
    // visible winner in slot zero.
    const uint32_t second_observation = owners[1];
    SSC_EXPECT(visible_owner_compare_exchange(
        owners[1], second_observation, 20u
    ));
    SSC_EXPECT(owners[0] == packed_owner(true, 10u));
    SSC_EXPECT(owners[1] == packed_owner(true, 20u));

    const uint32_t visible_observation = owners[0];
    SSC_EXPECT(!visible_owner_compare_exchange(
        owners[0], visible_observation, 30u
    ));
    SSC_EXPECT(owners[0] == packed_owner(true, 10u));
}

void test_projection_roundtrip()
{
    constexpr vec3_reference points[] = {
        {0.0, 0.0, 1.0},
        {0.25, -0.5, 2.0},
        {-1.25, 0.75, 4.0},
        {2.0, 1.0, 8.0}
    };
    for(const vec3_reference& point: points)
    {
        const std::array<double, 3> projected =
            project_pinhole(point);
        const vec3_reference reconstructed =
            unproject_pinhole(projected);
        SSC_EXPECT(std::abs(reconstructed.x - point.x) < 1e-12);
        SSC_EXPECT(std::abs(reconstructed.y - point.y) < 1e-12);
        SSC_EXPECT(std::abs(reconstructed.z - point.z) < 1e-12);
    }
}

void test_histogram_threshold_and_roughness()
{
    const std::array<uint32_t, 13> bins = {
        10u, 20u, 30u, 40u, 50u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u
    };
    const histogram_threshold_reference threshold =
        histogram_threshold(bins, 5u, 0u, 100u, 0.70);
    SSC_EXPECT(threshold.requested_regular == 70u);
    SSC_EXPECT(threshold.baseline_regular == 5u);
    SSC_EXPECT(threshold.mandatory_forced == 0u);
    SSC_EXPECT(threshold.crossing_bin == 3u);
    SSC_EXPECT(threshold.selected_before == 60u);
    SSC_EXPECT(
        std::abs(threshold.crossing_probability - 0.125) < 1e-12
    );
    const double expected =
        5.0 + double(threshold.selected_before) +
        threshold.crossing_probability * bins[threshold.crossing_bin];
    SSC_EXPECT(std::abs(expected - 70.0) < 1e-12);

    const histogram_threshold_reference all =
        histogram_threshold(bins, 0u, 0u, 1000u, 1.0);
    SSC_EXPECT(all.crossing_bin == 13u);
    SSC_EXPECT(all.selected_before == 150u);

    const histogram_threshold_reference with_mandatory =
        histogram_threshold(bins, 5u, 7u, 100u, 0.70);
    SSC_EXPECT(with_mandatory.requested_regular == 70u);
    SSC_EXPECT(with_mandatory.baseline_regular == 5u);
    SSC_EXPECT(with_mandatory.mandatory_forced == 7u);
    SSC_EXPECT(with_mandatory.crossing_bin == 3u);
    SSC_EXPECT(with_mandatory.selected_before == 60u);
    SSC_EXPECT(std::abs(
        with_mandatory.crossing_probability - 0.125
    ) < 1e-12);
    const double mandatory_regular =
        double(with_mandatory.baseline_regular) +
        double(with_mandatory.selected_before) +
        with_mandatory.crossing_probability * bins[3];
    SSC_EXPECT(std::abs(mandatory_regular - 70.0) < 1e-12);
    SSC_EXPECT(std::abs(
        mandatory_regular + double(with_mandatory.mandatory_forced) - 77.0
    ) < 1e-12);

    const histogram_threshold_reference first_frame =
        histogram_threshold(bins, 0u, 100u, 100u, 1.0);
    SSC_EXPECT(first_frame.requested_regular == 100u);
    SSC_EXPECT(first_frame.baseline_regular == 0u);
    SSC_EXPECT(first_frame.mandatory_forced == 100u);
    SSC_EXPECT(first_frame.crossing_bin == 4u);
    SSC_EXPECT(first_frame.selected_before == 100u);
    SSC_EXPECT(first_frame.crossing_probability == 0.0);

    const histogram_threshold_reference forced_additional =
        histogram_threshold(bins, 8u, 7u, 100u, 0.10);
    SSC_EXPECT(forced_additional.requested_regular == 10u);
    SSC_EXPECT(forced_additional.baseline_regular == 8u);
    SSC_EXPECT(forced_additional.mandatory_forced == 7u);
    SSC_EXPECT(forced_additional.unavoidable_regular_over_budget == 0u);
    SSC_EXPECT(forced_additional.crossing_bin == 0u);
    SSC_EXPECT(forced_additional.selected_before == 0u);
    SSC_EXPECT(std::abs(
        forced_additional.crossing_probability - 0.2
    ) < 1e-12);

    const histogram_threshold_reference baseline_over_budget =
        histogram_threshold(bins, 15u, 7u, 100u, 0.10);
    SSC_EXPECT(baseline_over_budget.requested_regular == 10u);
    SSC_EXPECT(baseline_over_budget.baseline_regular == 15u);
    SSC_EXPECT(baseline_over_budget.mandatory_forced == 7u);
    SSC_EXPECT(
        baseline_over_budget.unavoidable_regular_over_budget == 5u
    );
    SSC_EXPECT(baseline_over_budget.crossing_bin == 0u);
    SSC_EXPECT(baseline_over_budget.crossing_probability == 0.0);

    const histogram_threshold_reference half_up =
        histogram_threshold(bins, 0u, 2u, 9u, 0.5);
    SSC_EXPECT(half_up.requested_regular == 5u);
    SSC_EXPECT(half_up.baseline_regular == 0u);
    SSC_EXPECT(half_up.mandatory_forced == 2u);
    SSC_EXPECT(half_up.crossing_bin == 0u);
    SSC_EXPECT(std::abs(half_up.crossing_probability - 0.5) < 1e-12);

    SSC_EXPECT(roughness_min_alpha(false, 1.0f, 1.0f, 0.0f) == 0.0f);
    SSC_EXPECT(roughness_min_alpha(true, 0.0f, 0.0f, 1.0f) == 0.0f);
    SSC_EXPECT(
        std::abs(roughness_min_alpha(
            true, 1.0f, 0.0f, 0.0f
        ) - 0.5f) < 1e-7f
    );
    SSC_EXPECT(
        std::abs(roughness_min_alpha(
            true, 0.0f, 1.0f, 1.0f
        ) - 0.1f) < 1e-7f
    );
    SSC_EXPECT(
        std::abs(roughness_min_alpha(
            true, 1.0f, 0.0f, 0.5f
        ) - 0.3f) < 1e-7f
    );
}

void test_dynamic_importance_range()
{
    positive_float_range_reference range;
    range.include(0.0f);
    range.include(-1.0f);
    range.include(std::numeric_limits<float>::infinity());
    range.include(std::numeric_limits<float>::quiet_NaN());
    SSC_EXPECT(!range.valid());

    const std::array<float, 4> counts = {
        8191.0f,
        1048575.0f,
        134217728.0f,
        17179869184.0f
    };
    std::array<float, 4> weights;
    for(size_t i = 0u; i < counts.size(); ++i)
    {
        weights[i] = importance_from_count(counts[i]);
        SSC_EXPECT(weights[i] > 0.0f);
        SSC_EXPECT(std::isfinite(weights[i]));
        range.include(weights[i]);
    }

    SSC_EXPECT(range.valid());
    SSC_EXPECT(range.maximum() == weights.front());
    SSC_EXPECT(range.minimum() == weights.back());
    for(size_t i = 1u; i < weights.size(); ++i)
    {
        SSC_EXPECT(weights[i - 1u] > weights[i]);
        SSC_EXPECT(
            float_bits(weights[i - 1u]) > float_bits(weights[i])
        );
    }

    std::array<uint32_t, 4> bins;
    for(size_t i = 0u; i < weights.size(); ++i)
        bins[i] = dynamic_log13_bin(weights[i], range);
    SSC_EXPECT(bins.front() == 0u);
    SSC_EXPECT(bins.back() == 12u);
    SSC_EXPECT(bins[0] < bins[1]);
    SSC_EXPECT(bins[1] < bins[2]);
    SSC_EXPECT(bins[2] < bins[3]);

    positive_float_range_reference equal_range;
    equal_range.include(0.25f);
    SSC_EXPECT(dynamic_log13_bin(0.25f, equal_range) == 0u);
}

void test_two_pass_primary_depth_pairing()
{
    const std::vector<primary_depth_sample_reference> samples = {
        {true, true, 5.0f, 100.0f},
        {true, true, 3.0f, 0.2f},
        {true, true, 3.0f, 0.7f},
        {false, true, 1.0f, 1000.0f},
        {true, false, 0.0f, 0.0f}
    };
    const primary_depth_summary_reference summary =
        preprocess_primary_depth(samples);
    SSC_EXPECT(bits_float(summary.min_bits) == 3.0f);
    SSC_EXPECT(std::isinf(bits_float(summary.max_bits)));
    SSC_EXPECT(bits_float(summary.slope_bits) == 0.7f);

    // Without a non-surface sentinel, the ordinary finite range survives.
    const primary_depth_summary_reference finite =
        preprocess_primary_depth({
            {true, true, 5.0f, 100.0f},
            {true, true, 3.0f, 0.2f}
        });
    SSC_EXPECT(bits_float(finite.min_bits) == 3.0f);
    SSC_EXPECT(bits_float(finite.max_bits) == 5.0f);
    SSC_EXPECT(bits_float(finite.slope_bits) == 0.2f);

    const primary_depth_summary_reference non_surface =
        preprocess_primary_depth({
            {true, false, 0.0f, 0.0f}
        });
    SSC_EXPECT(std::isinf(bits_float(non_surface.min_bits)));
    SSC_EXPECT(std::isinf(bits_float(non_surface.max_bits)));
    SSC_EXPECT(non_surface.slope_bits == 0u);
}

void test_single_primary_ray_cap()
{
    SSC_EXPECT(single_density_delta(12) == 1);
    SSC_EXPECT(single_density_delta(1) == 1);
    SSC_EXPECT(single_density_delta(0) == 0);
    SSC_EXPECT(single_density_delta(-4) == -4);

    const auto backlog = plan_single_primary(
        0b0011u, 0b1100u, false, false
    );
    SSC_EXPECT(backlog.trace_mask == 0b0100u);
    SSC_EXPECT(
        (backlog.trace_mask & (backlog.trace_mask - 1u)) == 0u
    );
    SSC_EXPECT(backlog.ray_count == 1u);

    const auto failed_validation = plan_single_primary(
        0b1010u, 0u, true, true
    );
    SSC_EXPECT(failed_validation.trace_mask == 0b0010u);
    SSC_EXPECT(failed_validation.reuse_failed_validation_hit);
    SSC_EXPECT(!failed_validation.emergency_trace);
    SSC_EXPECT(failed_validation.ray_count == 1u);

    const auto cold_pixel = plan_single_primary(
        0u, 0u, true, false
    );
    SSC_EXPECT(cold_pixel.trace_mask == 0u);
    SSC_EXPECT(cold_pixel.emergency_trace);
    SSC_EXPECT(cold_pixel.ray_count == 1u);

    const auto idle_visible_pixel = plan_single_primary(
        0u, 0u, false, false
    );
    SSC_EXPECT(idle_visible_pixel.ray_count == 0u);

    for(const auto& plan: {
        backlog, failed_validation, cold_pixel, idle_visible_pixel
    })
        SSC_EXPECT(plan.ray_count <= 1u);
}

void test_invalidation_state_machine()
{
    invalidation_reference state;
    state.reset_accumulation(false);
    state.reset_accumulation(true);
    SSC_EXPECT(state.geometry_history);
    SSC_EXPECT(state.radiance_history);

    state.invalidate_radiance();
    state.apply();
    SSC_EXPECT(state.geometry_history);
    SSC_EXPECT(!state.radiance_history);

    state.radiance_history = true;
    state.invalidate_radiance();
    state.invalidate_hard();
    state.invalidate_radiance();
    state.apply();
    SSC_EXPECT(!state.geometry_history);
    SSC_EXPECT(!state.radiance_history);
    SSC_EXPECT(state.pending == pending_reset::none);
}

void test_history_and_options()
{
    const ssc_options_reference defaults;
    SSC_EXPECT(defaults.valid());
    SSC_EXPECT(defaults.slots == 12u);
    SSC_EXPECT(defaults.max_history == 0u);
    SSC_EXPECT(defaults.reprojection == reprojection_mode::two_pass);
    SSC_EXPECT(!ssc_options_reference{0u}.valid());
    SSC_EXPECT(!ssc_options_reference{17u}.valid());

    history_reference history;
    SSC_EXPECT(!history.can_reproject(0u));
    history.rendered(41u);
    SSC_EXPECT(history.can_reproject(42u));

    history.reset_accumulation(false);
    SSC_EXPECT(history.can_reproject(42u));
    history.reset_accumulation(true);
    SSC_EXPECT(history.can_reproject(42u));

    SSC_EXPECT(!history.can_reproject(41u));
    SSC_EXPECT(!history.can_reproject(43u));
    history.invalidate();
    SSC_EXPECT(!history.can_reproject(42u));

    // max_history=0 is an uncapped running mean; finite limits establish a
    // lower bound on the weight of newly shaded samples.
    SSC_EXPECT(std::abs(history_blend_alpha(3.0f, 0u) - 0.25f) < 1e-7f);
    SSC_EXPECT(std::abs(history_blend_alpha(100.0f, 4u) - 0.25f) < 1e-7f);
    SSC_EXPECT(history_blend_alpha(100.0f, 1u) == 1.0f);
    SSC_EXPECT(history_blend_alpha(0.0f, 64u) == 1.0f);

    // Reprojection implementation choice must not alter temporal eligibility.
    ssc_options_reference fast;
    fast.reprojection = reprojection_mode::single_pass;
    ssc_options_reference deterministic;
    deterministic.reprojection = reprojection_mode::two_pass;
    history.rendered(100u);
    SSC_EXPECT(fast.valid() == deterministic.valid());
    SSC_EXPECT(history.can_reproject(101u));
}

bool valid_resolve_radiance(const std::array<float, 4>& value)
{
    return value[3] > 0.0f &&
        std::all_of(value.begin(), value.end(), [](float component) {
            return std::isfinite(component);
        });
}

bool needs_resolve_fallback(
    uint32_t mask,
    uint32_t slots,
    const std::vector<std::array<float, 4>>& radiance
){
    const uint32_t visible = visibility(mask, slots);
    for(uint32_t slot = 0u; slot < slots; ++slot)
    {
        if((visible & (1u << slot)) != 0u &&
           valid_resolve_radiance(radiance.at(slot)))
            return false;
    }
    return true;
}

struct resolve_reference
{
    std::array<float, 3> color{};
    std::array<float, 3> second_moment{};
    uint32_t contributing_samples = 0u;
};

resolve_reference resolve_equal_weight(
    uint32_t mask,
    uint32_t slots,
    const std::vector<std::array<float, 4>>& radiance
){
    resolve_reference result;
    const uint32_t visible = visibility(mask, slots);
    for(uint32_t slot = 0u; slot < slots; ++slot)
    {
        if((visible & (1u << slot)) == 0u ||
           !valid_resolve_radiance(radiance.at(slot)))
            continue;
        for(uint32_t channel = 0u; channel < 3u; ++channel)
        {
            result.color[channel] += radiance[slot][channel];
            result.second_moment[channel] +=
                radiance[slot][channel] * radiance[slot][channel];
        }
        result.contributing_samples++;
    }
    if(result.contributing_samples != 0u)
    {
        const float normalization =
            1.0f / float(result.contributing_samples);
        for(uint32_t channel = 0u; channel < 3u; ++channel)
        {
            result.color[channel] *= normalization;
            result.second_moment[channel] *= normalization;
        }
    }
    return result;
}

void test_resolve_equal_sample_weight()
{
    constexpr uint32_t slots = 4u;
    uint32_t mask = set_visible(0u, slots, 0u);
    mask = set_visible(mask, slots, 1u);
    std::vector<std::array<float, 4>> radiance(
        slots, {0.0f, 0.0f, 0.0f, 0.0f}
    );

    // History counts differ by two orders of magnitude, but both stable
    // subpixel estimates have exactly one spatial reconstruction vote.
    radiance[0] = {1.0f, 0.0f, 0.0f, 100.0f};
    radiance[1] = {0.0f, 0.0f, 1.0f, 1.0f};
    const resolve_reference result =
        resolve_equal_weight(mask, slots, radiance);
    SSC_EXPECT(result.contributing_samples == 2u);
    SSC_EXPECT(std::abs(result.color[0] - 0.5f) < 1e-7f);
    SSC_EXPECT(std::abs(result.color[1]) < 1e-7f);
    SSC_EXPECT(std::abs(result.color[2] - 0.5f) < 1e-7f);
    SSC_EXPECT(std::abs(result.second_moment[0] - 0.5f) < 1e-7f);
    SSC_EXPECT(std::abs(result.second_moment[2] - 0.5f) < 1e-7f);
}

void test_resolve_fallback_decision()
{
    constexpr uint32_t slots = 4u;
    uint32_t mask = set_visible(0u, slots, 1u);
    std::vector<std::array<float, 4>> radiance(
        slots, {0.0f, 0.0f, 0.0f, 0.0f}
    );
    SSC_EXPECT(needs_resolve_fallback(mask, slots, radiance));

    // A finite black path with one history sample is a valid estimate.
    radiance[1] = {0.0f, 0.0f, 0.0f, 1.0f};
    SSC_EXPECT(!needs_resolve_fallback(mask, slots, radiance));

    radiance[1][0] = std::numeric_limits<float>::infinity();
    SSC_EXPECT(needs_resolve_fallback(mask, slots, radiance));
    radiance[1] = {
        1.0f, 2.0f,
        std::numeric_limits<float>::quiet_NaN(), 1.0f
    };
    SSC_EXPECT(needs_resolve_fallback(mask, slots, radiance));

    // A finite record in an invisible slot cannot suppress the fallback.
    radiance[1] = {1.0f, 2.0f, 3.0f, 1.0f};
    mask = set_invisible(mask, slots, 1u);
    SSC_EXPECT(needs_resolve_fallback(mask, slots, radiance));
}

}

int main()
{
    try
    {
        test_mask_layout();
        test_unorm24();
        test_first_hit_pack_and_forward_maps();
        test_owner_reservation();
        test_owner_visible_over_invisible_contention();
        test_projection_roundtrip();
        test_histogram_threshold_and_roughness();
        test_dynamic_importance_range();
        test_two_pass_primary_depth_pairing();
        test_single_primary_ray_cap();
        test_invalidation_state_machine();
        test_history_and_options();
        test_resolve_equal_sample_weight();
        test_resolve_fallback_decision();
        std::cout << "SSC CPU tests passed\n";
        return EXIT_SUCCESS;
    }
    catch(const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
