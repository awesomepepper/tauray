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
    uint32_t crossing_priority;
    double crossing_probability;
    uint32_t selected_before;
    uint32_t requested;
};

histogram_threshold_reference histogram_threshold(
    const std::array<uint32_t, 15>& priorities,
    uint32_t pixel_count,
    double shading_rate
){
    const uint32_t requested = uint32_t(std::llround(
        std::max(shading_rate, 0.0) * double(pixel_count)
    ));
    double remaining = double(requested);
    uint32_t selected = 0u;
    for(uint32_t priority = 0u; priority < priorities.size(); ++priority)
    {
        if(remaining >= double(priorities[priority]))
        {
            remaining -= double(priorities[priority]);
            selected += priorities[priority];
            continue;
        }
        return {
            priority,
            priorities[priority] == 0u ?
                0.0 : remaining / double(priorities[priority]),
            selected,
            requested
        };
    }
    return {15u, 0.0, selected, requested};
}

uint32_t least_shaded_slot_reference(const std::vector<float>& counts)
{
    uint32_t best_slot = MAX_SLOTS;
    float best_count = std::numeric_limits<float>::max();
    for(uint32_t slot = 0u; slot < counts.size(); ++slot)
    {
        float count = counts[slot];
        if(!std::isfinite(count) || count <= 0.0f)
            count = 0.0f;
        if(best_slot == MAX_SLOTS || count < best_count)
        {
            best_slot = slot;
            best_count = count;
        }
    }
    return best_slot;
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
    reservoir_only,
    radiance_only,
    hard
};

struct invalidation_reference
{
    pending_reset pending = pending_reset::none;
    bool geometry_history = true;
    bool radiance_history = true;
    bool reservoir_history = true;
    bool reservoir_telemetry = true;

    void reset_accumulation(bool /*reset_sample_counter*/)
    {
        // Renderer-level accumulation resets are intentionally ignored.
    }

    void invalidate_radiance()
    {
        if(pending != pending_reset::hard)
            pending = pending_reset::radiance_only;
    }

    void invalidate_reservoir()
    {
        if(pending == pending_reset::none)
            pending = pending_reset::reservoir_only;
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
            reservoir_history = false;
            reservoir_telemetry = false;
        }
        else if(pending == pending_reset::radiance_only)
        {
            radiance_history = false;
            reservoir_history = false;
        }
        else if(pending == pending_reset::reservoir_only)
            reservoir_history = false;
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

struct pixel_reference
{
    int x = 0;
    int y = 0;
};

bool operator==(pixel_reference a, pixel_reference b)
{
    return a.x == b.x && a.y == b.y;
}

bool in_bounds(pixel_reference pixel, pixel_reference size)
{
    return pixel.x >= 0 && pixel.y >= 0 &&
        pixel.x < size.x && pixel.y < size.y;
}

uint32_t bit_count(uint32_t bits)
{
    uint32_t count = 0u;
    while(bits != 0u)
    {
        bits &= bits - 1u;
        ++count;
    }
    return count;
}

uint32_t choose_nth_bit(uint32_t bits, uint32_t n)
{
    const uint32_t count = bit_count(bits);
    if(count == 0u)
        return INVALID_ID;
    n %= count;
    for(uint32_t i = 0u; i < n; ++i)
        bits &= bits - 1u;
    for(uint32_t slot = 0u; slot < 32u; ++slot)
        if((bits & (1u << slot)) != 0u)
            return slot;
    return INVALID_ID;
}

bool v1_baseline_pixel(
    pixel_reference pixel,
    uint32_t sample_index,
    uint32_t baseline_size
){
    if(baseline_size == 0u || baseline_size > MAX_SLOTS ||
       pixel.x < 0 || pixel.y < 0)
        return false;
    const uint32_t area = baseline_size * baseline_size;
    const uint32_t local_index =
        uint32_t(pixel.y) % baseline_size * baseline_size +
        uint32_t(pixel.x) % baseline_size;
    return local_index == sample_index % area;
}

uint32_t v1_baseline_slot(
    uint32_t candidates,
    uint32_t sample_index,
    uint32_t baseline_size
){
    if(candidates == 0u || baseline_size == 0u ||
       baseline_size > MAX_SLOTS)
        return INVALID_ID;
    const uint32_t area = baseline_size * baseline_size;
    return choose_nth_bit(candidates, sample_index / area);
}

bool v1_scheduler_slot(
    bool new_visible,
    bool geometry_risk,
    bool visible,
    bool baseline_pixel,
    bool baseline_slot,
    bool reset_refresh
){
    return visible && (
        new_visible || geometry_risk ||
        (baseline_pixel && baseline_slot) || reset_refresh
    );
}

uint32_t v1_shading_update_mask(
    uint32_t mask,
    uint32_t slots,
    uint32_t new_visible,
    bool geometry_risk,
    pixel_reference pixel,
    uint32_t sample_index,
    uint32_t baseline_size,
    bool reset_refresh
){
    const uint32_t visible = visibility(mask, slots);
    uint32_t selected = new_visible & visible;
    if(geometry_risk)
        selected |= visible;
    if(v1_baseline_pixel(pixel, sample_index, baseline_size))
    {
        const uint32_t baseline_slot = v1_baseline_slot(
            visible, sample_index, baseline_size
        );
        if(baseline_slot != INVALID_ID)
            selected |= 1u << baseline_slot;
    }
    if(reset_refresh)
        selected = visible;
    return selected;
}

enum class first_hit_event
{
    store_new,
    validation_pass,
    validation_fail
};

struct first_hit_transition_reference
{
    uint32_t mask = 0u;
    uint32_t new_visible = 0u;
    bool invalidated_before_replacement = false;
    bool replacement_created = false;
};

void apply_first_hit_event(
    first_hit_transition_reference& state,
    uint32_t slots,
    uint32_t slot,
    first_hit_event event,
    bool has_replacement = false
){
    const uint32_t bit = 1u << slot;
    if(event == first_hit_event::store_new)
    {
        state.mask = set_visible(state.mask, slots, slot);
        state.new_visible |= bit;
        return;
    }

    const bool was_visible =
        (visibility(state.mask, slots) & bit) != 0u;
    if(event == first_hit_event::validation_pass)
    {
        state.mask = set_visible(state.mask, slots, slot);
        if(!was_visible)
            state.new_visible |= bit;
        return;
    }

    state.mask = set_invisible(state.mask, slots, slot);
    if(has_replacement && visibility(state.mask, slots) == 0u)
    {
        state.invalidated_before_replacement =
            (visibility(state.mask, slots) & bit) == 0u;
        state.mask = set_visible(state.mask, slots, slot);
        state.new_visible |= bit;
        state.replacement_created = true;
    }
}

uint32_t positive_mod(int value, uint32_t modulus)
{
    const int signed_modulus = int(modulus);
    const int remainder = value % signed_modulus;
    return uint32_t(
        remainder < 0 ? remainder + signed_modulus : remainder
    );
}

struct lattice_tables_reference
{
    std::vector<uint32_t> ranges;
    std::vector<pixel_reference> offsets;
};

lattice_tables_reference make_lattice_tables_reference(
    uint32_t baseline_size,
    float min_radius,
    float max_radius
){
    if(baseline_size == 0u || baseline_size > MAX_SLOTS ||
       !std::isfinite(min_radius) || !std::isfinite(max_radius) ||
       min_radius < 0.0f || max_radius < min_radius)
        throw std::invalid_argument("invalid V1 lattice parameters");

    lattice_tables_reference result;
    const uint32_t class_count = baseline_size * baseline_size;
    result.ranges.reserve(size_t(class_count) + 1u);
    const int extent = int(std::ceil(max_radius));
    const float min_radius_sq = min_radius * min_radius;
    const float max_radius_sq = max_radius * max_radius;
    for(uint32_t delta_y = 0u; delta_y < baseline_size; ++delta_y)
    for(uint32_t delta_x = 0u; delta_x < baseline_size; ++delta_x)
    {
        result.ranges.push_back(uint32_t(result.offsets.size()));
        for(int y = -extent; y <= extent; ++y)
        for(int x = -extent; x <= extent; ++x)
        {
            if(x == 0 && y == 0)
                continue;
            const float radius_sq = float(x * x + y * y);
            if(radius_sq < min_radius_sq || radius_sq > max_radius_sq)
                continue;
            if(positive_mod(x, baseline_size) != delta_x ||
               positive_mod(y, baseline_size) != delta_y)
                continue;
            result.offsets.push_back({x, y});
        }
    }
    result.ranges.push_back(uint32_t(result.offsets.size()));
    return result;
}

bool lattice_range_index(
    pixel_reference receiver,
    uint32_t phase_index,
    uint32_t baseline_size,
    uint32_t& range_index
){
    if(receiver.x < 0 || receiver.y < 0 || baseline_size == 0u ||
       baseline_size > MAX_SLOTS ||
       phase_index >= baseline_size * baseline_size)
        return false;
    const uint32_t phase_x = phase_index % baseline_size;
    const uint32_t phase_y = phase_index / baseline_size;
    const uint32_t residue_x = uint32_t(receiver.x) % baseline_size;
    const uint32_t residue_y = uint32_t(receiver.y) % baseline_size;
    const uint32_t delta_x =
        (phase_x + baseline_size - residue_x) % baseline_size;
    const uint32_t delta_y =
        (phase_y + baseline_size - residue_y) % baseline_size;
    range_index = delta_y * baseline_size + delta_x;
    return true;
}

bool lattice_offset_at(
    const lattice_tables_reference& table,
    uint32_t range_index,
    uint32_t local_index,
    pixel_reference& offset
){
    if(range_index + 1u >= table.ranges.size())
        return false;
    const uint32_t begin = table.ranges[range_index];
    const uint32_t end = table.ranges[range_index + 1u];
    if(begin > end || end > table.offsets.size() ||
       local_index >= end - begin)
        return false;
    offset = table.offsets[begin + local_index];
    return true;
}

bool lattice_neighbor_reference(
    const lattice_tables_reference& table,
    uint32_t baseline_size,
    pixel_reference receiver,
    pixel_reference display_size,
    uint32_t phase_index,
    uint32_t local_index,
    pixel_reference& neighbor
){
    if(!in_bounds(receiver, display_size))
        return false;
    uint32_t range_index;
    if(!lattice_range_index(
        receiver, phase_index, baseline_size, range_index
    ))
        return false;
    pixel_reference offset;
    if(!lattice_offset_at(
        table, range_index, local_index, offset
    ))
        return false;
    neighbor = {receiver.x + offset.x, receiver.y + offset.y};
    return in_bounds(neighbor, display_size) && !(neighbor == receiver);
}

struct v1_sampling_options_reference
{
    uint32_t baseline_size = 3u;
    uint32_t spatial_samples = 4u;
    uint32_t adaptive_samples = 2u;
    uint32_t adaptive_max_probes = 8u;
    uint32_t max_bounces = 3u;
    float min_radius = 1.0f;
    float max_radius = 32.0f;
    float max_confidence = 20.0f;

    bool valid() const
    {
        return baseline_size >= 1u && baseline_size <= MAX_SLOTS &&
            spatial_samples <= MAX_SLOTS &&
            adaptive_samples <= spatial_samples &&
            adaptive_max_probes >= adaptive_samples &&
            adaptive_max_probes <= 64u &&
            max_bounces >= 1u && max_bounces <= 63u &&
            std::isfinite(min_radius) && std::isfinite(max_radius) &&
            min_radius >= 0.0f && max_radius >= min_radius &&
            max_radius <= 512.0f &&
            std::isfinite(max_confidence) && max_confidence >= 1.0f;
    }
};

struct donor_slot_reference
{
    bool occupied = false;
    bool visible = false;
    bool updated = false;
    bool compatible = false;
    float compatibility = -1.0f;
};

struct donor_choice_reference
{
    uint32_t slot = INVALID_ID;
    float compatibility = -1.0f;

    bool found() const
    {
        return slot != INVALID_ID;
    }
};

donor_choice_reference choose_neighbor_donor(
    pixel_reference receiver,
    pixel_reference neighbor,
    pixel_reference display_size,
    const std::vector<donor_slot_reference>& slots
){
    donor_choice_reference result;
    if(receiver == neighbor || !in_bounds(neighbor, display_size))
        return result;
    for(uint32_t slot = 0u; slot < slots.size(); ++slot)
    {
        const donor_slot_reference& candidate = slots[slot];
        if(!candidate.occupied || !candidate.visible ||
           !candidate.updated || !candidate.compatible ||
           !std::isfinite(candidate.compatibility) ||
           candidate.compatibility < 0.0f)
            continue;
        if(candidate.compatibility > result.compatibility)
        {
            result.slot = slot;
            result.compatibility = candidate.compatibility;
        }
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
    // Priority 0 is the rotating baseline, priority 1 contains unshaded
    // samples, and priorities 2..14 are the logarithmic importance bins.
    const std::array<uint32_t, 15> priorities = {
        5u, 7u, 10u, 20u, 30u, 40u, 50u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    const histogram_threshold_reference threshold =
        histogram_threshold(priorities, 100u, 0.70);
    SSC_EXPECT(threshold.requested == 70u);
    SSC_EXPECT(threshold.crossing_priority == 4u);
    SSC_EXPECT(threshold.selected_before == 42u);
    SSC_EXPECT(
        std::abs(threshold.crossing_probability - 28.0 / 30.0) < 1e-12
    );
    const double expected =
        double(threshold.selected_before) +
        threshold.crossing_probability *
            priorities[threshold.crossing_priority];
    SSC_EXPECT(std::abs(expected - 70.0) < 1e-12);

    const histogram_threshold_reference all =
        histogram_threshold(priorities, 1000u, 1.0);
    SSC_EXPECT(all.crossing_priority == 15u);
    SSC_EXPECT(all.selected_before == 162u);

    std::array<uint32_t, 15> cold{};
    cold[1] = 100u;
    const histogram_threshold_reference first_frame =
        histogram_threshold(cold, 100u, 0.70);
    SSC_EXPECT(first_frame.requested == 70u);
    SSC_EXPECT(first_frame.crossing_priority == 1u);
    SSC_EXPECT(first_frame.selected_before == 0u);
    SSC_EXPECT(std::abs(
        first_frame.crossing_probability - 0.70
    ) < 1e-12);

    std::array<uint32_t, 15> baseline{};
    baseline[0] = 15u;
    const histogram_threshold_reference baseline_over_budget =
        histogram_threshold(baseline, 100u, 0.10);
    SSC_EXPECT(baseline_over_budget.requested == 10u);
    SSC_EXPECT(baseline_over_budget.crossing_priority == 0u);
    SSC_EXPECT(std::abs(
        baseline_over_budget.crossing_probability - 2.0 / 3.0
    ) < 1e-12);

    const histogram_threshold_reference zero =
        histogram_threshold(baseline, 100u, 0.0);
    SSC_EXPECT(zero.requested == 0u);
    SSC_EXPECT(zero.crossing_priority == 0u);
    SSC_EXPECT(zero.crossing_probability == 0.0);

    std::array<uint32_t, 15> rounded{};
    rounded[1] = 2u;
    rounded[2] = 7u;
    const histogram_threshold_reference half_up =
        histogram_threshold(rounded, 9u, 0.5);
    SSC_EXPECT(half_up.requested == 5u);
    SSC_EXPECT(half_up.selected_before == 2u);
    SSC_EXPECT(half_up.crossing_priority == 2u);
    SSC_EXPECT(std::abs(
        half_up.crossing_probability - 3.0 / 7.0
    ) < 1e-12);

    // Invalid histories must still produce a deterministic priority-0
    // baseline candidate, with ties resolved in favor of the lowest slot.
    SSC_EXPECT(least_shaded_slot_reference({
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -1.0f,
    }) == 0u);
    SSC_EXPECT(least_shaded_slot_reference({2.0f, 2.0f, 3.0f}) == 0u);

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
    SSC_EXPECT(state.reservoir_history);
    SSC_EXPECT(state.reservoir_telemetry);

    state.invalidate_reservoir();
    state.apply();
    SSC_EXPECT(state.geometry_history);
    SSC_EXPECT(state.radiance_history);
    SSC_EXPECT(!state.reservoir_history);
    SSC_EXPECT(state.reservoir_telemetry);

    state.reservoir_history = true;
    state.invalidate_radiance();
    state.apply();
    SSC_EXPECT(state.geometry_history);
    SSC_EXPECT(!state.radiance_history);
    SSC_EXPECT(!state.reservoir_history);
    SSC_EXPECT(state.reservoir_telemetry);

    state.radiance_history = true;
    state.reservoir_history = true;
    state.invalidate_reservoir();
    state.invalidate_radiance();
    SSC_EXPECT(state.pending == pending_reset::radiance_only);
    state.invalidate_reservoir();
    SSC_EXPECT(state.pending == pending_reset::radiance_only);
    state.invalidate_hard();
    state.invalidate_radiance();
    state.invalidate_reservoir();
    state.apply();
    SSC_EXPECT(!state.geometry_history);
    SSC_EXPECT(!state.radiance_history);
    SSC_EXPECT(!state.reservoir_history);
    SSC_EXPECT(!state.reservoir_telemetry);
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

void test_v1_scheduler_contract()
{
    // This truth table covers the mandatory set, including radiance resets.
    // Optional budgeted updates are exercised in ssc_restir_refresh_gpu.
    for(uint32_t n = 0u; n < 2u; ++n)
    for(uint32_t g = 0u; g < 2u; ++g)
    for(uint32_t v = 0u; v < 2u; ++v)
    for(uint32_t b = 0u; b < 2u; ++b)
    for(uint32_t s = 0u; s < 2u; ++s)
    for(uint32_t reset = 0u; reset < 2u; ++reset)
    {
        const bool expected = v != 0u && (
            n != 0u || g != 0u ||
            (b != 0u && s != 0u) || reset != 0u
        );
        SSC_EXPECT(v1_scheduler_slot(
            n != 0u, g != 0u, v != 0u, b != 0u, s != 0u,
            reset != 0u
        ) == expected);
    }

    constexpr uint32_t slots = 4u;
    uint32_t mask = set_visible(0u, slots, 0u);
    mask = set_visible(mask, slots, 2u);
    mask = set_visible(mask, slots, 3u);
    const uint32_t visible = visibility(mask, slots);
    SSC_EXPECT(visible == 0b1101u);

    // B=2 revisits local pixel (0,0) every four frames. The epoch rotates
    // deterministically through the visible candidate bits.
    SSC_EXPECT(v1_baseline_slot(visible, 0u, 2u) == 0u);
    SSC_EXPECT(v1_baseline_slot(visible, 4u, 2u) == 2u);
    SSC_EXPECT(v1_baseline_slot(visible, 8u, 2u) == 3u);
    SSC_EXPECT(v1_baseline_slot(visible, 12u, 2u) == 0u);

    const pixel_reference baseline_pixel{0, 0};
    const pixel_reference ordinary_pixel{1, 0};
    SSC_EXPECT(v1_baseline_pixel(baseline_pixel, 4u, 2u));
    SSC_EXPECT(!v1_baseline_pixel(ordinary_pixel, 4u, 2u));

    // An N bit for an invisible slot is rejected. The fresh visible slot and
    // exactly one deterministic baseline slot survive.
    const uint32_t fresh = 0b1010u;
    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, 0u, false, baseline_pixel, 4u, 2u, false
    ) == 0b0100u);
    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, fresh, false, baseline_pixel, 4u, 2u, false
    ) == 0b1100u);
    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, fresh, false, ordinary_pixel, 4u, 2u, false
    ) == 0b1000u);
    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, 0u, true, ordinary_pixel, 4u, 2u, false
    ) == visible);

    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, 0u, false, ordinary_pixel, 4u, 2u, false
    ) == 0u);
    SSC_EXPECT(v1_shading_update_mask(
        mask, slots, 0u, false, ordinary_pixel, 4u, 2u, true
    ) == visible);
}

void test_v1_new_visible_state_machine()
{
    constexpr uint32_t slots = 4u;

    first_hit_transition_reference fresh;
    apply_first_hit_event(
        fresh, slots, 1u, first_hit_event::store_new
    );
    SSC_EXPECT(visibility(fresh.mask, slots) == 0b0010u);
    SSC_EXPECT(fresh.new_visible == 0b0010u);

    first_hit_transition_reference already_visible;
    already_visible.mask = set_visible(0u, slots, 2u);
    apply_first_hit_event(
        already_visible, slots, 2u, first_hit_event::validation_pass
    );
    SSC_EXPECT(already_visible.new_visible == 0u);

    first_hit_transition_reference true_zero_to_one;
    true_zero_to_one.mask = set_invisible(0u, slots, 2u);
    apply_first_hit_event(
        true_zero_to_one, slots, 2u,
        first_hit_event::validation_pass
    );
    SSC_EXPECT(visibility(true_zero_to_one.mask, slots) == 0b0100u);
    SSC_EXPECT(true_zero_to_one.new_visible == 0b0100u);

    first_hit_transition_reference invalid;
    invalid.mask = set_visible(0u, slots, 0u);
    apply_first_hit_event(
        invalid, slots, 0u, first_hit_event::validation_fail, false
    );
    SSC_EXPECT(visibility(invalid.mask, slots) == 0u);
    SSC_EXPECT(invalid.new_visible == 0u);
    SSC_EXPECT(!invalid.replacement_created);

    first_hit_transition_reference replacement;
    replacement.mask = set_visible(0u, slots, 0u);
    apply_first_hit_event(
        replacement, slots, 0u,
        first_hit_event::validation_fail, true
    );
    SSC_EXPECT(replacement.invalidated_before_replacement);
    SSC_EXPECT(replacement.replacement_created);
    SSC_EXPECT(visibility(replacement.mask, slots) == 0b0001u);
    SSC_EXPECT(replacement.new_visible == 0b0001u);

    // A failed slot cannot be replaced while another visible slot remains.
    first_hit_transition_reference not_final;
    not_final.mask = set_visible(0u, slots, 0u);
    not_final.mask = set_visible(not_final.mask, slots, 3u);
    apply_first_hit_event(
        not_final, slots, 0u,
        first_hit_event::validation_fail, true
    );
    SSC_EXPECT(!not_final.replacement_created);
    SSC_EXPECT(visibility(not_final.mask, slots) == 0b1000u);
    SSC_EXPECT(not_final.new_visible == 0u);

    // A radiance-only reset affects U, not N or primary visibility state.
    first_hit_transition_reference reset_only;
    reset_only.mask = set_visible(0u, slots, 3u);
    const uint32_t selected = v1_shading_update_mask(
        reset_only.mask, slots, reset_only.new_visible, false,
        {1, 0}, 4u, 2u, true
    );
    SSC_EXPECT(selected == 0b1000u);
    SSC_EXPECT(reset_only.new_visible == 0u);
    SSC_EXPECT(visibility(reset_only.mask, slots) == 0b1000u);
}

void test_v1_lattice_tables()
{
    constexpr uint32_t baseline_size = 3u;
    constexpr float min_radius = 1.0f;
    constexpr float max_radius = 5.0f;
    const lattice_tables_reference table =
        make_lattice_tables_reference(
            baseline_size, min_radius, max_radius
        );
    SSC_EXPECT(table.ranges.size() == baseline_size * baseline_size + 1u);
    SSC_EXPECT(table.ranges.front() == 0u);
    SSC_EXPECT(table.ranges.back() == table.offsets.size());

    for(uint32_t delta_y = 0u; delta_y < baseline_size; ++delta_y)
    for(uint32_t delta_x = 0u; delta_x < baseline_size; ++delta_x)
    {
        const uint32_t range_index =
            delta_y * baseline_size + delta_x;
        const uint32_t begin = table.ranges[range_index];
        const uint32_t end = table.ranges[range_index + 1u];
        SSC_EXPECT(begin <= end);
        SSC_EXPECT(end <= table.offsets.size());
        SSC_EXPECT(begin < end);
        for(uint32_t index = begin; index < end; ++index)
        {
            const pixel_reference offset = table.offsets[index];
            SSC_EXPECT(offset.x != 0 || offset.y != 0);
            const float radius_sq = float(
                offset.x * offset.x + offset.y * offset.y
            );
            SSC_EXPECT(radius_sq >= min_radius * min_radius);
            SSC_EXPECT(radius_sq <= max_radius * max_radius);
            SSC_EXPECT(
                positive_mod(offset.x, baseline_size) == delta_x
            );
            SSC_EXPECT(
                positive_mod(offset.y, baseline_size) == delta_y
            );

            pixel_reference via_range;
            SSC_EXPECT(lattice_offset_at(
                table, range_index, index - begin, via_range
            ));
            SSC_EXPECT(via_range == offset);
        }
        pixel_reference invalid_offset;
        SSC_EXPECT(!lattice_offset_at(
            table, range_index, end - begin, invalid_offset
        ));
    }

    // The range selected for a receiver/phase contains exactly the offsets
    // that land the donor pixel on that phase's residue class.
    for(int receiver_y = 0; receiver_y < 6; ++receiver_y)
    for(int receiver_x = 0; receiver_x < 6; ++receiver_x)
    for(uint32_t phase = 0u;
        phase < baseline_size * baseline_size;
        ++phase)
    {
        uint32_t range_index;
        SSC_EXPECT(lattice_range_index(
            {receiver_x, receiver_y}, phase, baseline_size, range_index
        ));
        const uint32_t expected_delta_x = (
            phase % baseline_size + baseline_size -
            uint32_t(receiver_x) % baseline_size
        ) % baseline_size;
        const uint32_t expected_delta_y = (
            phase / baseline_size + baseline_size -
            uint32_t(receiver_y) % baseline_size
        ) % baseline_size;
        SSC_EXPECT(range_index ==
            expected_delta_y * baseline_size + expected_delta_x);

        for(uint32_t index = table.ranges[range_index];
            index < table.ranges[range_index + 1u];
            ++index)
        {
            const pixel_reference offset = table.offsets[index];
            SSC_EXPECT(positive_mod(
                receiver_x + offset.x, baseline_size
            ) == phase % baseline_size);
            SSC_EXPECT(positive_mod(
                receiver_y + offset.y, baseline_size
            ) == phase / baseline_size);
        }
    }

    uint32_t ignored_range;
    SSC_EXPECT(!lattice_range_index(
        {0, 0}, baseline_size * baseline_size,
        baseline_size, ignored_range
    ));
    SSC_EXPECT(!lattice_range_index(
        {-1, 0}, 0u, baseline_size, ignored_range
    ));
    pixel_reference ignored_offset;
    SSC_EXPECT(!lattice_offset_at(
        table, baseline_size * baseline_size, 0u, ignored_offset
    ));

    // Near an image edge the same valid discrete range contains both valid
    // neighbors and candidates that must fail the final bounds check.
    const pixel_reference receiver{0, 0};
    const pixel_reference display_size{8, 8};
    uint32_t range_index;
    SSC_EXPECT(lattice_range_index(
        receiver, 0u, baseline_size, range_index
    ));
    bool found_in_bounds = false;
    bool found_out_of_bounds = false;
    const uint32_t candidate_count =
        table.ranges[range_index + 1u] - table.ranges[range_index];
    for(uint32_t local = 0u; local < candidate_count; ++local)
    {
        pixel_reference neighbor;
        if(lattice_neighbor_reference(
            table, baseline_size, receiver, display_size,
            0u, local, neighbor
        ))
        {
            found_in_bounds = true;
            SSC_EXPECT(!(neighbor == receiver));
        }
        else
        {
            found_out_of_bounds = true;
        }
    }
    SSC_EXPECT(found_in_bounds);
    SSC_EXPECT(found_out_of_bounds);
    pixel_reference invalid_neighbor;
    SSC_EXPECT(!lattice_neighbor_reference(
        table, baseline_size, receiver, display_size,
        0u, candidate_count, invalid_neighbor
    ));

    bool rejected_invalid_parameters = false;
    try
    {
        (void)make_lattice_tables_reference(0u, 1.0f, 2.0f);
    }
    catch(const std::invalid_argument&)
    {
        rejected_invalid_parameters = true;
    }
    SSC_EXPECT(rejected_invalid_parameters);
}

void test_v1_sampling_constraints()
{
    const v1_sampling_options_reference defaults;
    SSC_EXPECT(defaults.valid());

    v1_sampling_options_reference boundary = defaults;
    boundary.baseline_size = MAX_SLOTS;
    boundary.spatial_samples = MAX_SLOTS;
    boundary.adaptive_samples = MAX_SLOTS;
    boundary.adaptive_max_probes = MAX_SLOTS;
    SSC_EXPECT(boundary.valid());

    v1_sampling_options_reference disabled = defaults;
    disabled.spatial_samples = 0u;
    disabled.adaptive_samples = 0u;
    disabled.adaptive_max_probes = 0u;
    SSC_EXPECT(disabled.valid());

    v1_sampling_options_reference invalid = defaults;
    invalid.baseline_size = 0u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.baseline_size = MAX_SLOTS + 1u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.spatial_samples = MAX_SLOTS + 1u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.adaptive_samples = invalid.spatial_samples + 1u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.adaptive_max_probes = invalid.adaptive_samples - 1u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.adaptive_max_probes = 65u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_bounces = 0u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_bounces = 64u;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.min_radius = -1.0f;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_radius = invalid.min_radius - 1.0f;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_radius = std::numeric_limits<float>::infinity();
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_radius = 513.0f;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_confidence = 0.999f;
    SSC_EXPECT(!invalid.valid());
    invalid = defaults;
    invalid.max_confidence =
        std::numeric_limits<float>::infinity();
    SSC_EXPECT(!invalid.valid());
}

void test_v1_neighbor_slot_selection()
{
    const pixel_reference receiver{3, 4};
    const pixel_reference neighbor{4, 4};
    const pixel_reference display_size{8, 8};
    std::vector<donor_slot_reference> slots(7u);
    slots[0] = {false, true, true, true, 100.0f};
    slots[1] = {true, false, true, true, 90.0f};
    slots[2] = {true, true, false, true, 80.0f};
    slots[3] = {true, true, true, false, 70.0f};
    slots[4] = {true, true, true, true, 2.0f};
    slots[5] = {true, true, true, true, 3.0f};
    slots[6] = {true, true, true, true, 3.0f};

    const donor_choice_reference best = choose_neighbor_donor(
        receiver, neighbor, display_size, slots
    );
    SSC_EXPECT(best.found());
    SSC_EXPECT(best.slot == 5u);
    SSC_EXPECT(best.compatibility == 3.0f);
    SSC_EXPECT(bit_count(1u << best.slot) == 1u);
    SSC_EXPECT(!choose_neighbor_donor(
        receiver, receiver, display_size, slots
    ).found());
    SSC_EXPECT(!choose_neighbor_donor(
        receiver, {-1, 4}, display_size, slots
    ).found());
    SSC_EXPECT(!choose_neighbor_donor(
        receiver, {8, 4}, display_size, slots
    ).found());

    // Exhaust every O/V/U/compatible mask for four slots. A neighbor yields
    // zero or one donor, and a selected slot always belongs to O&V&U&C.
    constexpr uint32_t domain = 1u << 4u;
    for(uint32_t occupied = 0u; occupied < domain; ++occupied)
    for(uint32_t visible = 0u; visible < domain; ++visible)
    for(uint32_t updated = 0u; updated < domain; ++updated)
    for(uint32_t compatible = 0u; compatible < domain; ++compatible)
    {
        std::vector<donor_slot_reference> candidates(4u);
        for(uint32_t slot = 0u; slot < 4u; ++slot)
        {
            const uint32_t bit = 1u << slot;
            candidates[slot] = {
                (occupied & bit) != 0u,
                (visible & bit) != 0u,
                (updated & bit) != 0u,
                (compatible & bit) != 0u,
                float(slot + 1u)
            };
        }
        const donor_choice_reference choice = choose_neighbor_donor(
            receiver, neighbor, display_size, candidates
        );
        const uint32_t qualifying =
            occupied & visible & updated & compatible;
        const uint32_t selected =
            choice.found() ? 1u << choice.slot : 0u;
        SSC_EXPECT(bit_count(selected) <= 1u);
        SSC_EXPECT((selected & ~qualifying) == 0u);
        SSC_EXPECT(choice.found() == (qualifying != 0u));
        if(choice.found())
        {
            uint32_t expected = 3u;
            while((qualifying & (1u << expected)) == 0u)
                --expected;
            SSC_EXPECT(choice.slot == expected);
        }
    }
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
    float effective_count = 0.0f;
};

resolve_reference resolve_history_weighted(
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
            result.color[channel] +=
                radiance[slot][3] * radiance[slot][channel];
            result.second_moment[channel] +=
                radiance[slot][3] * radiance[slot][channel] *
                    radiance[slot][channel];
        }
        result.effective_count += radiance[slot][3];
    }
    if(result.effective_count > 0.0f)
    {
        const float normalization = 1.0f / result.effective_count;
        for(uint32_t channel = 0u; channel < 3u; ++channel)
        {
            result.color[channel] *= normalization;
            result.second_moment[channel] *= normalization;
        }
    }
    return result;
}

void test_resolve_history_weighted_moments()
{
    constexpr uint32_t slots = 4u;
    uint32_t mask = set_visible(0u, slots, 0u);
    mask = set_visible(mask, slots, 1u);
    std::vector<std::array<float, 4>> radiance(
        slots, {0.0f, 0.0f, 0.0f, 0.0f}
    );

    radiance[0] = {1.0f, 0.0f, 0.0f, 100.0f};
    radiance[1] = {0.0f, 0.0f, 1.0f, 1.0f};
    const resolve_reference result =
        resolve_history_weighted(mask, slots, radiance);
    SSC_EXPECT(result.effective_count == 101.0f);
    SSC_EXPECT(std::abs(result.color[0] - 100.0f / 101.0f) < 1e-7f);
    SSC_EXPECT(std::abs(result.color[1]) < 1e-7f);
    SSC_EXPECT(std::abs(result.color[2] - 1.0f / 101.0f) < 1e-7f);
    SSC_EXPECT(std::abs(
        result.second_moment[0] - 100.0f / 101.0f
    ) < 1e-7f);
    SSC_EXPECT(std::abs(
        result.second_moment[2] - 1.0f / 101.0f
    ) < 1e-7f);

    radiance[1][3] = std::numeric_limits<float>::quiet_NaN();
    const resolve_reference finite =
        resolve_history_weighted(mask, slots, radiance);
    SSC_EXPECT(finite.effective_count == 100.0f);
    SSC_EXPECT(finite.color[0] == 1.0f);
    SSC_EXPECT(finite.color[2] == 0.0f);
}

uint32_t nearest_visible_slot(
    uint32_t mask,
    uint32_t slots,
    const std::vector<float>& depths,
    const std::vector<bool>& environments
){
    const uint32_t visible = visibility(mask, slots);
    uint32_t nearest = MAX_SLOTS;
    uint32_t first_environment = MAX_SLOTS;
    float nearest_depth = std::numeric_limits<float>::infinity();
    for(uint32_t slot = 0u; slot < slots; ++slot)
    {
        if((visible & (1u << slot)) == 0u)
            continue;
        if(environments.at(slot))
        {
            if(first_environment == MAX_SLOTS)
                first_environment = slot;
            continue;
        }
        const float depth = depths.at(slot);
        if(std::isfinite(depth) && depth > 0.0f && depth < nearest_depth)
        {
            nearest_depth = depth;
            nearest = slot;
        }
    }
    return nearest != MAX_SLOTS ? nearest : first_environment;
}

void test_resolve_hit_selection_independent_of_radiance()
{
    constexpr uint32_t slots = 4u;
    uint32_t mask = set_visible(0u, slots, 0u);
    mask = set_visible(mask, slots, 1u);
    mask = set_visible(mask, slots, 2u);
    std::vector<std::array<float, 4>> radiance(
        slots, {0.0f, 0.0f, 0.0f, 0.0f}
    );
    radiance[1] = {0.0f, 1.0f, 0.0f, 3.0f};
    const std::vector<float> depths = {1.0f, 2.0f, 0.0f, 0.0f};
    const std::vector<bool> environments = {false, false, true, false};

    // Slot zero has no radiance, but is still the closest visibility sample.
    SSC_EXPECT(nearest_visible_slot(
        mask, slots, depths, environments
    ) == 0u);
    const resolve_reference resolved =
        resolve_history_weighted(mask, slots, radiance);
    SSC_EXPECT(resolved.effective_count == 3.0f);
    SSC_EXPECT(resolved.color[1] == 1.0f);

    // Equal depths retain the lower slot index deterministically.
    std::vector<float> equal_depths = depths;
    equal_depths[1] = 1.0f;
    SSC_EXPECT(nearest_visible_slot(
        mask, slots, equal_depths, environments
    ) == 0u);

    mask = disable_slot(mask, slots, 0u);
    mask = disable_slot(mask, slots, 1u);
    SSC_EXPECT(nearest_visible_slot(
        mask, slots, depths, environments
    ) == 2u);
}

float dodgson_weight(float distance, float r)
{
    const float x = std::abs(distance);
    const float x2 = x * x;
    if(x <= 0.5f)
        return -2.0f * r * x2 + 0.5f * (r + 1.0f);
    if(x < 1.5f)
        return r * x2 - (2.0f * r + 0.5f) * x +
            0.75f * (r + 1.0f);
    return 0.0f;
}

float dodgson_resample_1d(
    const std::vector<float>& samples,
    float coordinate,
    float r
){
    const int center = int(std::floor(coordinate + 0.5f));
    const float phase = coordinate - float(center);
    float result = 0.0f;
    for(int offset = -1; offset <= 1; ++offset)
    {
        result += dodgson_weight(phase - float(offset), r) *
            samples.at(size_t(center + offset));
    }
    return result;
}

std::array<float, 2> target_moment_filter(
    const std::vector<std::array<float, 2>>& moments,
    const std::vector<bool>& valid,
    uint32_t width,
    uint32_t height,
    uint32_t x,
    uint32_t y,
    float sharpness
){
    std::array<float, 2> result{};
    float weight_sum = 0.0f;
    for(int oy = -1; oy <= 1; ++oy)
    for(int ox = -1; ox <= 1; ++ox)
    {
        const int sx = int(x) + ox;
        const int sy = int(y) + oy;
        if(sx < 0 || sy < 0 || sx >= int(width) || sy >= int(height))
            continue;
        const size_t index = size_t(sy) * width + size_t(sx);
        if(!valid.at(index))
            continue;
        const float weight = ox == 0 && oy == 0 ?
            1.0f : 1.0f - sharpness;
        result[0] += weight * moments[index][0];
        result[1] += weight * moments[index][1];
        weight_sum += weight;
    }
    if(weight_sum > 0.0f)
    {
        result[0] /= weight_sum;
        result[1] /= weight_sum;
    }
    return result;
}

void test_stereo_moment_filter_reference()
{
    std::vector<std::array<float, 2>> moments(
        9u, {1.0f, 1.0f}
    );
    moments[4] = {0.0f, 0.0f};
    const std::vector<bool> valid(9u, true);
    const std::array<float, 2> smooth =
        target_moment_filter(moments, valid, 3u, 3u, 1u, 1u, 0.0f);
    SSC_EXPECT(std::abs(smooth[0] - 8.0f / 9.0f) < 1e-7f);
    SSC_EXPECT(std::abs(smooth[1] - 8.0f / 9.0f) < 1e-7f);
    SSC_EXPECT(std::abs(
        smooth[1] - smooth[0] * smooth[0] - 8.0f / 81.0f
    ) < 1e-7f);

    const std::array<float, 2> sharp =
        target_moment_filter(moments, valid, 3u, 3u, 1u, 1u, 1.0f);
    SSC_EXPECT(sharp[0] == 0.0f && sharp[1] == 0.0f);

    const std::vector<std::array<float, 2>> corner_moments = {
        {0.0f, 0.0f}, {1.0f, 1.0f},
        {1.0f, 1.0f}, {1.0f, 1.0f}
    };
    const std::vector<bool> corner_valid(4u, true);
    const std::array<float, 2> corner = target_moment_filter(
        corner_moments, corner_valid, 2u, 2u, 0u, 0u, 0.0f
    );
    SSC_EXPECT(std::abs(corner[0] - 0.75f) < 1e-7f);

    SSC_EXPECT(std::abs(dodgson_weight(-1.0f, 0.0f) - 0.25f) < 1e-7f);
    SSC_EXPECT(std::abs(dodgson_weight(0.0f, 0.0f) - 0.5f) < 1e-7f);
    SSC_EXPECT(std::abs(dodgson_weight(1.0f, 0.0f) - 0.25f) < 1e-7f);
    SSC_EXPECT(dodgson_weight(-1.0f, 1.0f) == 0.0f);
    SSC_EXPECT(dodgson_weight(0.0f, 1.0f) == 1.0f);
    SSC_EXPECT(dodgson_weight(1.0f, 1.0f) == 0.0f);

    const std::vector<float> fixed_samples = {
        2.0f, 5.0f, 13.0f, 29.0f, 31.0f
    };
    SSC_EXPECT(std::abs(
        dodgson_resample_1d(fixed_samples, 2.25f, 0.0f) - 18.0f
    ) < 1e-7f);
    SSC_EXPECT(std::abs(
        dodgson_resample_1d(fixed_samples, 2.25f, 1.0f) - 16.5f
    ) < 1e-7f);

    const float target_mean = 0.5f;
    const float target_second = 0.5f;
    const float source_mean = 1.0f;
    const float source_second = 1.0f;
    const float variance = target_second - target_mean * target_mean;
    const float denominator = source_second + target_second -
        2.0f * source_mean * target_mean;
    const float beta = 1.0f - variance / denominator;
    SSC_EXPECT(std::abs(beta - 0.5f) < 1e-7f);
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
        test_v1_scheduler_contract();
        test_v1_new_visible_state_machine();
        test_v1_lattice_tables();
        test_v1_sampling_constraints();
        test_v1_neighbor_slot_selection();
        test_resolve_history_weighted_moments();
        test_resolve_hit_selection_independent_of_radiance();
        test_stereo_moment_filter_reference();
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
