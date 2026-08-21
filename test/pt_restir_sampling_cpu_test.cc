#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace
{

constexpr float INV_UINT32_HALF_OPEN = 2.3283062977608182e-10f;
constexpr float FLOAT_EPSILON = 1.1920928955078125e-7f;

bool require(bool condition, const char* message)
{
    if(condition) return true;
    std::cerr << message << '\n';
    return false;
}

bool close(float a, float b, float tolerance = 1e-6f)
{
    return std::abs(a - b) <= tolerance * std::max({1.0f, std::abs(a), std::abs(b)});
}

bool matching_ior(float inside, float outside)
{
    const float scale = std::max({std::abs(inside), std::abs(outside), 1.0f});
    return std::abs(inside - outside) <= FLOAT_EPSILON * scale;
}

struct reservoir
{
    float sum_weight = 0.0f;
    float confidence = 0.0f;
    float target = 0.0f;
};

bool update_reservoir(
    float random, reservoir& r, float target, float weight, float confidence
){
    auto sanitize = [](float value)
    {
        return std::isfinite(value) && value >= 0.0f ? value : 0.0f;
    };
    random = std::clamp(
        std::isfinite(random) ? random : 0.0f, 0.0f, 1.0f
    );
    r.sum_weight = sanitize(r.sum_weight);
    r.confidence = sanitize(r.confidence);
    target = sanitize(target);
    weight = sanitize(weight);
    confidence = sanitize(confidence);

    const float old_sum = r.sum_weight;
    const float new_sum = old_sum + weight;
    bool select = false;
    if(std::isinf(new_sum))
    {
        const float scale = std::max(old_sum, weight);
        const float normalized_old = old_sum / scale;
        const float normalized_weight = weight / scale;
        select = random * (normalized_old + normalized_weight) <
            normalized_weight;
        r.sum_weight = std::numeric_limits<float>::max();
    }
    else
    {
        r.sum_weight = new_sum;
        select = random * r.sum_weight < weight;
    }
    r.confidence = std::min(
        r.confidence + confidence, std::numeric_limits<float>::max()
    );
    if(select) r.target = target;
    return select;
}

float point_light_sphere_hit(
    float center_distance, float direction_sign, float radius, bool outside
){
    const float b = center_distance * direction_sign;
    const float root = std::sqrt(std::max(
        b * b - center_distance * center_distance + radius * radius,
        0.0f
    ));
    return outside ? -b - root : -b + root;
}

uint32_t sobol_set_bits(
    uint32_t index, const std::array<uint32_t, 32>& directions
){
    uint32_t value = 0;
    while(index != 0)
    {
        unsigned bit = 0;
        uint32_t probe = index;
        while((probe & 1u) == 0u)
        {
            ++bit;
            probe >>= 1u;
        }
        value ^= directions[bit];
        index &= index - 1u;
    }
    return value;
}

}

int main()
{
    const float rng_zero = float(uint32_t(0)) * INV_UINT32_HALF_OPEN;
    const float rng_max = float(std::numeric_limits<uint32_t>::max()) *
        INV_UINT32_HALF_OPEN;
    if(!require(
        rng_zero == 0.0f && rng_max >= 0.0f && rng_max < 1.0f,
        "integer RNG conversion must remain in the half-open interval [0,1)"
    )) return 1;

    std::array<uint32_t, 32> directions{};
    directions[0] = 0x80000000u;
    directions[5] = 0x04000000u;
    directions[31] = 0x13579bdfu;
    if(!require(
        sobol_set_bits(0x80000021u, directions) ==
            (directions[31] ^ directions[5] ^ directions[0]),
        "Sobol traversal must include dimension bit 31 and all sparse set bits"
    )) return 1;

    if(!require(
        matching_ior(1.0f, 1.0f) &&
        matching_ior(1.5f, std::nextafter(1.5f, 2.0f)) &&
        !matching_ior(1.0f, 1.001f),
        "equal-IOR shortcut must be limited to float-scale equivalence"
    )) return 1;
    const float transmissive_probability = 0.75f;
    const float equal_ior_throughput = 0.8f / transmissive_probability;
    if(!require(
        equal_ior_throughput > 0.0f && std::isfinite(equal_ior_throughput),
        "equal-IOR delta transmission must have finite positive throughput"
    )) return 1;

    // Normal incidence through a non-matching smooth dielectric has
    // cos_d=1, cos_o=-1 and eta=2/3. The absolute-product fix is what keeps
    // this continuous transmission density positive.
    const float eta = 1.0f / 1.5f;
    const float cos_d = 1.0f;
    const float cos_o = -1.0f;
    const float cos_v = 1.0f;
    const float masking = 1.0f;
    const float distribution = 1.0f;
    const float denominator = eta * cos_d + cos_o;
    const float transmission_pdf =
        std::abs(cos_d * cos_o) * masking * distribution /
        (denominator * denominator * std::abs(cos_v)) * 0.75f;
    if(!require(
        transmission_pdf > 0.0f && std::isfinite(transmission_pdf),
        "smooth non-matching transmission PDF must be finite and positive"
    )) return 1;

    const float large = std::numeric_limits<float>::max() * 0.75f;
    reservoir selected{large, large, 0.0f};
    if(!require(
        update_reservoir(0.25f, selected, 3.0f, large, large) &&
        selected.sum_weight == std::numeric_limits<float>::max() &&
        selected.confidence == std::numeric_limits<float>::max() &&
        selected.target == 3.0f,
        "reservoir overflow path must saturate and preserve selection ratios"
    )) return 1;
    reservoir rejected{large, 0.0f, 7.0f};
    if(!require(
        !update_reservoir(0.75f, rejected, 9.0f, large, 1.0f) &&
        rejected.sum_weight == std::numeric_limits<float>::max() &&
        rejected.target == 7.0f,
        "reservoir overflow path selected an incorrect candidate"
    )) return 1;
    reservoir poisoned{
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(), 5.0f
    };
    update_reservoir(
        std::numeric_limits<float>::quiet_NaN(), poisoned,
        std::numeric_limits<float>::infinity(), -1.0f, -2.0f
    );
    if(!require(
        poisoned.sum_weight == 0.0f && poisoned.confidence == 0.0f &&
        std::isfinite(poisoned.sum_weight),
        "untrusted reservoir inputs must not poison stored state"
    )) return 1;

    const float outside_hit = point_light_sphere_hit(2.0f, -1.0f, 1.0f, true);
    const float inside_hit = point_light_sphere_hit(0.5f, 1.0f, 1.0f, false);
    if(!require(
        close(outside_hit, 1.0f) && close(inside_hit, 0.5f) &&
        outside_hit > 0.0f && inside_hit > 0.0f,
        "point-light sphere roots must select front entry outside and exit inside"
    )) return 1;

    const float radius_ratio = 1e-12f;
    const float root = std::sqrt(1.0f - radius_ratio);
    const float stable_one_minus_cutoff = radius_ratio / (1.0f + root);
    const float naive_one_minus_cutoff = 1.0f - root;
    if(!require(
        stable_one_minus_cutoff > 0.0f &&
        stable_one_minus_cutoff >= naive_one_minus_cutoff,
        "small apparent point lights need the cancellation-resistant cone form"
    )) return 1;

    return 0;
}
