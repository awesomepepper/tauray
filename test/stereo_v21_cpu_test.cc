#define SDL_MAIN_HANDLED
#include "camera.hh"
#include "stereo_restir_v21_math.hh"

#include <cmath>
#include <iostream>
#include <optional>
#include <string>

namespace
{

int failures = 0;

void check(bool condition, const std::string& message)
{
    if(condition) return;
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

bool close(float a, float b, float epsilon = 1e-5f)
{
    return std::abs(a-b) <= epsilon;
}

bool close(tr::vec2 a, tr::vec2 b, float epsilon = 1e-5f)
{
    return tr::all(tr::lessThanEqual(tr::abs(a-b), tr::vec2(epsilon)));
}

bool close(tr::vec3 a, tr::vec3 b, float epsilon = 1e-5f)
{
    return tr::all(tr::lessThanEqual(tr::abs(a-b), tr::vec3(epsilon)));
}

tr::mat4 eye_view_projection(float eye_x, float distance)
{
    constexpr float vfov = 60.0f;
    constexpr float aspect = 16.0f/9.0f;
    tr::camera cam;
    cam.perspective(vfov, aspect, 0.05f, 100.0f);
    float tan_half_horizontal =
        std::tan(tr::radians(vfov) * 0.5f) * aspect;
    cam.set_pan(tr::vec2(tr::stereo_reuse::off_axis_pan(
        eye_x, tan_half_horizontal, distance
    ), 0));
    tr::transformable transform;
    transform.set_position(tr::vec3(eye_x, 0, 0));
    return cam.get_view_projection(transform);
}

float projected_x(float eye_x, float distance, float depth)
{
    const tr::uvec2 extent(1920, 1080);
    return tr::stereo_reuse::project_world(
        eye_view_projection(eye_x, distance),
        tr::vec3(0, 0, -depth),
        extent
    ).pixel.x;
}

void test_convergence_and_disparity()
{
    constexpr float half_ipd = 0.032f;
    constexpr float convergence = 3.0f;

    float at_d = projected_x(-half_ipd, convergence, convergence) -
        projected_x(half_ipd, convergence, convergence);
    float near = projected_x(-half_ipd, convergence, 1.5f) -
        projected_x(half_ipd, convergence, 1.5f);
    float far = projected_x(-half_ipd, convergence, 6.0f) -
        projected_x(half_ipd, convergence, 6.0f);
    check(close(at_d, 0, 2e-4f), "Z=D must have zero disparity");
    check(near > 0, "Z<D disparity must have the crossed (positive) sign");
    check(far < 0, "Z>D disparity must have the uncrossed (negative) sign");

    float infinite_near = projected_x(-half_ipd, INFINITY, 1.5f) -
        projected_x(half_ipd, INFINITY, 1.5f);
    float infinite_far = projected_x(-half_ipd, INFINITY, 6.0f) -
        projected_x(half_ipd, INFINITY, 6.0f);
    check(infinite_near > 0 && infinite_far > 0,
        "infinite D must produce ordinary parallel-camera disparity");
    check(infinite_near > infinite_far,
        "parallel-camera disparity must decrease with depth");
    check(close(tr::stereo_reuse::off_axis_pan(
        half_ipd, 1.0f, INFINITY), 0), "infinite D pan must be zero");
}

void test_full_matrix_round_trip()
{
    const tr::uvec2 extent(1280, 720);
    tr::camera cam;
    cam.perspective(57.0f, extent.x/float(extent.y), 0.07f, 70.0f);
    cam.set_pan(tr::vec2(0.013f, -0.007f));
    tr::transformable transform;
    transform.set_position(tr::vec3(0.12f, -0.08f, 0.25f));
    transform.set_orientation(
        tr::angleAxis(tr::radians(7.0f), tr::normalize(tr::vec3(0.2f, 1, 0.1f)))
    );

    tr::mat4 projection = cam.get_projection_matrix();
    tr::mat4 view_inverse = transform.get_global_transform();
    tr::mat4 view = tr::inverse(view_inverse);
    tr::vec3 original = tr::vec3(view_inverse * tr::vec4(0.3f, -0.2f, -4.5f, 1));
    auto projected = tr::stereo_reuse::project_world(
        projection * view, original, extent
    );
    tr::vec3 reconstructed = tr::stereo_reuse::unproject_depth(
        view_inverse, tr::inverse(projection), projected.pixel,
        projected.depth, extent
    );
    check(projected.clip_w > 0, "round-trip point must be in front of camera");
    check(close(reconstructed, original, 2e-4f),
        "full view_inverse * projection_inverse round trip failed");

    // Infinite perspective is still exactly reconstructible for finite points.
    cam.perspective(57.0f, extent.x/float(extent.y), 0.07f, INFINITY);
    projection = cam.get_projection_matrix();
    projected = tr::stereo_reuse::project_world(projection * view, original, extent);
    reconstructed = tr::stereo_reuse::unproject_depth(
        view_inverse, tr::inverse(projection), projected.pixel,
        projected.depth, extent
    );
    check(close(reconstructed, original, 3e-4f),
        "infinite-far matrix round trip failed");
}

void test_taa_jitter_pan_separation()
{
    tr::camera cam;
    cam.perspective(60, 1.5f, 0.1f, 50);
    const tr::vec2 static_pan(0.021f, -0.014f);
    const tr::vec2 first_jitter(0.001f, -0.002f);
    const tr::vec2 second_jitter(-0.003f, 0.004f);
    cam.set_pan(static_pan);
    cam.set_jitter({first_jitter, second_jitter});
    tr::transformable transform;

    // This is the exact matrix-camera ABI written by camera::write_uniform_buffer.
    struct alignas(16) camera_data
    {
        tr::pmat4 view, view_inverse, view_proj, proj_inverse;
        tr::pvec4 origin, dof_params, projection_info, pan;
    } data{};
    cam.write_uniform_buffer(transform, &data);
    tr::vec2 pan_xy(data.pan.x, data.pan.y);
    tr::vec2 pan_zw(data.pan.z, data.pan.w);
    check(close(pan_zw, first_jitter), "pan.zw must contain only TAA jitter");
    check(close(pan_xy-pan_zw, static_pan),
        "subtracting pan.zw must preserve static off-axis recentering");

    cam.step_jitter();
    cam.write_uniform_buffer(transform, &data);
    pan_xy = tr::vec2(data.pan.x, data.pan.y);
    pan_zw = tr::vec2(data.pan.z, data.pan.w);
    check(close(pan_zw, second_jitter), "camera-local jitter step was not used");
    check(close(pan_xy-pan_zw, static_pan),
        "static recentering changed across TAA jitter steps");
}

void test_candidate_order_bounds_and_surface_gate()
{
    using namespace tr;
    using namespace tr::stereo_reuse;

    auto candidates = correspondence_candidates(vec2(10.49f, 20.51f));
    check(candidates[0] == ivec2(9, 20) && candidates[1] == ivec2(10, 20) &&
          candidates[2] == ivec2(9, 21) && candidates[3] == ivec2(10, 21),
        "2x2 query order/base does not match floor(pixel - 0.5)");
    auto next = correspondence_candidates(vec2(10.50f, 20.50f));
    check(next[0] == ivec2(10, 20),
        "2x2 base must advance continuously at the half-pixel boundary");
    check(!in_bounds(ivec2(-1, 0), uvec2(8)) &&
          !in_bounds(ivec2(8, 7), uvec2(8)) &&
          in_bounds(ivec2(7, 7), uvec2(8)),
        "out-of-range candidates must be rejected without clamping");

    surface_point target{uvec2(17, 3), vec3(1, 2, 3), vec3(0, 0, 1), 0.4f};
    surface_point valid = target;
    valid.world_position.x += 1.49f;
    check(std::isfinite(correspondence_error(target, valid, 1.0f)),
        "valid surface candidate was rejected");

    surface_point wrong_key = target;
    wrong_key.key.y++;
    check(!std::isfinite(correspondence_error(target, wrong_key, 1.0f)),
        "surface key mismatch was accepted");
    surface_point wrong_normal = target;
    wrong_normal.geometric_normal = normalize(vec3(0.32f, 0, 0.94f));
    check(!std::isfinite(correspondence_error(target, wrong_normal, 1.0f)),
        "normal dot below 0.95 was accepted");
    surface_point wrong_roughness = target;
    wrong_roughness.roughness += 0.1001f;
    check(!std::isfinite(correspondence_error(target, wrong_roughness, 1.0f)),
        "roughness difference above 0.10 was accepted");
    surface_point too_far = target;
    too_far.world_position.x += 1.5001f;
    check(!std::isfinite(correspondence_error(target, too_far, 1.0f)),
        "position difference above 1.5 footprints was accepted");
    surface_point invalid_numeric = target;
    invalid_numeric.roughness = std::numeric_limits<float>::quiet_NaN();
    check(!std::isfinite(correspondence_error(target, invalid_numeric, 1.0f)),
        "non-finite surface data was accepted");
    invalid_numeric = target;
    invalid_numeric.geometric_normal = vec3(0);
    check(!std::isfinite(correspondence_error(target, invalid_numeric, 1.0f)),
        "degenerate geometric normal was accepted");
    check(!std::isfinite(correspondence_error(
        target, target, std::numeric_limits<float>::quiet_NaN()
    )), "non-finite target footprint was accepted");

    int fetched = 0;
    auto edge_best = select_correspondence(
        vec2(0.25f, 0.25f), uvec2(2), target, 1.0f,
        [&](ivec2) -> std::optional<surface_point> {
            ++fetched;
            return target;
        }
    );
    check(edge_best && *edge_best == ivec2(0, 0),
        "edge query did not retain its only in-bounds candidate");
    check(fetched == 1,
        "out-of-bounds candidates were fetched instead of rejected");

    fetched = 0;
    auto tied_best = select_correspondence(
        vec2(1.5f, 1.5f), uvec2(4), target, 1.0f,
        [&](ivec2) -> std::optional<surface_point> {
            ++fetched;
            return target;
        }
    );
    check(tied_best && *tied_best == ivec2(1, 1) && fetched == 4,
        "equal-score tie must choose the first candidate in fixed 2x2 order");
}

void test_effective_sample_count()
{
    using tr::stereo_reuse::effective_source_confidence;
    check(close(effective_source_confidence(8, 3), 3),
        "MsEff must retain a smaller source confidence");
    check(close(effective_source_confidence(3, 8), 3),
        "MsEff must be capped by target confidence");
    check(close(3 + effective_source_confidence(3, 8), 6),
        "Msum must equal Mt + MsEff");
}

}

int main()
{
    test_convergence_and_disparity();
    test_full_matrix_round_trip();
    test_taa_jitter_pan_separation();
    test_candidate_order_bounds_and_surface_gate();
    test_effective_sample_count();
    if(failures != 0)
    {
        std::cerr << failures << " Stereo ReSTIR v2.1 CPU checks failed\n";
        return 1;
    }
    std::cout << "Stereo ReSTIR v2.1 CPU checks passed\n";
    return 0;
}
