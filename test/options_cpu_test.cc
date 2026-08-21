#define SDL_MAIN_HANDLED
#include "distribution_strategy.hh"
#include "light.hh"
#include "options.hh"

#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

bool require(bool condition, const char* message)
{
    if(condition) return true;
    std::cerr << message << '\n';
    return false;
}

bool parse_cli(
    std::initializer_list<const char*> args,
    tr::options& opt,
    std::string* error = nullptr
){
    std::vector<std::string> storage{"tauray"};
    storage.insert(storage.end(), args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(storage.size() + 1);
    for(std::string& value: storage)
        argv.push_back(value.data());
    argv.push_back(nullptr);

    try
    {
        tr::parse_command_line_options(argv.data(), opt);
        return true;
    }
    catch(const tr::option_parse_error& e)
    {
        if(error) *error = e.what();
        return false;
    }
}

}

int main()
{
    tr::options rr_zero;
    if(!require(
        parse_cli({"--russian-roulette=0", "scene.gltf"}, rr_zero) &&
            rr_zero.russian_roulette == 0.0f,
        "explicitly disabling Russian roulette must be accepted"
    )) return 1;

    tr::options invalid;
    if(!require(
        !parse_cli({"--russian-roulette=1", "scene.gltf"}, invalid),
        "Russian roulette values in (0, 1] must be rejected"
    )) return 1;
    if(!require(
        !parse_cli({"--film-radius=nan", "scene.gltf"}, invalid) &&
        !parse_cli({"--film-radius=inf", "scene.gltf"}, invalid),
        "non-finite bounded floating-point options must be rejected"
    )) return 1;
    if(!require(
        !parse_cli({"--max-ray-depth=", "scene.gltf"}, invalid) &&
        !parse_cli({"--validation=", "scene.gltf"}, invalid),
        "empty integer and boolean values must be rejected"
    )) return 1;
    if(!require(
        !parse_cli(
            {"--max-ray-depth=999999999999999999999", "scene.gltf"},
            invalid
        ),
        "overflowing integer option values must be rejected"
    )) return 1;
    if(!require(
        !parse_cli({"--width=0", "scene.gltf"}, invalid) &&
        !parse_cli({"--height=0", "scene.gltf"}, invalid),
        "zero-sized viewports must be rejected"
    )) return 1;

    tr::options deep_path;
    if(!require(
        parse_cli({
            "--renderer=path-tracer", "--max-ray-depth=65", "scene.gltf"
        }, deep_path) && deep_path.max_ray_depth == 65,
        "ordinary path tracing must accept depths above the ReSTIR limit"
    )) return 1;

    tr::options named_restir;
    if(!require(
        parse_cli({
            "--restir.shift-mapping-type=hybrid-shift",
            "--restir.max-confidence=32767",
            "--restir.passes=1",
            "scene.gltf"
        }, named_restir) &&
        named_restir.restir.shift_mapping_type ==
            tr::restir_stage::HYBRID_SHIFT &&
        named_restir.restir.max_confidence == 32767.0f &&
        named_restir.restir.passes == 1,
        "named ReSTIR structured options have incorrect values"
    )) return 1;
    if(!require(
        !parse_cli({"--restir.max-confidence=0", "scene.gltf"}, invalid) &&
        !parse_cli({"--restir.max-confidence=inf", "scene.gltf"}, invalid) &&
        !parse_cli({"--restir.passes=0", "scene.gltf"}, invalid),
        "ReSTIR structured bounds must be enforced"
    )) return 1;

    tr::options workload_options;
    workload_options.workload = {0.25, 0.75};
    std::ostringstream workload_dump;
    std::streambuf* previous_stdout = std::cout.rdbuf(workload_dump.rdbuf());
    tr::print_options(workload_options, false);
    std::cout.rdbuf(previous_stdout);
    tr::options workload_roundtrip;
    if(!require(
        tr::parse_command(workload_dump.str().c_str(), workload_roundtrip) &&
        workload_roundtrip.workload.size() == 2 &&
        workload_roundtrip.workload[0] == 0.25 &&
        workload_roundtrip.workload[1] == 0.75,
        "fractional workload weights must survive config roundtrip"
    )) return 1;

    if(!require(
        tr::calculate_shuffled_strips_b(tr::uvec2(1, 1)) == 0 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(255, 1)) == 0 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(256, 1)) == 1 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(512, 1)) == 2,
        "shuffled-strips exponent is incorrect at power-of-two boundaries"
    )) return 1;

    tr::distribution_params first = tr::get_device_distribution_params(
        tr::uvec2(3, 1), tr::DISTRIBUTION_SHUFFLED_STRIPS,
        0.0, 0.5, 0, 2, true
    );
    tr::distribution_params second = tr::get_device_distribution_params(
        tr::uvec2(3, 1), tr::DISTRIBUTION_SHUFFLED_STRIPS,
        0.5, 0.5, 1, 2, false
    );
    if(!require(
        first.index == 0 && first.count == 2 &&
        second.index == 2 && second.count == 1,
        "shuffled strips must partition a small image exactly"
    )) return 1;

    tr::distribution_params empty = tr::get_device_distribution_params(
        tr::uvec2(1, 1), tr::DISTRIBUTION_SCANLINE,
        0.0, 0.0, 2, 3, false
    );
    if(!require(
        tr::get_distribution_render_size(empty) == tr::uvec2(1, 0) &&
        tr::get_distribution_target_size(empty) == tr::uvec2(1, 1),
        "empty partitions need no rays but must retain a valid backing extent"
    )) return 1;

    bool rejected_negative = false;
    bool rejected_nonfinite = false;
    try { tr::point_light light(tr::vec3(1.0f), -1.0f); }
    catch(const std::invalid_argument&) { rejected_negative = true; }
    try
    {
        tr::point_light light(
            tr::vec3(1.0f), std::numeric_limits<float>::infinity()
        );
    }
    catch(const std::invalid_argument&) { rejected_nonfinite = true; }
    tr::point_light delta_light(tr::vec3(1.0f), 0.0f);
    if(!require(
        rejected_negative && rejected_nonfinite &&
        delta_light.get_radius() == 0.0f,
        "point-light radii must reject invalid values and allow delta lights"
    )) return 1;

    return 0;
}
