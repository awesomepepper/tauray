#define SDL_MAIN_HANDLED
#include "distribution_strategy.hh"
#include "light.hh"
#include "options.hh"

#include <iostream>
#include <initializer_list>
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

bool oidn_rejected(const tr::options& opt, const char* expected)
{
    try
    {
        tr::validate_oidn_options(opt);
    }
    catch(const std::runtime_error& error)
    {
        return std::string(error.what()).find(expected) != std::string::npos;
    }
    return false;
}

bool mrwskp_rejected(const tr::options& opt, const char* expected)
{
    try
    {
        tr::validate_mrwskp_options(opt);
    }
    catch(const std::runtime_error& error)
    {
        return std::string(error.what()).find(expected) != std::string::npos;
    }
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
    tr::options config_options;
    if(!require(
        tr::parse_command(
            "renderer stereo-restir-v2.1\n"
            "stereo-restir-v21.stereo-reuse off\n"
            "stereo-restir-v21.stats-output \"results/stereo stats.jsonl\"\n"
            "stereo-restir-v21.status-output \"results/status masks\"\n",
            config_options
        ),
        "failed to parse Stereo ReSTIR v2.1 config options"
    )) return 1;

    const auto* renderer =
        std::get_if<tr::options::basic_pipeline_type>(&config_options.renderer);
    if(!require(
        renderer && *renderer == tr::options::STEREO_RESTIR_V21,
        "stereo-restir-v2.1 did not select the v2.1 renderer enum"
    )) return 1;
    if(!require(
        !config_options.stereo_restir_v21.stereo_reuse,
        "stereo reuse toggle was not parsed"
    )) return 1;
    if(!require(
        config_options.stereo_restir_v21.stats_output ==
            "results/stereo stats.jsonl",
        "structured string option was not parsed"
    )) return 1;
    if(!require(
        config_options.stereo_restir_v21.status_output ==
            "results/status masks",
        "status output option was not parsed"
    )) return 1;

    tr::options positional_options;
    if(!require(
        tr::parse_command(
            "stereo-restir-v21 on,results/positional.jsonl,results/status\n",
            positional_options
        ),
        "failed to parse positional structured string option"
    )) return 1;
    if(!require(
        positional_options.stereo_restir_v21.stereo_reuse &&
        positional_options.stereo_restir_v21.stats_output ==
            "results/positional.jsonl" &&
        positional_options.stereo_restir_v21.status_output ==
            "results/status",
        "positional structured members have incorrect values"
    )) return 1;

    char program[] = "tauray";
    char renderer_arg[] = "--renderer=stereo-restir-v2.1";
    char stats_arg[] =
        "--stereo-restir-v21.stats-output=results/command line.jsonl";
    char status_arg[] =
        "--stereo-restir-v21.status-output=results/command-status";
    char scene[] = "scene.gltf";
    char* argv[] = {
        program, renderer_arg, stats_arg, status_arg, scene, nullptr
    };
    tr::options command_line_options;
    try
    {
        tr::parse_command_line_options(argv, command_line_options);
    }
    catch(const tr::option_parse_error& error)
    {
        std::cerr << "failed to parse command-line structured string: "
                  << error.what() << '\n';
        return 1;
    }
    if(!require(
        command_line_options.stereo_restir_v21.stats_output ==
            "results/command line.jsonl",
        "command-line structured string has incorrect value"
    )) return 1;
    if(!require(
        command_line_options.stereo_restir_v21.status_output ==
            "results/command-status",
        "command-line status output has incorrect value"
    )) return 1;

    tr::options rr_zero_options;
    if(!require(
        parse_cli({"--russian-roulette=0", "scene.gltf"}, rr_zero_options) &&
            rr_zero_options.russian_roulette == 0.0f,
        "explicitly disabling Russian roulette must be accepted"
    )) return 1;

    tr::options invalid_options;
    if(!require(
        !parse_cli({"--russian-roulette=1", "scene.gltf"}, invalid_options),
        "Russian roulette values in (0, 1] must be rejected"
    )) return 1;
    if(!require(
        !parse_cli({"--film-radius=nan", "scene.gltf"}, invalid_options),
        "NaN must be rejected for bounded floating-point options"
    )) return 1;
    if(!require(
        !parse_cli({"--max-ray-depth=", "scene.gltf"}, invalid_options),
        "empty integer option values must be rejected"
    )) return 1;
    if(!require(
        !parse_cli(
            {"--max-ray-depth=999999999999999999999", "scene.gltf"},
            invalid_options
        ),
        "overflowing integer option values must be rejected"
    )) return 1;

    tr::options deep_path_options;
    if(!require(
        parse_cli({
            "--renderer=path-tracer", "--max-ray-depth=65", "scene.gltf"
        }, deep_path_options) && deep_path_options.max_ray_depth == 65,
        "ordinary path tracing must accept ray depths above the ReSTIR limit"
    )) return 1;
    if(!require(
        !parse_cli({"--width=0", "scene.gltf"}, invalid_options) &&
        !parse_cli({"--height=0", "scene.gltf"}, invalid_options),
        "zero-sized viewports must be rejected"
    )) return 1;
    if(!require(
        !parse_cli({"--validation=", "scene.gltf"}, invalid_options),
        "empty boolean option values must be rejected"
    )) return 1;

    tr::options default_svgf_options;
    if(!require(
        default_svgf_options.svgf.atrous_kernel_radius == 2,
        "SVGF A-Trous kernel radius must default to two"
    )) return 1;
    tr::options configured_svgf_options;
    if(!require(
        parse_cli({
            "--svgf.atrous-kernel-radius=16", "scene.gltf"
        }, configured_svgf_options) &&
            configured_svgf_options.svgf.atrous_kernel_radius == 16 &&
        !parse_cli({
            "--svgf.atrous-kernel-radius=17", "scene.gltf"
        }, invalid_options),
        "SVGF A-Trous kernel radius must remain configurable in [1, 16]"
    )) return 1;

    tr::options positional_restir_options;
    if(!require(
        parse_cli({
            "--restir=16,on,off,,,1,2,off,1,on,hybrid-shift",
            "scene.gltf"
        }, positional_restir_options) &&
        positional_restir_options.restir.demodulated_output ==
            tr::options::restir_demodulated_output_mode::OFF &&
        positional_restir_options.restir.shift_mapping_type ==
            tr::restir_stage::HYBRID_SHIFT,
        "positional structured enum values must parse before later members"
    )) return 1;

    tr::options workload_options;
    workload_options.workload = {0.25, 0.75};
    std::ostringstream workload_dump;
    std::streambuf* previous_stdout = std::cout.rdbuf(workload_dump.rdbuf());
    tr::print_options(workload_options, false);
    std::cout.rdbuf(previous_stdout);
    const std::string workload_config = workload_dump.str();
    tr::options workload_roundtrip;
    if(!require(
        tr::parse_command(workload_config.c_str(), workload_roundtrip) &&
        workload_roundtrip.workload.size() == 2 &&
        workload_roundtrip.workload[0] == 0.25 &&
        workload_roundtrip.workload[1] == 0.75,
        "fractional workload weights must survive config print/parse roundtrip"
    )) return 1;

    if(!require(
        tr::calculate_shuffled_strips_b(tr::uvec2(1, 1)) == 0 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(255, 1)) == 0 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(256, 1)) == 1 &&
        tr::calculate_shuffled_strips_b(tr::uvec2(512, 1)) == 2,
        "shuffled-strips region exponent is incorrect at power-of-two boundaries"
    )) return 1;

    tr::distribution_params shuffled_first =
        tr::get_device_distribution_params(
            tr::uvec2(3, 1), tr::DISTRIBUTION_SHUFFLED_STRIPS,
            0.0, 0.5, 0, 2, true
        );
    tr::distribution_params shuffled_second =
        tr::get_device_distribution_params(
            tr::uvec2(3, 1), tr::DISTRIBUTION_SHUFFLED_STRIPS,
            0.5, 0.5, 1, 2, false
        );
    if(!require(
        shuffled_first.index == 0 && shuffled_first.count == 2 &&
        shuffled_second.index == 2 && shuffled_second.count == 1,
        "shuffled-strips did not partition a small image exactly"
    )) return 1;

    tr::distribution_params empty_scanline =
        tr::get_device_distribution_params(
            tr::uvec2(1, 1), tr::DISTRIBUTION_SCANLINE,
            0.0, 0.0, 2, 3, false
        );
    tr::uvec2 empty_render_size =
        tr::get_distribution_render_size(empty_scanline);
    tr::uvec2 empty_target_size =
        tr::get_distribution_target_size(empty_scanline);
    if(!require(
        empty_render_size.x == 1 && empty_render_size.y == 0 &&
        empty_target_size.x == 1 && empty_target_size.y == 1,
        "empty scanline partitions must have no rays and a valid backing extent"
    )) return 1;

    bool rejected_negative_light_radius = false;
    bool rejected_nonfinite_light_radius = false;
    try { tr::point_light invalid_light(tr::vec3(1.0f), -1.0f); }
    catch(const std::invalid_argument&) { rejected_negative_light_radius = true; }
    try
    {
        tr::point_light invalid_light(
            tr::vec3(1.0f), std::numeric_limits<float>::infinity()
        );
    }
    catch(const std::invalid_argument&) { rejected_nonfinite_light_radius = true; }
    tr::point_light delta_light(tr::vec3(1.0f), 0.0f);
    if(!require(
        rejected_negative_light_radius && rejected_nonfinite_light_radius &&
        delta_light.get_radius() == 0.0f,
        "point-light radii must reject invalid values but allow delta lights"
    )) return 1;

    tr::options nrd_options;
    if(!require(
        tr::parse_command(
            "denoiser nrd\n"
            "nrd.denoising-range 1234.5\n"
            "nrd.max-history-frames 17\n"
            "nrd.validation on\n",
            nrd_options
        ),
        "failed to parse NRD options"
    )) return 1;
    if(!require(
        nrd_options.denoiser == tr::options::denoiser_type::NRD &&
        nrd_options.nrd.denoising_range == 1234.5f &&
        nrd_options.nrd.max_history_frames == 17 &&
        nrd_options.nrd.validation,
        "NRD options have incorrect values"
    )) return 1;

    tr::options mrwskp_defaults;
    if(!require(
        mrwskp_defaults.mrwskp_model ==
            "data/mrwskp/kitchen-restir-1spp-overfit.mrwskp" &&
        mrwskp_defaults.mrwskp.albedo_epsilon == 0.01f &&
        mrwskp_defaults.mrwskp.effective_albedo_threshold == 0.001f &&
        !mrwskp_defaults.mrwskp.temporal,
        "MR-WSKP defaults have incorrect values"
    )) return 1;

    tr::options mrwskp_options;
    if(!require(
        tr::parse_command(
            "renderer restir\n"
            "denoiser tungsten-mrwskp\n"
            "mrwskp-model \"models/tungsten 64spp.mrwskp\"\n"
            "mrwskp-temporal on\n"
            "mrwskp.albedo-epsilon 0.02\n"
            "mrwskp.effective-albedo-threshold 0.003\n",
            mrwskp_options
        ),
        "failed to parse MR-WSKP options"
    )) return 1;
    if(!require(
        mrwskp_options.denoiser == tr::options::denoiser_type::MRWSKP &&
        mrwskp_options.mrwskp_model == "models/tungsten 64spp.mrwskp" &&
        mrwskp_options.mrwskp.albedo_epsilon == 0.02f &&
        mrwskp_options.mrwskp.effective_albedo_threshold == 0.003f &&
        mrwskp_options.mrwskp.temporal,
        "MR-WSKP options have incorrect values"
    )) return 1;

    tr::options mrwskp_cli_options;
    if(!require(
        parse_cli({
            "--renderer=restir",
            "--denoiser=mrwskp",
            "--mrwskp-temporal=on",
            "--mrwskp.effective-albedo-threshold=0.004",
            "scene.gltf"
        }, mrwskp_cli_options) &&
        mrwskp_cli_options.mrwskp.effective_albedo_threshold == 0.004f &&
        mrwskp_cli_options.mrwskp.temporal,
        "failed to parse command-line MR-WSKP effective albedo threshold"
    )) return 1;
    try
    {
        tr::validate_mrwskp_options(mrwskp_options);
    }
    catch(const std::runtime_error& error)
    {
        std::cerr << "valid MR-WSKP options were rejected: " << error.what()
                  << '\n';
        return 1;
    }

    tr::options mrwskp_wrong_renderer = mrwskp_options;
    mrwskp_wrong_renderer.renderer = tr::options::PATH_TRACER;
    if(!require(
        mrwskp_rejected(mrwskp_wrong_renderer, "supported only"),
        "MR-WSKP accepted an unsupported renderer"
    )) return 1;

    tr::options mrwskp_demodulated = mrwskp_options;
    mrwskp_demodulated.restir.demodulated_output =
        tr::options::restir_demodulated_output_mode::ON;
    if(!require(
        mrwskp_rejected(mrwskp_demodulated, "full linear HDR beauty"),
        "MR-WSKP accepted explicitly demodulated ReSTIR output"
    )) return 1;

    tr::options oidn_options;
    if(!require(
        tr::parse_command(
            "renderer restir\n"
            "denoiser oidn\n"
            "oidn.device cuda\n"
            "oidn.quality high\n",
            oidn_options
        ),
        "failed to parse OIDN options"
    )) return 1;
    if(!require(
        oidn_options.denoiser == tr::options::denoiser_type::OIDN &&
        oidn_options.oidn.device == tr::options::oidn_device_type::CUDA &&
        oidn_options.oidn.quality == tr::options::oidn_quality::HIGH,
        "OIDN options have incorrect values"
    )) return 1;

    tr::options oidn_defaults;
    if(!require(
        tr::parse_command(
            "renderer restir\n"
            "denoiser oidn\n",
            oidn_defaults
        ),
        "failed to parse default OIDN options"
    )) return 1;
    if(!require(
        oidn_defaults.oidn.device == tr::options::oidn_device_type::AUTO &&
        oidn_defaults.oidn.quality ==
            tr::options::oidn_quality::BALANCED,
        "OIDN defaults have incorrect values"
    )) return 1;

    for(const char* invalid: {
        "oidn.device invalid\n",
        "oidn.quality invalid\n"
    })
    {
        tr::options invalid_oidn;
        bool rejected = false;
        try
        {
            tr::parse_config_options(invalid, "", invalid_oidn);
        }
        catch(const tr::option_parse_error&)
        {
            rejected = true;
        }
        if(!require(rejected, "invalid OIDN option was accepted")) return 1;
    }

#ifdef TAURAY_ENABLE_OIDN
    try
    {
        tr::validate_oidn_options(oidn_defaults);
    }
    catch(const std::runtime_error& error)
    {
        std::cerr << "valid OIDN options were rejected: " << error.what()
                  << '\n';
        return 1;
    }

    tr::options oidn_hybrid = oidn_defaults;
    oidn_hybrid.renderer = tr::options::RESTIR_HYBRID;
    try
    {
        tr::validate_oidn_options(oidn_hybrid);
    }
    catch(const std::runtime_error& error)
    {
        std::cerr << "OIDN ReSTIR hybrid options were rejected: "
                  << error.what() << '\n';
        return 1;
    }

    tr::options oidn_wrong_renderer = oidn_defaults;
    oidn_wrong_renderer.renderer = tr::options::PATH_TRACER;
    if(!require(
        oidn_rejected(oidn_wrong_renderer, "supported only"),
        "OIDN accepted an unsupported renderer"
    )) return 1;

    tr::options oidn_stereo = oidn_defaults;
    oidn_stereo.renderer = tr::options::STEREO_RESTIR_V21;
    if(!require(
        oidn_rejected(oidn_stereo, "supported only"),
        "OIDN accepted Stereo ReSTIR v2.1"
    )) return 1;

    tr::options oidn_demodulated = oidn_defaults;
    oidn_demodulated.restir.demodulated_output =
        tr::options::restir_demodulated_output_mode::ON;
    if(!require(
        oidn_rejected(oidn_demodulated, "full linear HDR beauty"),
        "OIDN accepted explicitly demodulated ReSTIR output"
    )) return 1;
#else
    if(!require(
        oidn_rejected(oidn_defaults, "configured without OIDN support"),
        "an OIDN-disabled build accepted OIDN"
    )) return 1;
#endif

    tr::options legacy_options;
#ifdef TAURAY_ENABLE_LEGACY_STEREO
    if(!require(
        tr::parse_command("renderer stereo-restir-v2\n", legacy_options),
        "legacy renderer registration is missing from a legacy-enabled build"
    )) return 1;
#else
    bool rejected_legacy_renderer = false;
    try
    {
        tr::parse_config_options(
            "renderer stereo-restir-v2\n", "", legacy_options
        );
    }
    catch(const tr::option_parse_error&)
    {
        rejected_legacy_renderer = true;
    }
    if(!require(
        rejected_legacy_renderer,
        "legacy renderer registration leaked into a legacy-free build"
    )) return 1;
#endif

    return 0;
}
