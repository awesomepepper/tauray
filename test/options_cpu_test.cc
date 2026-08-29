#define SDL_MAIN_HANDLED
#include "options.hh"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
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

bool parse_cli(std::initializer_list<const char*> args, tr::options& opt)
{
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
    catch(const tr::option_parse_error&)
    {
        return false;
    }
}

bool capture_frames_rejected(const std::string& specification)
{
    try
    {
        tr::parse_capture_frames(
            specification, "--stereo-oidn.capture-frames"
        );
    }
    catch(const std::runtime_error&)
    {
        return true;
    }
    return false;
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

    tr::options stereo_oidn_options;
    if(!require(
        parse_cli({
            "--renderer=stereo-restir-v2.1",
            "--stereo-oidn.capture-directory=results/stereo-oidn",
            "--stereo-oidn.capture-frames=0,4,9",
            "--stereo-oidn.capture-center=on",
            "scene.gltf"
        }, stereo_oidn_options),
        "failed to parse Stereo OIDN capture options"
    )) return 1;
    if(!require(
        stereo_oidn_options.stereo_oidn.capture_directory ==
            "results/stereo-oidn" &&
        stereo_oidn_options.stereo_oidn.capture_frames == "0,4,9" &&
        stereo_oidn_options.stereo_oidn.capture_center &&
        stereo_oidn_options.denoiser == tr::options::denoiser_type::NONE,
        "Stereo OIDN capture options changed value or denoiser semantics"
    )) return 1;
    const std::set<uint32_t> capture_frames = tr::parse_capture_frames(
        "0,4,4294967295", "--stereo-oidn.capture-frames"
    );
    if(!require(
        capture_frames == std::set<uint32_t>{0, 4, UINT32_MAX},
        "capture frame list lost a valid uint32 boundary value"
    )) return 1;
    if(!require(
        capture_frames_rejected("1,,2") &&
        capture_frames_rejected("1,") &&
        capture_frames_rejected("4294967296"),
        "capture frame list accepted an empty token or uint32 overflow"
    )) return 1;

    tr::options replay_options;
    if(!require(
        parse_cli({
            "--stereo-camera-replay=traces/headset.json",
            "--stereo-camera-replay-frame=12",
            "--stereo-camera-replay-center=on",
            "scene.gltf"
        }, replay_options),
        "failed to parse tracked stereo camera replay options"
    )) return 1;
    if(!require(
        replay_options.stereo_camera_replay == "traces/headset.json" &&
        replay_options.stereo_camera_replay_frame == 12 &&
        replay_options.stereo_camera_replay_center,
        "tracked stereo camera replay option values changed"
    )) return 1;
    if(!require(
        !parse_cli({
            "--stereo-camera-replay-frame=-2", "scene.gltf"
        }, replay_options),
        "stereo camera replay accepted a frame below -1"
    )) return 1;

    tr::options flat_normal_options;
    if(!require(
        parse_cli({"--renderer=world-flat-normal", "scene.gltf"},
                  flat_normal_options),
        "failed to parse the exact-center flat-normal renderer"
    )) return 1;
    const auto* flat_normal = std::get_if<tr::feature_stage::feature>(
        &flat_normal_options.renderer
    );
    if(!require(
        flat_normal && *flat_normal == tr::feature_stage::WORLD_FLAT_NORMAL,
        "world-flat-normal did not select the geometric-normal feature"
    )) return 1;

    tr::options gbuffer_material_options;
    if(!require(
        parse_cli({"--renderer=gbuffer-material", "scene.gltf"},
                  gbuffer_material_options),
        "failed to parse the exact-center G-buffer material renderer"
    )) return 1;
    const auto* gbuffer_material = std::get_if<tr::feature_stage::feature>(
        &gbuffer_material_options.renderer
    );
    if(!require(
        gbuffer_material &&
        *gbuffer_material == tr::feature_stage::GBUFFER_MATERIAL,
        "gbuffer-material did not select the packed material feature"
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
            "oidn.quality high\n"
            "oidn.weights fine-tuned.tza\n",
            oidn_options
        ),
        "failed to parse OIDN options"
    )) return 1;
    if(!require(
        oidn_options.denoiser == tr::options::denoiser_type::OIDN &&
        oidn_options.oidn.device == tr::options::oidn_device_type::CUDA &&
        oidn_options.oidn.quality == tr::options::oidn_quality::HIGH &&
        oidn_options.oidn.weights == "fine-tuned.tza",
        "OIDN options have incorrect values"
    )) return 1;

    tr::options oidn_cli_options;
    if(!require(
        parse_cli(
            {"--oidn.weights=command-line.tza", "scene.gltf"},
            oidn_cli_options
        ) &&
            oidn_cli_options.oidn.weights == "command-line.tza",
        "failed to parse command-line OIDN custom weights"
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
            tr::options::oidn_quality::BALANCED &&
        oidn_defaults.oidn.weights.empty(),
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

    tr::options oidn_wrong_weights_suffix = oidn_defaults;
    oidn_wrong_weights_suffix.oidn.weights = "custom-weights.bin";
    if(!require(
        oidn_rejected(oidn_wrong_weights_suffix, ".tza suffix"),
        "OIDN accepted custom weights without a .tza suffix"
    )) return 1;

    const auto weights_nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path missing_weights =
        std::filesystem::temp_directory_path() /
        ("tauray-options-missing-" + std::to_string(weights_nonce) + ".tza");
    tr::options oidn_missing_weights = oidn_defaults;
    oidn_missing_weights.oidn.weights = missing_weights.string();
    if(!require(
        oidn_rejected(oidn_missing_weights, "does not exist"),
        "OIDN accepted a missing custom weights file"
    )) return 1;

    const std::filesystem::path present_weights =
        std::filesystem::temp_directory_path() /
        ("tauray-options-present-" + std::to_string(weights_nonce) + ".tza");
    {
        std::ofstream output(present_weights, std::ios::binary);
        output << "placeholder";
    }
    tr::options oidn_present_weights = oidn_defaults;
    oidn_present_weights.oidn.weights = present_weights.string();
    bool present_weights_accepted = true;
    try
    {
        tr::validate_oidn_options(oidn_present_weights);
    }
    catch(const std::runtime_error& error)
    {
        present_weights_accepted = false;
        std::cerr << "existing OIDN custom weights were rejected: "
                  << error.what() << '\n';
    }
    std::error_code remove_error;
    std::filesystem::remove(present_weights, remove_error);
    if(!require(
        present_weights_accepted,
        "OIDN rejected an existing .tza custom weights file"
    )) return 1;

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
