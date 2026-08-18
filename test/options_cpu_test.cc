#define SDL_MAIN_HANDLED
#include "options.hh"

#include <iostream>
#include <string>

namespace
{

bool require(bool condition, const char* message)
{
    if(condition) return true;
    std::cerr << message << '\n';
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
