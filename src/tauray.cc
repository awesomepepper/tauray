#include "tauray.hh"
#include "scene.hh"
#include "options.hh"
#include "window.hh"
#include "headless.hh"
#include "openxr.hh"
#include "looking_glass.hh"
#include "frame_server.hh"
#include "server_context.hh"
#include "raster_renderer.hh"
#include "dshgi_renderer.hh"
#include "restir_renderer.hh"
#include "stereo_restir_v21_renderer.hh"
#ifdef TAURAY_ENABLE_LEGACY_STEREO
#include "stereo_restir_renderer.hh"
#include "stereo_restir_v2_renderer.hh"
#endif
#include "dshgi_server.hh"
#include "frame_client.hh"
#include "rt_renderer.hh"
#include "wskp_stage.hh"
#include "mrwskp_stage.hh"
#include "scene.hh"
#include "camera.hh"
#include "stereo_camera_replay.hh"
#include "texture.hh"
#include "environment_map.hh"
#include "sampler.hh"
#include "material.hh"
#include "gltf.hh"
#include "assimp.hh"
#include "pbrt.hh"
#include "mitsuba.hh"
#include "misc.hh"
#include "load_balancer.hh"
#include "json.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <numeric>
#include <filesystem>
#include <limits>
#include <sstream>

namespace fs = std::filesystem;

namespace tr
{

namespace
{

struct camera_replay_data
{
    mat4 projection;
    std::vector<mat4> views;
};

mat4 json_to_camera_matrix(
    const nlohmann::json& value,
    const std::string& field
){
    if(!value.is_array() || value.size() != 16)
    {
        throw std::runtime_error(
            "Camera replay field '" + field + "' must contain 16 numbers."
        );
    }

    mat4 result(1.0f);
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
    {
        const nlohmann::json& element = value[column * 4 + row];
        if(!element.is_number())
        {
            throw std::runtime_error(
                "Camera replay field '" + field + "' contains a non-number."
            );
        }
        result[column][row] = element.get<float>();
    }
    return result;
}

camera_replay_data load_camera_replay(const std::string& path)
{
    std::ifstream input(path);
    if(!input)
        throw std::runtime_error("Unable to open camera replay " + path);

    nlohmann::json root;
    input >> root;
    if(!root.is_object() || !root.contains("projection") ||
       !root.contains("frames") || !root["frames"].is_array())
    {
        throw std::runtime_error(
            "Camera replay must contain projection and frames fields: " + path
        );
    }

    camera_replay_data result;
    result.projection = json_to_camera_matrix(
        root["projection"], "projection"
    );
    for(size_t i = 0; i < root["frames"].size(); ++i)
    {
        const nlohmann::json& frame = root["frames"][i];
        if(!frame.is_object() || !frame.contains("view"))
        {
            throw std::runtime_error(
                "Camera replay frame " + std::to_string(i) +
                " is missing its view matrix."
            );
        }
        result.views.push_back(json_to_camera_matrix(
            frame["view"], "frames[" + std::to_string(i) + "].view"
        ));
    }
    if(result.views.empty())
        throw std::runtime_error("Camera replay has no frames: " + path);
    return result;
}

void apply_camera_view(transformable& transform, const mat4& view)
{
    mat4 global = inverse(view);
    transform.set_global_position(get_matrix_translation(global));
    transform.set_global_orientation(get_matrix_orientation(global));
    transform.set_global_scaling(get_matrix_scaling(global));
}

void apply_stereo_camera_replay_view(
    camera& cam,
    transformable& transform,
    const stereo_camera_replay_view& replay
){
    cam.set_perspective_projection(replay.projection);
    apply_camera_view(transform, replay.view);
}

std::vector<entity> create_stereo_camera_replay_cameras(
    scene& s,
    entity source_camera,
    const stereo_camera_replay_frame& frame,
    bool center
){
    camera* source = s.get<camera>(source_camera);
    if(!source)
        throw std::runtime_error(
            "Stereo camera replay requires a source scene camera"
        );
    camera source_projection;
    source_projection.copy_projection(*source);

    s.foreach([&](camera_metadata& metadata){ metadata.enabled = false; });
    const size_t camera_count = center ? 1 : 2;
    std::vector<entity> result;
    result.reserve(camera_count);
    for(size_t index = 0; index < camera_count; ++index)
    {
        const stereo_camera_replay_view* replay = nullptr;
        if(center)
        {
            if(!frame.center)
                throw std::runtime_error(
                    "--stereo-camera-replay-center requires center data in "
                    "every replay frame"
                );
            replay = &*frame.center;
        }
        else replay = &frame.eyes[index];

        camera cam;
        cam.copy_projection(source_projection);
        transformable transform;
        apply_stereo_camera_replay_view(cam, transform, *replay);
        result.push_back(s.add(
            std::move(cam),
            std::move(transform),
            camera_metadata{true, int(index), false}
        ));
    }
    return result;
}

void apply_stereo_camera_replay_frame(
    scene& s,
    const std::vector<entity>& cameras,
    const stereo_camera_replay_frame& frame,
    bool center
){
    if(cameras.size() != (center ? 1u : 2u))
        throw std::runtime_error("Stereo camera replay camera count changed");
    for(size_t index = 0; index < cameras.size(); ++index)
    {
        camera* cam = s.get<camera>(cameras[index]);
        transformable* transform = s.get<transformable>(cameras[index]);
        if(!cam || !transform)
            throw std::runtime_error("Stereo camera replay camera was removed");
        const stereo_camera_replay_view& replay = center ?
            *frame.center : frame.eyes[index];
        apply_stereo_camera_replay_view(*cam, *transform, replay);
    }
}

void validate_camera_projection(const camera& cam, const mat4& expected)
{
    mat4 actual = cam.get_projection_matrix();
    float max_error = 0.0f;
    for(size_t column = 0; column < 4; ++column)
    for(size_t row = 0; row < 4; ++row)
        max_error = std::max(max_error, abs(actual[column][row] - expected[column][row]));
    if(max_error > 1e-4f)
    {
        throw std::runtime_error(
            "Camera replay projection does not match the selected scene "
            "camera (maximum absolute error " + std::to_string(max_error) + ")."
        );
    }
}

} // namespace

std::set<uint32_t> parse_capture_frames(
    const std::string& specification,
    const char* option_name
){
    std::set<uint32_t> result;
    if(specification.empty()) return result;

    auto reject = [&](const std::string& token) -> void {
        throw std::runtime_error(
            std::string("Invalid ") + option_name + " value: " +
            (token.empty() ? "<empty>" : token)
        );
    };
    if(specification.back() == ',') reject("");

    std::stringstream frames(specification);
    std::string token;
    while(std::getline(frames, token, ','))
    {
        if(token.empty() || token.front() == '-') reject(token);

        size_t consumed = 0;
        uint64_t value = 0;
        try
        {
            value = std::stoull(token, &consumed);
        }
        catch(const std::exception&)
        {
            reject(token);
        }
        if(consumed != token.size() ||
           value > std::numeric_limits<uint32_t>::max())
            reject(token);
        result.insert(uint32_t(value));
    }
    return result;
}

struct throttler
{
    throttler(float throttle_fps)
    {
        if(throttle_fps != 0)
        {
            active = true;
            throttle_time = std::chrono::duration_cast<decltype(throttle_time)>(
                std::chrono::duration<float>(1.0/throttle_fps)
            );
            time = std::chrono::high_resolution_clock::now();
        }
        else active = false;
    }

    void step()
    {
        if(active)
        {
            auto stop = std::chrono::high_resolution_clock::now();
            auto duration = stop - time;
            if(duration < throttle_time)
                std::this_thread::sleep_for(throttle_time-duration);
            time = std::chrono::high_resolution_clock::now();
        }
    }
    bool active;
    std::chrono::high_resolution_clock::duration throttle_time;
    std::chrono::high_resolution_clock::time_point time;
};

void set_camera_params(const options& opt, scene& s)
{
    s.foreach([&](camera& c){
        if(auto proj = opt.force_projection)
        {
            switch(*proj)
            {
            case camera::PERSPECTIVE:
                c.perspective(90.0f, 1.0f, 0.1f, 100.0f);
                break;
            case camera::ORTHOGRAPHIC:
                c.ortho(
                    -1.0f, 1.0f, -1.0f, 1.0f, 0.0f, 100.0f
                );
                break;
            case camera::EQUIRECTANGULAR:
                c.equirectangular(360, 180);
                break;
            default:
                break;
            }
        }

        c.set_aspect(
            opt.aspect_ratio > 0 ?
                opt.aspect_ratio : opt.width/(float)opt.height
        );
        if(opt.fov)
            c.set_fov(opt.fov);

        if(opt.camera_clip_range.near > 0)
            c.set_near(opt.camera_clip_range.near);
        if(opt.camera_clip_range.far > 0)
            c.set_far(opt.camera_clip_range.far);

        if(opt.depth_of_field.f_stop != 0)
            c.set_focus(
                opt.depth_of_field.f_stop,
                opt.depth_of_field.distance,
                opt.depth_of_field.sides,
                opt.depth_of_field.angle,
                opt.depth_of_field.sensor_size
            );
    });
}

void apply_transform(scene& s, const mat4& transform)
{
    s.foreach([&](transformable& t){
        if(t.get_parent() == nullptr)
            t.set_transform(t.get_transform() * transform);
    });
}

scene_data load_scenes(context& ctx, const options& opt)
{
    // The frame client does not need scene data :D
    if(opt.display == options::display_type::FRAME_CLIENT)
        return {};

    device_mask dev = device_mask::all(ctx);
    scene_data data;
    data.s.reset(new scene);

    for(const std::string& path: opt.scene_paths)
    {
        scene_assets& sa = data.assets.emplace_back();

        fs::path fsp(path);
        std::string normalized_path=path;
        std::transform(normalized_path.begin(),normalized_path.end(),normalized_path.begin(),
            [](unsigned char c){return char(std::tolower(c));});
        auto has_suffix=[&](const std::string& suffix){
            return normalized_path.size()>=suffix.size() &&
                normalized_path.compare(normalized_path.size()-suffix.size(),suffix.size(),suffix)==0;
        };
        if(has_suffix(".pbrt") || has_suffix(".pbrt.gz"))
        {
            sa=load_pbrt(dev,*data.s,path);
        }
        else if(has_suffix(".xml") && mitsuba::is_scene_xml(path))
        {
            float output_aspect = opt.aspect_ratio > 0 ?
                opt.aspect_ratio : opt.width / float(opt.height);
            sa = load_mitsuba(dev, *data.s, path, output_aspect);
        }
        else if(fsp.extension() == ".gltf" || fsp.extension() == ".glb")
        {
            sa = load_gltf(
                dev, *data.s, path, opt.force_single_sided,
                opt.force_double_sided, opt.gltf_pbrt_metadata_lights
            );
        }
        else
        {
            sa = load_assimp(dev, *data.s, path);
        }

    }

    data.s->foreach([&](sh_grid& sg){
        sg.set_order(opt.sh_order);
    });

    if(opt.alpha_to_transmittance)
    {
        data.s->foreach([&](model& mod){
            for(auto& vg: mod)
            {
                if(vg.mat.albedo_factor.a < 1.0f)
                {
                    vg.mat.transmittance = (1.0f - vg.mat.albedo_factor.a);
                    vg.mat.albedo_factor.a = 1.0f;
                }
            }
        });
    }
    else if(opt.transmittance_to_alpha >= 0.0f)
    {
        data.s->foreach([&](model& mod){
            for(auto& vg: mod)
            {
                vg.mat.albedo_factor *= mix(
                    1.0f, opt.transmittance_to_alpha, vg.mat.transmittance
                );
            }
        });
    }

    if(opt.up_axis == 0)
    {
        apply_transform(*data.s, mat4(
            0,1,0,0,
            0,0,1,0,
            1,0,0,0,
            0,0,0,1
        ));
    }
    else if(opt.up_axis == 2)
    {
        apply_transform(*data.s, mat4(
            0,0,1,0,
            1,0,0,0,
            0,1,0,0,
            0,0,0,1
        ));
    }

    if(opt.envmap.size())
    {
        if(get_environment_map(*data.s))
            throw std::runtime_error("The scene already defines an environment map; --envmap cannot be combined with a PBRT infinite light.");
        entity id = data.s->add();
        data.s->emplace<environment_map>(id, dev, opt.envmap);
    }

    data.s->add(ambient_light{opt.ambient});

    int index = 0;
    int enabled_count = 0;
    data.s->foreach([&](entity id, camera&, name_component& name){
        camera_metadata md = {false, index, true};
        if(enabled_count == 0 && opt.camera != "" && (name.name == opt.camera || name.name == opt.camera + "_Orientation"))
        {
            md.enabled = true;
            enabled_count++;
        }
        data.s->attach(id, std::move(md));
    });

    if(enabled_count == 0)
    {
        if(opt.camera != "")
        {
            throw std::runtime_error(
                "Failed to find a camera named " + opt.camera + "."
            );
        }
        bool first = true;
        data.s->foreach([&](camera_metadata& md){
            md.enabled = first;
            first = false;
        });

        if(first)
        { // Still no camera, so just add one arbitrarily.
            camera cam;
            cam.perspective(90, opt.width/(float)opt.height, 0.1f, 300.0f);

            data.s->add(
                std::move(cam),
                transformable(vec3(0,0,2)),
                camera_metadata{true, 0, true}
            );

            TR_WARN(
                "Warning: no camera is defined in the scene, so a default "
                "camera setup is used."
            );
        }
    }

    set_camera_params(opt, *data.s);

    if(opt.animation_flag)
        play(*data.s, opt.animation, !opt.replay, opt.animation == "");

    return data;
}

context* create_context(const options& opt)
{
    // The frame client does not need a context :D
    if(opt.display == options::display_type::FRAME_CLIENT)
        return nullptr;

    context::options ctx_opt;
    if(auto rtype = std::get_if<options::basic_pipeline_type>(&opt.renderer))
    {
        if(*rtype == options::RASTER || *rtype == options::DSHGI_CLIENT)
            ctx_opt.disable_ray_tracing = true;
    }
#if _WIN32
    // WORKAROUND: Multi-device rendering on Windows is currently not supported
    // due to problems encountered related to multi threading and freezing
    // during semaphore signal operations
    ctx_opt.physical_device_indices = { -1 };
#else
    ctx_opt.physical_device_indices = opt.devices;
#endif
    ctx_opt.max_timestamps = 128;
    ctx_opt.enable_vulkan_validation = opt.validation;
    ctx_opt.fake_device_multiplier = opt.fake_devices;

    if(opt.renderer == options::DSHGI_SERVER)
    {
        return new server_context(ctx_opt);
    }
    else if(opt.headless != "" || opt.headful)
    {
        headless::options hd_opt;
        (context::options&)hd_opt = ctx_opt;
        hd_opt.size = uvec2(opt.width, opt.height);
        hd_opt.output_prefix = opt.headless;
        hd_opt.output_compression = opt.compression;
        hd_opt.output_format = opt.format;
        hd_opt.output_file_type = opt.filetype;
        hd_opt.viewer = opt.headful;
        hd_opt.viewer_fullscreen = opt.fullscreen;
        hd_opt.display_count = opt.headful ? 1 :
            (!opt.stereo_camera_replay.empty() ?
                (opt.stereo_camera_replay_center ? 1 : 2) :
                opt.camera_grid.w * opt.camera_grid.h);
        hd_opt.single_frame = !opt.animation_flag && !opt.frames &&
            opt.camera_replay.empty() && opt.stereo_camera_replay.empty();
        hd_opt.first_frame_index = opt.skip_frames;
        hd_opt.skip_nan_check =
            (std::holds_alternative<feature_stage::feature>(opt.renderer) &&
             isnan(opt.default_value)) ||
            (opt.spatial_reprojection.size() != 0 &&
             opt.spatial_reprojection.size() < hd_opt.display_count);
        return new headless(hd_opt);
    }
    else if(opt.display == options::display_type::OPENXR)
    {
        openxr::options xr_opt;
        (context::options&)xr_opt = ctx_opt;
        xr_opt.size = uvec2(opt.width, opt.height);
        xr_opt.fullscreen = opt.fullscreen;
        xr_opt.hdr_display = opt.hdr;
        return new openxr(xr_opt);
    }
    else if(opt.display == options::display_type::LOOKING_GLASS)
    {
        looking_glass::options lkg_opt;
        (context::options&)lkg_opt = ctx_opt;
        lkg_opt.vsync = opt.vsync;
        lkg_opt.viewport_size = uvec2(opt.width, opt.height);
        lkg_opt.viewport_count = opt.lkg_params.viewports;
        lkg_opt.mid_plane_dist = opt.lkg_params.midplane;
        lkg_opt.depthiness = opt.lkg_params.depth;
        lkg_opt.relative_view_distance = opt.lkg_params.relative_dist;
        if(opt.lkg_calibration.display_index >= 0)
        {
            looking_glass::options::calibration_data calib;
            memcpy(&calib, &opt.lkg_calibration, sizeof(calib));
            lkg_opt.calibration_override.emplace(calib);
        }
        return new looking_glass(lkg_opt);
    }
    else if(opt.display == options::display_type::FRAME_SERVER)
    {
        frame_server::options fs_opt;
        (context::options&)fs_opt = ctx_opt;
        fs_opt.size = uvec2(opt.width, opt.height);
        fs_opt.port_number = opt.port;
        return new frame_server(fs_opt);
    }
    else
    {
        window::options win_opt;
        (context::options&)win_opt = ctx_opt;
        win_opt.size = uvec2(opt.width, opt.height);
        win_opt.fullscreen = opt.fullscreen;
        win_opt.vsync = opt.vsync;
        win_opt.hdr_display = opt.hdr;
        return new window(win_opt);
    }
}

renderer* create_renderer(context& ctx, options& opt, scene& s)
{
    // Interactive commands can recreate the renderer after startup, so keep
    // this validation here in addition to the pre-context check in main().
    validate_oidn_options(opt);
    validate_mrwskp_options(opt);
    const bool stereo_oidn_capture_requested =
        !opt.stereo_oidn.capture_directory.empty() ||
        !opt.stereo_oidn.capture_frames.empty() ||
        opt.stereo_oidn.capture_center;
    const auto* requested_renderer =
        std::get_if<options::basic_pipeline_type>(&opt.renderer);
    if(stereo_oidn_capture_requested &&
       (!requested_renderer ||
        *requested_renderer != options::STEREO_RESTIR_V21))
    {
        throw std::runtime_error(
            "--stereo-oidn capture options require "
            "--renderer=stereo-restir-v2.1"
        );
    }

    tonemap_stage::options tonemap;
    tonemap.tonemap_operator = opt.tonemap;
    tonemap.exposure = opt.exposure;
    tonemap.gamma = opt.gamma;
    tonemap.alpha_grid_background = opt.headless == "";
    tonemap.post_resolve = opt.tonemap_post_resolve;

    bool use_shadow_terminator_fix = false;
    bool has_tri_lights = false;
    bool has_sh_grids = s.count<sh_grid>() != 0;
    bool has_point_lights = s.count<point_light>() + s.count<spotlight>() > 0;
    bool has_directional_lights = s.count<directional_light>() > 0;
    s.foreach([&](model& mod){
        if(mod.get_shadow_terminator_offset() > 0.0f)
            use_shadow_terminator_fix = true;
        for(const model::vertex_group& vg: mod)
        {
            if(vg.mat.emission_factor != vec3(0))
                has_tri_lights = true;
        }
    });

    scene_stage::options scene_options;
    scene_options.max_instances = get_instance_count(s);
    scene_options.max_samplers = get_sampler_count(s);
    scene_options.max_lights = s.count<point_light>() + s.count<spotlight>();
    scene_options.gather_emissive_triangles = has_tri_lights && opt.sample_emissive_triangles > 0;
    scene_options.pre_transform_vertices = opt.pre_transform_vertices;
    scene_options.group_strategy = opt.as_strategy;

    taa_stage::options taa;
    taa.alpha = 1.0f/opt.taa.sequence_length;
    taa.anti_shimmer = opt.taa.anti_shimmer;
    taa.edge_dilation = opt.taa.edge_dilation;

    rt_camera_stage::options rc_opt;
    s.foreach([&](camera& cam){ rc_opt.projection = cam.get_projection_type(); });
    rc_opt.min_ray_dist = opt.min_ray_dist;
    rc_opt.max_ray_depth = opt.max_ray_depth;
    rc_opt.samples_per_pass = min(opt.samples_per_pass, opt.samples_per_pixel);
    // Round sample count to next multiple of samples_per_pass
    rc_opt.samples_per_pixel =
        ((opt.samples_per_pixel + rc_opt.samples_per_pass - 1)
         / rc_opt.samples_per_pass) * rc_opt.samples_per_pass;
    rc_opt.rng_seed = opt.rng_seed;
    rc_opt.rng_frame_period = opt.rng_frame_period;
    rc_opt.local_sampler = opt.sampler;
    rc_opt.transparent_background = opt.transparent_background;
    rc_opt.active_viewport_count =
        opt.spatial_reprojection.size() == 0 ?
        ctx.get_display_count() :
        opt.spatial_reprojection.size();

    if(opt.progress)
    {
        rc_opt.max_passes_per_command_buffer = max(
            rc_opt.samples_per_pixel / rc_opt.samples_per_pass / 100,
            1
        );
    }

    light_sampling_weights sampling_weights;
    sampling_weights.point_lights = has_point_lights ? opt.sample_point_lights : 0.0f;
    sampling_weights.directional_lights = has_directional_lights ? opt.sample_directional_lights : 0.0f;
    sampling_weights.envmap = get_environment_map(s) ? opt.sample_envmap : 0.0f;
    sampling_weights.emissive_triangles = has_tri_lights ? opt.sample_emissive_triangles : 0.0f;

    sh_renderer::options sh;
    (rt_stage::options&)sh = rc_opt;
    sh.samples_per_probe = opt.samples_per_probe;
    sh.film = opt.film;
    sh.film_radius = opt.film_radius;
    sh.mis_mode = opt.multiple_importance_sampling;
    sh.russian_roulette_delta = opt.russian_roulette;
    sh.temporal_ratio = opt.dshgi_temporal_ratio;
    sh.indirect_clamping = opt.indirect_clamping;
    sh.regularization_gamma = opt.regularization;
    sh.sampling_weights = sampling_weights;

    shadow_map_filter sm_filter;
    sm_filter.pcf_samples = min(opt.pcf, 64);
    sm_filter.omni_pcf_samples = min(opt.pcf, 64);
    sm_filter.pcss_samples = min(opt.pcss, 64);
    sm_filter.pcss_minimum_radius = opt.pcss_minimum_radius;

    auto_assign_shadow_maps(
        s,
        opt.shadow_map_resolution,
        vec3(
            opt.shadow_map_radius,
            opt.shadow_map_radius,
            opt.shadow_map_depth
        ),
        vec2(opt.shadow_map_bias/5.0f, opt.shadow_map_bias),
        opt.shadow_map_cascades,
        opt.shadow_map_resolution,
        0.01f,
        vec2(0.005, opt.shadow_map_bias*2)
    );

    auto get_wskp_options = [&]()
    {
        if(opt.samples_per_pixel != 1)
        {
            throw std::runtime_error(
                "The pretrained WSKP models require "
                "--samples-per-pixel=1."
            );
        }
        if(opt.accumulation)
        {
            throw std::runtime_error(
                "WSKP performs its own temporal accumulation; use "
                "--accumulation=off."
            );
        }
        wskp_stage::options result;
        result.model_path = opt.wskp_model;
        result.position_limit_squared = opt.wskp.position_limit_squared;
        result.normal_limit_squared = opt.wskp.normal_limit_squared;
        result.min_alpha = opt.wskp.min_alpha;
        result.albedo_epsilon = opt.wskp.albedo_epsilon;
        result.temporal = opt.wskp_temporal;
        result.capture_directory = opt.wskp.capture_directory;
        result.capture_frames = parse_capture_frames(
            opt.wskp.capture_frames, "--wskp-capture-frames"
        );
        result.radiance_albedo_input =
            opt.wskp_input == options::wskp_input_mode::RADIANCE_ALBEDO;
        result.bmfr_albedo_removed_input =
            opt.wskp_input == options::wskp_input_mode::BMFR_ALBEDO_REMOVED;
        result.strict_irradiance_input =
            opt.wskp_input == options::wskp_input_mode::STRICT_IRRADIANCE;
        result.rt_feature_guides = result.radiance_albedo_input ||
            result.bmfr_albedo_removed_input ||
            result.strict_irradiance_input;
        switch(opt.wskp_output)
        {
        case options::wskp_output_mode::FULL:
            result.output = wskp_stage::output_mode::FULL;
            break;
        case options::wskp_output_mode::FILTERED_DIFFUSE:
            result.output = wskp_stage::output_mode::FILTERED_DIFFUSE;
            break;
        case options::wskp_output_mode::FILTERED_IRRADIANCE:
            result.output = wskp_stage::output_mode::FILTERED_IRRADIANCE;
            break;
        case options::wskp_output_mode::ACCUMULATED_IRRADIANCE:
            result.output = wskp_stage::output_mode::ACCUMULATED_IRRADIANCE;
            break;
        case options::wskp_output_mode::RESIDUAL:
            result.output = wskp_stage::output_mode::RESIDUAL;
            break;
        }
        return result;
    };

    if(opt.denoiser == options::denoiser_type::WSKP)
    {
        const auto* renderer_type =
            std::get_if<options::basic_pipeline_type>(&opt.renderer);
        if(!renderer_type ||
           (*renderer_type != options::PATH_TRACER &&
            *renderer_type != options::DIRECT &&
            *renderer_type != options::RESTIR &&
            *renderer_type != options::STEREO_RESTIR_V21))
        {
            throw std::runtime_error(
                "WSKP is supported only by the path-tracer, direct, "
                "independent ReSTIR, and Stereo ReSTIR PT v2.1 renderers."
            );
        }
    }

    if(opt.denoiser == options::denoiser_type::NRD)
    {
        const auto* renderer_type =
            std::get_if<options::basic_pipeline_type>(&opt.renderer);
        if(!renderer_type ||
           (*renderer_type != options::RESTIR &&
            *renderer_type != options::RESTIR_HYBRID))
        {
            throw std::runtime_error(
                "NRD is supported only by the ReSTIR and ReSTIR hybrid "
                "renderers."
            );
        }
#ifndef TAURAY_ENABLE_NRD
        throw std::runtime_error(
            "This tauray build was configured without NRD support."
        );
#endif
    }

    if(auto rtype = std::get_if<feature_stage::feature>(&opt.renderer))
    {
        feature_renderer::options rt_opt;
        (rt_camera_stage::options&)rt_opt = rc_opt;
        rt_opt.default_value = vec4(opt.default_value);
        rt_opt.feat = *rtype;
        rt_opt.post_process.tonemap = tonemap;
        rt_opt.scene_options = scene_options;
        return new feature_renderer(ctx, rt_opt);
    }
    else if(auto rtype = std::get_if<options::basic_pipeline_type>(&opt.renderer))
    {
        switch(*rtype)
        {
        case options::STRICT_IRRADIANCE:
        case options::PATH_TRACER:
            {
                path_tracer_renderer::options rt_opt;
                (rt_camera_stage::options&)rt_opt = rc_opt;
                rt_opt.use_shadow_terminator_fix =
                    opt.shadow_terminator_fix && use_shadow_terminator_fix;
                rt_opt.use_white_albedo_on_first_bounce =
                    opt.use_white_albedo_on_first_bounce;
                rt_opt.strict_irradiance_only =
                    *rtype == options::STRICT_IRRADIANCE;
                rt_opt.film = opt.film;
                rt_opt.mis_mode = opt.multiple_importance_sampling;
                rt_opt.film_radius = opt.film_radius;
                rt_opt.russian_roulette_delta = opt.russian_roulette;
                rt_opt.indirect_clamping = opt.indirect_clamping;
                rt_opt.regularization_gamma = opt.regularization;
                rt_opt.sampling_weights = sampling_weights;
                rt_opt.bounce_mode = opt.bounce_mode;
                rt_opt.tri_light_mode = opt.tri_light_mode;
                rt_opt.post_process.tonemap = tonemap;
                rt_opt.depth_of_field = opt.depth_of_field.f_stop != 0;
                if(opt.temporal_reprojection > 0.0f)
                    rt_opt.post_process.temporal_reprojection =
                        temporal_reprojection_stage::options{opt.temporal_reprojection, {}};
                if(opt.spatial_reprojection.size() > 0)
                    rt_opt.post_process.spatial_reprojection =
                        spatial_reprojection_stage::options{};
                if(opt.taa.sequence_length != 0)
                    rt_opt.post_process.taa = taa;
                rt_opt.hide_lights = opt.hide_lights;
                rt_opt.accumulate = opt.accumulation;
                rt_opt.post_process.tonemap.reorder = get_viewport_reorder_mask(
                    opt.spatial_reprojection,
                    ctx.get_display_count()
                );
                if (opt.denoiser == options::denoiser_type::SVGF)
                {
                    svgf_stage::options svgf_opt{};
                    svgf_opt.atrous_diffuse_iters = opt.svgf.atrous_diffuse_iter;
                    svgf_opt.atrous_spec_iters = opt.svgf.atrous_spec_iter;
                    svgf_opt.atrous_kernel_radius = opt.svgf.atrous_kernel_radius;
                    svgf_opt.sigma_l = opt.svgf.sigma_l;
                    svgf_opt.sigma_n = opt.svgf.sigma_n;
                    svgf_opt.sigma_z = opt.svgf.sigma_z;
                    svgf_opt.temporal_alpha_color = opt.svgf.min_alpha_color;
                    svgf_opt.temporal_alpha_moments = opt.svgf.min_alpha_moments;
                    rt_opt.post_process.svgf_denoiser = svgf_opt;
                }
                else if (opt.denoiser == options::denoiser_type::BMFR)
                    rt_opt.post_process.bmfr = bmfr_stage::options{ bmfr_stage::bmfr_settings::DIFFUSE_ONLY };
                else if(opt.denoiser == options::denoiser_type::WSKP)
                {
                    rt_opt.post_process.wskp = get_wskp_options();
                    rt_opt.use_rt_gbuffer =
                        opt.wskp_input !=
                        options::wskp_input_mode::RENDERER_DEFAULT;
                }
                rt_opt.scene_options = scene_options;
                rt_opt.distribution.strategy = opt.distribution_strategy;
                if(ctx.get_devices().size() == 1)
                    rt_opt.distribution.strategy = DISTRIBUTION_DUPLICATE;
                return new path_tracer_renderer(ctx, rt_opt);
            }
        case options::DIRECT:
            {
                direct_renderer::options rt_opt;
                (rt_camera_stage::options&)rt_opt = rc_opt;
                rt_opt.film = opt.film;
                rt_opt.film_radius = opt.film_radius;
                rt_opt.sampling_weights = sampling_weights;
                rt_opt.bounce_mode = opt.bounce_mode;
                rt_opt.tri_light_mode = opt.tri_light_mode;
                rt_opt.post_process.tonemap = tonemap;
                if(opt.temporal_reprojection > 0.0f)
                    rt_opt.post_process.temporal_reprojection =
                        temporal_reprojection_stage::options{opt.temporal_reprojection, {}};
                if(opt.spatial_reprojection.size() > 0)
                    rt_opt.post_process.spatial_reprojection =
                        spatial_reprojection_stage::options{};
                if(opt.taa.sequence_length != 0)
                    rt_opt.post_process.taa = taa;
                rt_opt.accumulate = opt.accumulation;
                rt_opt.post_process.tonemap.reorder = get_viewport_reorder_mask(
                    opt.spatial_reprojection,
                    ctx.get_display_count()
                );
                if(opt.denoiser == options::denoiser_type::SVGF)
                {
                    svgf_stage::options svgf_opt{};
                    svgf_opt.atrous_diffuse_iters = opt.svgf.atrous_diffuse_iter;
                    svgf_opt.atrous_spec_iters = opt.svgf.atrous_spec_iter;
                    svgf_opt.atrous_kernel_radius = opt.svgf.atrous_kernel_radius;
                    svgf_opt.sigma_l = opt.svgf.sigma_l;
                    svgf_opt.sigma_n = opt.svgf.sigma_n;
                    svgf_opt.sigma_z = opt.svgf.sigma_z;
                    svgf_opt.temporal_alpha_color = opt.svgf.min_alpha_color;
                    svgf_opt.temporal_alpha_moments = opt.svgf.min_alpha_moments;
                    rt_opt.post_process.svgf_denoiser = svgf_opt;
                }
                else if(opt.denoiser == options::denoiser_type::BMFR)
                    rt_opt.post_process.bmfr = bmfr_stage::options{ bmfr_stage::bmfr_settings::DIFFUSE_ONLY };
                else if(opt.denoiser == options::denoiser_type::WSKP)
                    rt_opt.post_process.wskp = get_wskp_options();
                rt_opt.scene_options = scene_options;
                rt_opt.distribution.strategy = opt.distribution_strategy;
                if(ctx.get_devices().size() == 1)
                    rt_opt.distribution.strategy = DISTRIBUTION_DUPLICATE;
                return new direct_renderer(ctx, rt_opt);
            }
        case options::RASTER:
            {
                raster_renderer::options rr_opt;
                rr_opt.msaa_samples = opt.samples_per_pixel;
                rr_opt.sample_shading = opt.sample_shading;
                if(opt.taa.sequence_length != 0)
                {
                    rr_opt.post_process.taa = taa;
                    rr_opt.unjitter_textures = true;
                }
                rr_opt.post_process.tonemap = tonemap;
                rr_opt.filter = sm_filter;
                rr_opt.z_pre_pass = opt.use_z_pre_pass;
                rr_opt.scene_options = scene_options;
                return new raster_renderer(ctx, rr_opt);
            }
        case options::DSHGI:
            {
                dshgi_renderer::options dr_opt;
                dr_opt.sh_source = sh;
                dr_opt.sh_order = opt.sh_order;
                dr_opt.use_probe_visibility = opt.use_probe_visibility;
                if(opt.taa.sequence_length != 0)
                    dr_opt.post_process.taa = taa;
                dr_opt.post_process.tonemap = tonemap;
                dr_opt.msaa_samples = opt.samples_per_pixel;
                dr_opt.sample_shading = opt.sample_shading;
                dr_opt.filter = sm_filter;
                dr_opt.z_pre_pass = opt.use_z_pre_pass;
                dr_opt.scene_options = scene_options;
                dr_opt.scene_options.alloc_sh_grids = true;
                return new dshgi_renderer(ctx, dr_opt);
            }
        case options::DSHGI_SERVER:
            {
                dshgi_server::options dr_opt;
                dr_opt.sh = sh;
                dr_opt.port_number = opt.port;
                return new dshgi_server(ctx, dr_opt);
            }
        case options::DSHGI_CLIENT:
            {
                dshgi_renderer::options dr_opt;
                dshgi_client::options client;
                client.server_address = opt.connect;
                dr_opt.sh_source = client;
                dr_opt.sh_order = opt.sh_order;
                dr_opt.use_probe_visibility = opt.use_probe_visibility;
                dr_opt.post_process.tonemap = tonemap;
                if(opt.taa.sequence_length != 0)
                    dr_opt.post_process.taa = taa;
                dr_opt.msaa_samples = opt.samples_per_pixel;
                dr_opt.sample_shading = opt.sample_shading;
                dr_opt.filter = sm_filter;
                dr_opt.z_pre_pass = opt.use_z_pre_pass;
                dr_opt.scene_options = scene_options;
                dr_opt.scene_options.alloc_sh_grids = true;
                return new dshgi_renderer(ctx, dr_opt);
            }
        case options::RESTIR:
        case options::RESTIR_HYBRID:
            {
                restir_renderer::options re_opt;
                re_opt.scene_options = scene_options;
                re_opt.tonemap_options = tonemap;
                re_opt.sh_options = sh;
                re_opt.sh_options.max_ray_depth = 4;
                re_opt.sm_filter = sm_filter;
                re_opt.restir_options.sampling_weights = sampling_weights;
                re_opt.restir_options.accumulate = opt.accumulation;
                re_opt.restir_options.max_bounces = opt.max_ray_depth-1;
                re_opt.restir_options.regularization_gamma = opt.regularization;
                re_opt.restir_options.max_confidence = opt.restir.max_confidence;
                re_opt.restir_options.temporal_reuse = opt.restir.temporal_reuse;
                re_opt.restir_options.canonical_samples = opt.restir.canonical_samples;
                re_opt.restir_options.spatial_samples = opt.restir.spatial_samples;
                re_opt.restir_options.opaque_only = opt.restir.opaque_only;
                re_opt.restir_options.spatial_sample_oriented_disk = opt.restir.sample_spatial_disk;
                re_opt.restir_options.shift_map = opt.restir.shift_mapping_type;
                re_opt.restir_options.passes = opt.restir.passes;
                re_opt.restir_options.reconnection_scale = opt.restir.reconnection_scale;
                re_opt.restir_options.max_spatial_search_radius = opt.restir.max_search_radius;
                re_opt.restir_options.min_spatial_search_radius = opt.restir.min_search_radius;
                re_opt.restir_options.assume_unchanged_material = opt.restir.assume_unchanged_material;
                re_opt.restir_options.assume_unchanged_acceleration_structures = opt.restir.assume_unchanged_acceleration_structures;
                re_opt.restir_options.assume_unchanged_reconnection_radiance = opt.restir.assume_unchanged_reconnection_radiance;
                re_opt.restir_options.assume_unchanged_temporal_visibility = opt.restir.assume_unchanged_temporal_visibility;
                re_opt.restir_options.rng_seed = uint32_t(opt.rng_seed);
                re_opt.restir_options.shade_all_explicit_lights = *rtype == options::RESTIR_HYBRID;
                re_opt.restir_options.shade_fake_indirect = *rtype == options::RESTIR_HYBRID && has_sh_grids;
                re_opt.capture_directory = opt.restir.capture_directory;
                re_opt.capture_albedo_epsilon = opt.wskp.albedo_epsilon;
                re_opt.capture_frames = parse_capture_frames(
                    opt.restir.capture_frames, "--restir.capture-frames"
                );

                if(opt.taa.sequence_length > 1)
                    re_opt.taa_options = taa;

                if (opt.denoiser == options::denoiser_type::SVGF)
                {
                    svgf_stage::options svgf_opt{};
                    svgf_opt.atrous_diffuse_iters = opt.svgf.atrous_diffuse_iter;
                    svgf_opt.atrous_spec_iters = opt.svgf.atrous_spec_iter;
                    svgf_opt.atrous_kernel_radius = opt.svgf.atrous_kernel_radius;
                    svgf_opt.sigma_l = opt.svgf.sigma_l;
                    svgf_opt.sigma_n = opt.svgf.sigma_n;
                    svgf_opt.sigma_z = opt.svgf.sigma_z;
                    svgf_opt.temporal_alpha_color = opt.svgf.min_alpha_color;
                    svgf_opt.temporal_alpha_moments = opt.svgf.min_alpha_moments;
                    re_opt.svgf_options = svgf_opt;
                }
                else if(opt.denoiser == options::denoiser_type::WSKP)
                    re_opt.wskp_options = get_wskp_options();
                else if(opt.denoiser == options::denoiser_type::MRWSKP)
                {
                    mrwskp_stage::options mrwskp_opt;
                    mrwskp_opt.model_path = opt.mrwskp_model;
                    mrwskp_opt.albedo_epsilon = opt.mrwskp.albedo_epsilon;
                    mrwskp_opt.effective_albedo_threshold =
                        opt.mrwskp.effective_albedo_threshold;
                    mrwskp_opt.temporal = opt.mrwskp.temporal;
                    mrwskp_opt.temporal_position_limit_squared =
                        opt.wskp.position_limit_squared;
                    mrwskp_opt.temporal_normal_limit_squared =
                        opt.wskp.normal_limit_squared;
                    mrwskp_opt.temporal_min_alpha = opt.wskp.min_alpha;
                    mrwskp_opt.temporal_albedo_epsilon =
                        opt.wskp.albedo_epsilon;
                    re_opt.mrwskp_options = mrwskp_opt;
                }
                else if(opt.denoiser == options::denoiser_type::NRD)
                {
#ifdef TAURAY_ENABLE_NRD
                    nrd_stage::options nrd_opt;
                    nrd_opt.denoising_range = opt.nrd.denoising_range;
                    nrd_opt.max_history_frames =
                        uint32_t(opt.nrd.max_history_frames);
                    nrd_opt.validation = opt.nrd.validation;
                    re_opt.nrd_options = nrd_opt;
#else
                    throw std::runtime_error(
                        "This tauray build was configured without NRD support."
                    );
#endif
                }
                else if(opt.denoiser == options::denoiser_type::OIDN)
                {
#ifdef TAURAY_ENABLE_OIDN
                    oidn_stage::options oidn_opt;
                    switch(opt.oidn.device)
                    {
                    case options::oidn_device_type::AUTO:
                        oidn_opt.device = oidn_stage::device_type::AUTO;
                        break;
                    case options::oidn_device_type::CPU:
                        oidn_opt.device = oidn_stage::device_type::CPU;
                        break;
                    case options::oidn_device_type::CUDA:
                        oidn_opt.device = oidn_stage::device_type::CUDA;
                        break;
                    }
                    switch(opt.oidn.quality)
                    {
                    case options::oidn_quality::FAST:
                        oidn_opt.filter_quality = oidn_stage::quality::FAST;
                        break;
                    case options::oidn_quality::BALANCED:
                        oidn_opt.filter_quality =
                            oidn_stage::quality::BALANCED;
                        break;
                    case options::oidn_quality::HIGH:
                        oidn_opt.filter_quality = oidn_stage::quality::HIGH;
                        break;
                    }
                    re_opt.oidn_options = oidn_opt;
#else
                    throw std::runtime_error(
                        "This tauray build was configured without OIDN support."
                    );
#endif
                }

                switch(opt.restir.demodulated_output)
                {
                case options::restir_demodulated_output_mode::ON:
                    re_opt.demodulated_output = true;
                    break;
                case options::restir_demodulated_output_mode::OFF:
                    re_opt.demodulated_output = false;
                    break;
                case options::restir_demodulated_output_mode::AUTO:
                    re_opt.demodulated_output =
                        re_opt.svgf_options.has_value() ||
                        (re_opt.wskp_options.has_value() &&
                         opt.wskp_input == options::wskp_input_mode::RENDERER_DEFAULT);
#ifdef TAURAY_ENABLE_NRD
                    re_opt.demodulated_output = re_opt.demodulated_output ||
                        re_opt.nrd_options.has_value();
#endif
                    break;
                }

                if(re_opt.svgf_options && !re_opt.demodulated_output)
                    throw std::runtime_error(
                        "SVGF requires --restir.demodulated-output=on."
                    );
#ifdef TAURAY_ENABLE_NRD
                if(re_opt.nrd_options && !re_opt.demodulated_output)
                    throw std::runtime_error(
                        "NRD requires --restir.demodulated-output=on."
                    );
#endif
                if(opt.denoiser == options::denoiser_type::OIDN &&
                   re_opt.demodulated_output)
                    throw std::runtime_error(
                        "OIDN requires full linear HDR beauty; use "
                        "--restir.demodulated-output=off (or auto)."
                    );
                if(re_opt.mrwskp_options && re_opt.demodulated_output)
                    throw std::runtime_error(
                        "MR-WSKP requires full linear HDR beauty; use "
                        "--restir.demodulated-output=off (or auto)."
                    );
                if(re_opt.wskp_options)
                {
                    const bool renderer_default = opt.wskp_input ==
                        options::wskp_input_mode::RENDERER_DEFAULT;
                    if(renderer_default != re_opt.demodulated_output)
                        throw std::runtime_error(
                            "WSKP renderer-default requires "
                            "--restir.demodulated-output=on; radiance-albedo, "
                            "bmfr-albedo-removed and strict-irradiance require off."
                        );
                }

                return new restir_renderer(ctx, re_opt);
            }
        case options::STEREO_RESTIR_V21:
            {
                const bool grid_stereo = opt.stereo_camera_replay.empty() &&
                    opt.camera_grid.w == 2 && opt.camera_grid.h == 1 &&
                    abs(opt.camera_grid.y) <= 1e-7f &&
                    abs(opt.camera_grid_roll) <= 1e-7f;
                const bool replay_stereo =
                    !opt.stereo_camera_replay.empty() &&
                    !opt.stereo_camera_replay_center;
                if(opt.headless == "" || opt.headful ||
                   (!grid_stereo && !replay_stereo) ||
                   !opt.spatial_reprojection.empty())
                {
                    throw std::runtime_error(
                        "Stereo ReSTIR PT v2.1 requires offline headless "
                        "two-eye camera-grid or stereo-camera-replay input "
                        "with no viewport reordering"
                    );
                }
                if((opt.denoiser != options::denoiser_type::NONE &&
                    opt.denoiser != options::denoiser_type::WSKP) ||
                   opt.accumulation)
                {
                    throw std::runtime_error(
                        "Stereo ReSTIR PT v2.1 supports only WSKP denoising "
                        "and does not support accumulation"
                    );
                }
                if(opt.restir.shift_mapping_type != restir_stage::HYBRID_SHIFT)
                {
                    throw std::runtime_error(
                        "Stereo ReSTIR PT v2.1 requires "
                        "--restir.shift-mapping-type=hybrid-shift"
                    );
                }
                if(opt.restir.passes < 1)
                {
                    throw std::runtime_error(
                        "Stereo ReSTIR PT v2.1 requires at least one native ReSTIR pass"
                    );
                }

                stereo_restir_v21_renderer::options re_opt;
                re_opt.scene_options = scene_options;
                re_opt.tonemap_options = tonemap;
                re_opt.sm_filter = sm_filter;
                re_opt.restir_options.sampling_weights = sampling_weights;
                re_opt.restir_options.max_bounces = max(opt.max_ray_depth-1, 1);
                re_opt.restir_options.regularization_gamma = opt.regularization;
                re_opt.restir_options.max_confidence = opt.restir.max_confidence;
                re_opt.restir_options.temporal_reuse = opt.restir.temporal_reuse;
                re_opt.restir_options.canonical_samples = opt.restir.canonical_samples;
                re_opt.restir_options.spatial_samples = opt.restir.spatial_samples;
                re_opt.restir_options.opaque_only = opt.restir.opaque_only;
                re_opt.restir_options.spatial_sample_oriented_disk =
                    opt.restir.sample_spatial_disk;
                re_opt.restir_options.shift_map = restir_stage::HYBRID_SHIFT;
                re_opt.restir_options.passes = opt.restir.passes;
                re_opt.restir_options.reconnection_scale = opt.restir.reconnection_scale;
                re_opt.restir_options.max_spatial_search_radius =
                    opt.restir.max_search_radius;
                re_opt.restir_options.min_spatial_search_radius =
                    opt.restir.min_search_radius;
                re_opt.restir_options.assume_unchanged_material =
                    opt.restir.assume_unchanged_material;
                re_opt.restir_options.assume_unchanged_acceleration_structures =
                    opt.restir.assume_unchanged_acceleration_structures;
                re_opt.restir_options.assume_unchanged_reconnection_radiance =
                    opt.restir.assume_unchanged_reconnection_radiance;
                re_opt.restir_options.assume_unchanged_temporal_visibility =
                    opt.restir.assume_unchanged_temporal_visibility;
                re_opt.restir_options.rng_seed = uint32_t(opt.rng_seed);
                re_opt.stereo_reuse = opt.stereo_restir_v21.stereo_reuse;
                re_opt.stats_output = opt.stereo_restir_v21.stats_output;
                re_opt.status_output = opt.stereo_restir_v21.status_output;
                re_opt.global_seed = uint32_t(opt.rng_seed);
                re_opt.recentering_distance = opt.camera_recentering_distance;

                if(opt.stereo_oidn.capture_directory.empty() &&
                   (!opt.stereo_oidn.capture_frames.empty() ||
                    opt.stereo_oidn.capture_center))
                {
                    throw std::runtime_error(
                        "--stereo-oidn.capture-directory is required when "
                        "--stereo-oidn.capture-frames or "
                        "--stereo-oidn.capture-center is set"
                    );
                }
                if(!opt.stereo_oidn.capture_directory.empty())
                {
                    stereo_oidn_capture_stage::options capture_opt;
                    capture_opt.output_directory =
                        opt.stereo_oidn.capture_directory;
                    capture_opt.selected_frames = parse_capture_frames(
                        opt.stereo_oidn.capture_frames,
                        "--stereo-oidn.capture-frames"
                    );
                    capture_opt.capture_center =
                        opt.stereo_oidn.capture_center;
                    capture_opt.stereo_reuse = re_opt.stereo_reuse;
                    capture_opt.temporal_reuse =
                        re_opt.restir_options.temporal_reuse;
                    capture_opt.wskp_enabled =
                        opt.denoiser == options::denoiser_type::WSKP;
                    capture_opt.taa_enabled = opt.taa.sequence_length > 1;
                    capture_opt.global_seed = re_opt.global_seed;
                    capture_opt.max_bounces =
                        re_opt.restir_options.max_bounces;
                    capture_opt.canonical_samples =
                        re_opt.restir_options.canonical_samples;
                    capture_opt.spatial_samples =
                        re_opt.restir_options.spatial_samples;
                    capture_opt.native_passes =
                        re_opt.restir_options.passes;
                    capture_opt.recentering_distance =
                        re_opt.recentering_distance;
                    capture_opt.shift_mapping = "hybrid-shift";
                    if(opt.stereo_camera_replay_runtime.active)
                    {
                        capture_opt.camera_sequence_path =
                            opt.stereo_camera_replay_runtime.source_path;
                        capture_opt.camera_sequence_schema =
                            opt.stereo_camera_replay_runtime.schema;
                        capture_opt.camera_rig_id =
                            opt.stereo_camera_replay_runtime.rig_id;
                        capture_opt.camera_trajectory_id =
                            opt.stereo_camera_replay_runtime.trajectory_id;
                        capture_opt.camera_sequence_selected_frame =
                            opt.stereo_camera_replay_frame;
                        capture_opt.camera_sequence_frame_ids =
                            opt.stereo_camera_replay_runtime.frame_ids;
                        capture_opt.camera_sequence_scene_times =
                            opt.stereo_camera_replay_runtime.scene_times;
                    }
                    re_opt.capture_options = capture_opt;
                }

                if(opt.denoiser == options::denoiser_type::WSKP)
                    re_opt.wskp_options = get_wskp_options();

                if(opt.taa.sequence_length > 1)
                    re_opt.taa_options = taa;

                return new stereo_restir_v21_renderer(ctx, re_opt);
            }
#ifdef TAURAY_ENABLE_LEGACY_STEREO
        case options::STEREO_RESTIR:
            {
                stereo_restir_renderer::options re_opt;
                re_opt.scene_options = scene_options;
                re_opt.tonemap_options = tonemap;
                re_opt.sh_options = sh;
                re_opt.sh_options.max_ray_depth = 4;
                re_opt.sm_filter = sm_filter;
                re_opt.restir_options.sampling_weights = sampling_weights;
                re_opt.restir_options.max_bounces = opt.max_ray_depth-1;
                re_opt.restir_options.regularization_gamma = opt.regularization;
                re_opt.restir_options.max_confidence = opt.restir.max_confidence;
                re_opt.restir_options.temporal_reuse = opt.restir.temporal_reuse;
                re_opt.restir_options.canonical_samples = opt.restir.canonical_samples;
                re_opt.restir_options.spatial_samples = opt.restir.spatial_samples;
                re_opt.restir_options.opaque_only = opt.restir.opaque_only;
                re_opt.restir_options.spatial_sample_oriented_disk = opt.restir.sample_spatial_disk;
                re_opt.restir_options.shift_map =
                    static_cast<stereo_restir_stage::shift_mapping_type>(
                        opt.restir.shift_mapping_type
                    );
                re_opt.restir_options.passes = opt.restir.passes;
                re_opt.restir_options.reconnection_scale = opt.restir.reconnection_scale;
                re_opt.restir_options.max_spatial_search_radius = opt.restir.max_search_radius;
                re_opt.restir_options.min_spatial_search_radius = opt.restir.min_search_radius;
                re_opt.restir_options.assume_unchanged_material = opt.restir.assume_unchanged_material;
                re_opt.restir_options.assume_unchanged_acceleration_structures = opt.restir.assume_unchanged_acceleration_structures;
                re_opt.restir_options.assume_unchanged_reconnection_radiance = opt.restir.assume_unchanged_reconnection_radiance;
                re_opt.restir_options.assume_unchanged_temporal_visibility = opt.restir.assume_unchanged_temporal_visibility;

                if(opt.taa.sequence_length > 1)
                    re_opt.taa_options = taa;

                if (opt.denoiser == options::denoiser_type::SVGF)
                {
                    svgf_stage::options svgf_opt{};
                    svgf_opt.atrous_diffuse_iters = opt.svgf.atrous_diffuse_iter;
                    svgf_opt.atrous_spec_iters = opt.svgf.atrous_spec_iter;
                    svgf_opt.atrous_kernel_radius = opt.svgf.atrous_kernel_radius;
                    svgf_opt.sigma_l = opt.svgf.sigma_l;
                    svgf_opt.sigma_n = opt.svgf.sigma_n;
                    svgf_opt.sigma_z = opt.svgf.sigma_z;
                    svgf_opt.temporal_alpha_color = opt.svgf.min_alpha_color;
                    svgf_opt.temporal_alpha_moments = opt.svgf.min_alpha_moments;
                    re_opt.svgf_options = svgf_opt;
                }

                return new stereo_restir_renderer(ctx, re_opt);
            }
        case options::STEREO_RESTIR_V2:
            {
                stereo_restir_v2_renderer::options re_opt;
                re_opt.scene_options = scene_options;
                re_opt.tonemap_options = tonemap;
                re_opt.sh_options = sh;
                re_opt.sh_options.max_ray_depth = 4;
                re_opt.sm_filter = sm_filter;
                re_opt.restir_options.sampling_weights = sampling_weights;
                re_opt.restir_options.max_bounces = opt.max_ray_depth-1;
                re_opt.restir_options.regularization_gamma = opt.regularization;
                re_opt.restir_options.max_confidence = opt.restir.max_confidence;
                re_opt.restir_options.temporal_reuse = opt.restir.temporal_reuse;
                re_opt.restir_options.canonical_samples = opt.restir.canonical_samples;
                re_opt.restir_options.spatial_samples = opt.restir.spatial_samples;
                re_opt.restir_options.opaque_only = opt.restir.opaque_only;
                re_opt.restir_options.spatial_sample_oriented_disk = opt.restir.sample_spatial_disk;
                re_opt.restir_options.shift_map =
                    static_cast<stereo_restir_v2_native_stage::shift_mapping_type>(
                        opt.restir.shift_mapping_type
                    );
                re_opt.restir_options.passes = opt.restir.passes;
                re_opt.restir_options.reconnection_scale = opt.restir.reconnection_scale;
                re_opt.restir_options.max_spatial_search_radius = opt.restir.max_search_radius;
                re_opt.restir_options.min_spatial_search_radius = opt.restir.min_search_radius;
                re_opt.restir_options.assume_unchanged_material = opt.restir.assume_unchanged_material;
                re_opt.restir_options.assume_unchanged_acceleration_structures = opt.restir.assume_unchanged_acceleration_structures;
                re_opt.restir_options.assume_unchanged_reconnection_radiance = opt.restir.assume_unchanged_reconnection_radiance;
                re_opt.restir_options.assume_unchanged_temporal_visibility = opt.restir.assume_unchanged_temporal_visibility;
                re_opt.fusion_options.stereo_reuse =
                    opt.stereo_restir_v2.stereo_reuse;
                switch(opt.stereo_restir_v2.reconnection_criterion)
                {
                case options::STEREO_RESTIR_V2_LEGACY_HYBRID:
                    re_opt.fusion_options.reconnect =
                        stereo_restir_v2_fusion_stage::LEGACY_HYBRID;
                    break;
                default:
                    throw std::runtime_error(
                        "Unsupported Stereo ReSTIR v2 reconnection criterion"
                    );
                }

                if(opt.taa.sequence_length > 1)
                    re_opt.taa_options = taa;

                if (opt.denoiser == options::denoiser_type::SVGF)
                {
                    svgf_stage::options svgf_opt{};
                    svgf_opt.atrous_diffuse_iters = opt.svgf.atrous_diffuse_iter;
                    svgf_opt.atrous_spec_iters = opt.svgf.atrous_spec_iter;
                    svgf_opt.atrous_kernel_radius = opt.svgf.atrous_kernel_radius;
                    svgf_opt.sigma_l = opt.svgf.sigma_l;
                    svgf_opt.sigma_n = opt.svgf.sigma_n;
                    svgf_opt.sigma_z = opt.svgf.sigma_z;
                    svgf_opt.temporal_alpha_color = opt.svgf.min_alpha_color;
                    svgf_opt.temporal_alpha_moments = opt.svgf.min_alpha_moments;
                    re_opt.svgf_options = svgf_opt;
                }

                return new stereo_restir_v2_renderer(ctx, re_opt);
            }
#endif
        };
    }
    return nullptr;
}

std::vector<entity> generate_cameras(entity cam_id, scene& s, options& opt, bool enable_by_default)
{
    if(
        opt.camera_grid.w * opt.camera_grid.h <= 1 &&
        opt.camera_offset == vec3(0)
    ) return {};

    float width = (opt.camera_grid.w-1)*opt.camera_grid.x;
    float height = (opt.camera_grid.h-1)*opt.camera_grid.y;

    transformable& tracked = *s.get<transformable>(cam_id);
    camera& parent_cam = *s.get<camera>(cam_id);

    vec2 fov = vec2(parent_cam.get_hfov(), parent_cam.get_vfov());
    vec2 tfov = tan(glm::radians(fov) * 0.5f);

    quat grid_rotation = tr::angleAxis(
        glm::radians(opt.camera_grid_roll),
        vec3(0.0f, 0.0f, 1.0f)
    );

    std::vector<entity> res;
    for(int y = 0; y < opt.camera_grid.h; ++y)
    for(int x = 0; x < opt.camera_grid.w; ++x)
    {
        transformable cam_transform(&tracked);
        camera cam;
        cam.copy_projection(parent_cam);
        vec3 grid_pos = grid_rotation * vec3(
            -width*0.5f + x*opt.camera_grid.x,
            height*0.5f - y*opt.camera_grid.y,
            0
        );
        vec2 pan = -vec2(grid_pos.x, grid_pos.y)/(tfov * opt.camera_recentering_distance);
        cam_transform.set_position(grid_pos + opt.camera_offset);
        cam.set_pan(pan);
        res.push_back(s.add(
            std::move(cam),
            std::move(cam_transform),
            camera_metadata{enable_by_default, int(res.size()), false}
        ));
    }

    if(res.size() != 0)
        s.get<camera_metadata>(cam_id)->enabled = false;

    return res;
}

void show_stats(scene& s, options& opt)
{
    if(!opt.scene_stats)
        return;

    std::cout << "\nScene statistics: \n";

    std::set<const mesh*> meshes;
    s.foreach([&](model& mod){
        for(const model::vertex_group& vg: mod)
            meshes.insert(vg.m);
    });
    std::cout << "Number of unique meshes = " << meshes.size() << std::endl;
    std::cout << "Number of mesh instances = " << get_instance_count(s) << std::endl;
    //std::cout << "Number of BLASes (depends on settings) = " << sd.s->get_blas_group_count() << std::endl;

    //Calculating the number of triangles and dynamic objects
    uint32_t triangle_count = 0;
    uint32_t dyn_obj_count = 0;
    s.foreach([&](transformable& t, model& mod){
        for(auto& group: mod)
            triangle_count += group.m->get_indices().size() / 3;
        dyn_obj_count += t.is_static() ? 0:1;
    });
    std::cout << "Number of triangles = " << triangle_count << std::endl;

    uint32_t objects_count = s.count<model>();
    std::cout << "\nNumber of objects = " <<  objects_count << std::endl;
    std::cout << "Static objects = " << objects_count - dyn_obj_count << std::endl;
    std::cout << "Dynamic objects = " << dyn_obj_count << std::endl;

    std::cout << "\nNumber of textures = " << get_sampler_count(s) << std::endl;
    std::cout << "Number of point lights = " << s.count<point_light>() << std::endl;
    std::cout << "Number of spot lights = " << s.count<spotlight>() << std::endl;

    opt.scene_stats = false;
}

void interactive_viewer(context& ctx, scene_data& sd, options& opt)
{
    scene& s = *sd.s;
    load_balancer lb(ctx, opt.workload);

    entity cam_id = INVALID_ENTITY;
    s.foreach([&](entity id, transformable& cam_t, animated* cam_a, camera_metadata& md){
        if(md.enabled)
        {
            cam_id = id;
            cam_t.set_parent(nullptr, true);
            if(cam_a)
                cam_a->stop();
        }
    });

    transformable* cam = s.get<transformable>(cam_id);

    std::vector<entity> cameras = generate_cameras(cam_id, s, opt, false);
    if(cameras.size() != 0)
        s.get<camera_metadata>(cameras[0])->enabled = true;

    std::unique_ptr<renderer> rr;

    float speed = 1.0f;
    vec3 euler = cam->get_orientation_euler();
    float pitch = euler.x;
    float yaw = euler.y;
    float roll = euler.z;
    float sensitivity = 0.2;
    bool paused = false;
    int camera_index = 0;
    throttler throttle(opt.throttle);

    openxr* xr = dynamic_cast<openxr*>(&ctx);
    if(xr)
    {
        // In VR mode, create a clean XR origin that inherits only the
        // scene camera position, not its artist-authored orientation or
        // scaling. OpenXR poses are already relative to the runtime-selected
        // reference space, so applying them under this origin maps HMD
        // tracking directly into the app's world-space basis.
        // Using the scene camera as the reference frame would also multiply
        // the HMD pose by the scene camera transform, which can make head
        // tracking feel rotated or disconnected from the scene.
        entity vr_origin = s.add(transformable());
        transformable* vr_ref = s.get<transformable>(vr_origin);
        // Start at the scene camera position for convenience.
        vr_ref->set_position(cam->get_global_position());
        xr->setup_xr_surroundings(s, vr_ref);
        sensitivity = 0;
    }

    if(looking_glass* lkg = dynamic_cast<looking_glass*>(&ctx))
    {
        cameras.clear();
        lkg->setup_cameras(s, cam);
    }

    s.foreach([&](camera_metadata& md){
        md.actively_rendered = opt.spatial_reprojection.count(md.index);
    });
    set_camera_jitter(s, get_camera_jitter_sequence(opt.taa.sequence_length, ctx.get_size()));

    std::chrono::steady_clock::time_point start =
        std::chrono::steady_clock::now();
    float delta = 0.0f;
    bool focused = true;
    bool camera_locked = false;
    bool recreate_renderer = true;
    bool crash_on_exception = true;
    bool camera_moved = false;
    bool has_events = SDL_WasInit(SDL_INIT_EVENTS);

    ivec3 camera_movement = ivec3(0);
    std::string command_line;
    while(opt.running)
    {
        camera_moved = false;
        if(nonblock_getline(command_line))
        {
            if(parse_command(command_line.c_str(), opt))
            {
                set_camera_params(opt, s);
                recreate_renderer = true;
                camera_moved = true;
            }
        }

        if(recreate_renderer)
        {
            try
            {
                set_camera_jitter(s, get_camera_jitter_sequence(opt.taa.sequence_length, ctx.get_size()));
                rr.reset(create_renderer(ctx, opt, s));
                rr->set_scene(&s);
                ctx.set_displaying(false);
                for(int i = 0; i < opt.warmup_frames; ++i)
                    if(!opt.skip_render) rr->render();
                ctx.set_displaying(true);
            }
            catch(std::runtime_error& err)
            {
                if(crash_on_exception) throw err;
                else TR_ERR(err.what());
            }
            show_stats(s, opt);

            recreate_renderer = false;
        }

        SDL_Event event;

        while(has_events && SDL_PollEvent(&event)) switch(event.type)
        {
        case SDL_QUIT:
            opt.running = false;
            break;
        case SDL_KEYDOWN:
        case SDL_KEYUP:
            if(event.type == SDL_KEYDOWN)
            {
                if(event.key.keysym.sym == SDLK_ESCAPE) opt.running = false;
                if(event.key.keysym.sym == SDLK_RETURN) paused = !paused;
                if(event.key.keysym.sym == SDLK_PAGEUP)
                {
                    camera_index++;
                    camera_moved = true;
                }
                if(event.key.keysym.sym == SDLK_PAGEDOWN)
                {
                    camera_index--;
                    camera_moved = true;
                }
                if(event.key.keysym.sym == SDLK_t && !opt.timing)
                    ctx.get_timing().print_last_trace(opt.trace);
                if(event.key.keysym.sym == SDLK_0)
                {
                    // Full camera reset, for when you get lost ;)
                    cam->set_global_position();
                    cam->set_global_orientation();
                    camera_moved = true;
                }
                if(event.key.keysym.sym == SDLK_F1)
                {
                    camera_locked = !camera_locked;
                    SDL_SetWindowGrab(SDL_GetWindowFromID(event.key.windowID), (SDL_bool)!camera_locked);
                    SDL_SetRelativeMouseMode((SDL_bool)!camera_locked);
                }
                if(event.key.keysym.sym == SDLK_F5)
                {
                    shader_source::clear_binary_cache();
                    rr.reset();
                    recreate_renderer = true;
                    crash_on_exception = false;
                }
            }
            if(event.key.repeat == SDL_FALSE)
            {
                int direction = event.type == SDL_KEYDOWN ? 1 : -1;
                if(event.key.keysym.scancode == SDL_SCANCODE_W)
                    camera_movement.z -= direction;
                if(event.key.keysym.scancode == SDL_SCANCODE_S)
                    camera_movement.z += direction;
                if(event.key.keysym.scancode == SDL_SCANCODE_A)
                    camera_movement.x -= direction;
                if(event.key.keysym.scancode == SDL_SCANCODE_D)
                    camera_movement.x += direction;
                if(event.key.keysym.scancode == SDL_SCANCODE_LSHIFT)
                    camera_movement.y -= direction;
                if(event.key.keysym.scancode == SDL_SCANCODE_SPACE)
                    camera_movement.y += direction;
            }
            break;
        case SDL_MOUSEWHEEL:
            if(event.wheel.y != 0)
                speed *= pow(1.1, event.wheel.y);
            break;
        case SDL_MOUSEMOTION:
            if(focused && !camera_locked)
            {
                pitch = std::clamp(
                    pitch-event.motion.yrel*sensitivity, -90.0f, 90.0f
                );
                yaw -= event.motion.xrel*sensitivity;
                roll = 0;
                camera_moved = true;
            }
            break;
        case SDL_WINDOWEVENT:
            if(event.window.event == SDL_WINDOWEVENT_FOCUS_LOST)
                focused = false;
            if(event.window.event == SDL_WINDOWEVENT_FOCUS_GAINED)
                focused = true;
            break;
        }

        if(ctx.init_frame())
            break;

        if(cameras.size() != 0)
        {
            s.get<camera_metadata>(cameras[camera_index])->enabled = false;
            while(camera_index < 0) camera_index += cameras.size();
            camera_index %= cameras.size();
            s.get<camera_metadata>(cameras[camera_index])->enabled = true;
        }

        if(!camera_locked)
        {
            camera_movement = clamp(camera_movement, ivec3(-1), ivec3(1));
            if(camera_movement != ivec3(0))
                camera_moved = true;
            cam->translate_local(vec3(camera_movement)*delta*speed);
            cam->set_orientation(pitch, yaw, roll);
        }

        if(camera_moved || !opt.accumulation || xr)
        {
            // With this commented line, sample counter restarts whenever the
            // camera moves. This makes the noise pattern look still when
            // moving, which may be unwanted, but could provide lower noise
            // with some samplers in the future.
            // In VR mode, the HMD pose updates the camera every frame through
            // update_xr_views() which bypasses the camera_moved flag, so we
            // must always reset accumulation to avoid ghosting.
            //if(rr) rr->reset_accumulation(opt.accumulation);
            if(rr) rr->reset_accumulation(false);
        }

        update(s, paused || !opt.animation_flag ? 0 : delta * 1000000);

        try
        {
            if(rr) rr->render();
            else
            {
                ctx.end_frame(ctx.begin_frame());
            }
        }
        catch(vk::OutOfDateKHRError& e)
        {
            rr.reset();
            if(window* win = dynamic_cast<window*>(&ctx))
                win->recreate_swapchains();
            else if(openxr* xr = dynamic_cast<openxr*>(&ctx))
                xr->recreate_swapchains();
            else if(looking_glass* lkg = dynamic_cast<looking_glass*>(&ctx))
                lkg->recreate_swapchains();
            else break;
            // Renderer-owned G-buffers and temporal histories, including NRD,
            // are sized to the swapchain. Recreate them on the next loop.
            recreate_renderer = true;
        }
        if(opt.timing) ctx.get_timing().print_last_trace(opt.trace);

        throttle.step();
        if(rr) lb.update(*rr);

        auto end = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = end-start;
        delta = elapsed.count();
        start = end;
    }

    // Ensure everything is finished before going to destructors.
    ctx.sync();
}

void replay_viewer(context& ctx, scene_data& sd, options& opt)
{
    scene& s = *sd.s;
    load_balancer lb(ctx, opt.workload);

    entity cam_id = INVALID_ENTITY;
    s.foreach([&](entity id, camera_metadata& md){
        if(md.enabled) cam_id = id;
    });

    transformable* cam = s.get<transformable>(cam_id);

    if(!opt.camera_replay.empty() && !opt.stereo_camera_replay.empty())
        throw std::runtime_error(
            "--camera-replay and --stereo-camera-replay are mutually exclusive"
        );
    if(opt.stereo_camera_replay.empty() &&
       (opt.stereo_camera_replay_frame >= 0 ||
        opt.stereo_camera_replay_center))
        throw std::runtime_error(
            "--stereo-camera-replay-frame/center requires "
            "--stereo-camera-replay"
        );

    std::optional<stereo_camera_replay_data> stereo_camera_replay;
    if(!opt.stereo_camera_replay.empty())
    {
        if(opt.camera_grid.w != 1 || opt.camera_grid.h != 1 ||
           opt.camera_offset != vec3(0) ||
           abs(opt.camera_grid_roll) > 1e-7f)
            throw std::runtime_error(
                "--stereo-camera-replay cannot be combined with camera-grid, "
                "camera-offset or camera-grid-roll"
            );
        stereo_camera_replay =
            load_stereo_camera_replay(opt.stereo_camera_replay);
        if(opt.stereo_camera_replay_frame >=
           int(stereo_camera_replay->frames.size()))
            throw std::runtime_error(
                "--stereo-camera-replay-frame exceeds the replay length"
            );
        const size_t initial_frame = opt.stereo_camera_replay_frame >= 0 ?
            size_t(opt.stereo_camera_replay_frame) : 0;
        if(opt.stereo_camera_replay_center &&
           !stereo_camera_replay->frames[initial_frame].center)
            throw std::runtime_error(
                "--stereo-camera-replay-center requires explicit center "
                "matrices in the replay"
            );

        opt.stereo_camera_replay_runtime.active = true;
        opt.stereo_camera_replay_runtime.schema = stereo_camera_replay->schema;
        opt.stereo_camera_replay_runtime.source_path =
            fs::absolute(opt.stereo_camera_replay).lexically_normal().string();
        opt.stereo_camera_replay_runtime.rig_id = stereo_camera_replay->rig_id;
        opt.stereo_camera_replay_runtime.trajectory_id =
            stereo_camera_replay->trajectory_id;
        for(const stereo_camera_replay_frame& frame:
            stereo_camera_replay->frames)
        {
            opt.stereo_camera_replay_runtime.frame_ids.push_back(frame.id);
            opt.stereo_camera_replay_runtime.scene_times.push_back(
                frame.scene_time_seconds
            );
        }
    }

    std::vector<camera_log> camera_logs;
    std::vector<entity> cameras = stereo_camera_replay ?
        create_stereo_camera_replay_cameras(
            s,
            cam_id,
            stereo_camera_replay->frames[
                opt.stereo_camera_replay_frame >= 0 ?
                    size_t(opt.stereo_camera_replay_frame) : 0
            ],
            opt.stereo_camera_replay_center
        ) :
        generate_cameras(cam_id, s, opt, true);
    if(cameras.size() == 0)
    {
        if(openxr* xr = dynamic_cast<openxr*>(&ctx))
            xr->setup_xr_surroundings(s, cam);
        if(looking_glass* lkg = dynamic_cast<looking_glass*>(&ctx))
            lkg->setup_cameras(s, cam);
    }

    s.foreach([&](transformable& t, camera& cam, camera_metadata& md){
        if(md.enabled)
            camera_logs.emplace_back(&t, &cam);
    });

    std::optional<camera_replay_data> camera_replay;
    transformable* replay_transform = nullptr;
    if(!opt.camera_replay.empty())
    {
        size_t enabled_camera_count = 0;
        camera* replay_camera = nullptr;
        s.foreach([&](transformable& t, camera& current, camera_metadata& md){
            if(md.enabled)
            {
                ++enabled_camera_count;
                replay_transform = &t;
                replay_camera = &current;
            }
        });
        if(enabled_camera_count != 1)
        {
            throw std::runtime_error(
                "--camera-replay requires exactly one enabled camera."
            );
        }
        camera_replay = load_camera_replay(opt.camera_replay);
        validate_camera_projection(*replay_camera, camera_replay->projection);
    }

    s.foreach([&](camera_metadata& md){
        md.actively_rendered = opt.spatial_reprojection.count(md.index);
    });
    set_camera_jitter(s, get_camera_jitter_sequence(opt.taa.sequence_length, ctx.get_size()));

    std::unique_ptr<renderer> rr;

    // Ticks in microseconds per update.
    time_ticks update_dt = round(1000000.0/opt.framerate);

    size_t frame_count = opt.frames ? opt.frames : -1;
    bool is_animated = is_playing(s);
    if(!opt.frames && stereo_camera_replay)
        frame_count = opt.stereo_camera_replay_frame >= 0 ?
            1 : stereo_camera_replay->frames.size();
    else if(!opt.frames && camera_replay)
        frame_count = camera_replay->views.size();
    else if(!opt.frames && !is_animated)
        frame_count = 1;
    if(camera_replay && frame_count > camera_replay->views.size())
    {
        throw std::runtime_error(
            "Requested frame count exceeds the camera replay length."
        );
    }
    if(stereo_camera_replay && opt.stereo_camera_replay_frame < 0 &&
       frame_count > stereo_camera_replay->frames.size())
        throw std::runtime_error(
            "Requested frame count exceeds the stereo camera replay length"
        );

    const bool stereo_replay_sequence = stereo_camera_replay &&
        opt.stereo_camera_replay_frame < 0 && frame_count > 1;
    const bool frozen_replay_scene = stereo_camera_replay &&
        opt.stereo_camera_replay_frame >= 0 &&
        stereo_camera_replay->frames[
            size_t(opt.stereo_camera_replay_frame)
        ].scene_time_seconds.has_value();

    if(opt.progress && frame_count != size_t(-1))
    {
        progress_tracker::options popt;
        popt.expected_frame_count = frame_count;
        ctx.get_progress_tracker().begin(popt);
    }

    // Opt-in wall-clock trajectory sampling for sequential live VR recordings.
    const char* motion_log_path = std::getenv("TAURAY_WALL_MOTION_LOG");
    std::ofstream motion_log;
    std::chrono::steady_clock::time_point motion_epoch;
    if(motion_log_path)
    {
        if(!stereo_camera_replay || opt.stereo_camera_replay_frame >= 0)
            throw std::runtime_error("Wall motion requires an unfrozen stereo replay");
        motion_log.open(motion_log_path);
        if(!motion_log) throw std::runtime_error("Cannot open wall motion log");
        motion_log.precision(17);
    }
    for(size_t i = 0; i < frame_count; ++i)
    {
        double motion_elapsed = 0;
        if(motion_log_path && i >= 30)
        {
            const auto now = std::chrono::steady_clock::now();
            if(i == 30) motion_epoch = now;
            motion_elapsed = std::chrono::duration<double>(now-motion_epoch).count();
            if(motion_elapsed >= 10.0) break;
        }
        if(!opt.frames && !stereo_camera_replay &&
           is_animated && !is_playing(s))
            break;

        const stereo_camera_replay_frame* stereo_frame = nullptr;
        if(stereo_camera_replay)
        {
            const size_t source_frame = motion_log_path ?
                std::min(size_t(motion_elapsed*1000), stereo_camera_replay->frames.size()-1) :
                (opt.stereo_camera_replay_frame >= 0 ? size_t(opt.stereo_camera_replay_frame) : i);
            stereo_frame = &stereo_camera_replay->frames[source_frame];
        }

        if(camera_replay && !rr)
            apply_camera_view(*replay_transform, camera_replay->views[i]);
        if(stereo_frame && !rr)
        {
            if(stereo_frame->scene_time_seconds)
                set_animation_time(
                    s,
                    time_ticks(round(*stereo_frame->scene_time_seconds * 1e6))
                );
            apply_stereo_camera_replay_frame(
                s, cameras, *stereo_frame, opt.stereo_camera_replay_center
            );
        }

        if(!rr)
        {
            rr.reset(create_renderer(ctx, opt, s));
            rr->set_scene(&s);
            lb.update(*rr);
            ctx.set_displaying(false);
            for(int i = 0; i < opt.warmup_frames; ++i)
            {
                if(!opt.skip_render)
                {
                    update(s, 0, true);
                    rr->render();
                    lb.update(*rr);
                }
            }
            ctx.set_displaying(true);
        }

        if(ctx.init_frame())
            break;

        // First frame should not update time.
        time_ticks dt = i == 0 ? 0 : update_dt;
        if(stereo_frame && stereo_frame->scene_time_seconds)
            set_animation_time(
                s,
                time_ticks(round(*stereo_frame->scene_time_seconds * 1e6))
            );
        else
            update(s, dt, true);
        if(camera_replay)
            apply_camera_view(*replay_transform, camera_replay->views[i]);
        if(stereo_frame)
            apply_stereo_camera_replay_frame(
                s, cameras, *stereo_frame, opt.stereo_camera_replay_center
            );
        for(camera_log& clog: camera_logs)
            clog.frame(dt);

        try
        {
            if(!opt.skip_render && (int)i >= opt.skip_frames)
            {
                // Static headless renders may use warmup frames to split a
                // large reference sample count into watchdog-safe dispatches.
                // Preserve that explicitly requested accumulation, while
                // keeping animation and camera-replay frames independent.
                if(!opt.accumulation ||
                   (is_animated && !frozen_replay_scene) ||
                   camera_replay || stereo_replay_sequence)
                    rr->reset_accumulation();
                rr->render();
                if(opt.timing) ctx.get_timing().print_last_trace(opt.trace);
            }
        }
        catch(vk::OutOfDateKHRError& e)
        {
            rr.reset();
            if(window* win = dynamic_cast<window*>(&ctx))
                win->recreate_swapchains();
            if(openxr* xr = dynamic_cast<openxr*>(&ctx))
                xr->recreate_swapchains();
            else break;
        }

        if(motion_log_path && i >= 30)
        {
            const double completed = std::chrono::duration<double>(
                std::chrono::steady_clock::now()-motion_epoch).count();
            motion_log << "{\"frame\":" << i << ",\"pose_time_s\":" << motion_elapsed
                       << ",\"complete_time_s\":" << completed << "}\n";
        }
        lb.update(*rr);
    }

    if(opt.camera_log != "")
    {
        for(size_t i = 0; i < camera_logs.size(); ++i)
        {
            std::string filename = opt.camera_log;
            if(camera_logs.size() != 1)
                filename += std::to_string(i);
            camera_logs[i].write(filename+".json");
        }
    }

    // Ensure everything is finished before going to destructors.
    ctx.get_timing().wait_all_frames(opt.timing, opt.trace);
}

void headless_server(context& ctx, scene_data& sd, options& opt)
{
    scene& s = *sd.s;
    std::unique_ptr<renderer> rr(create_renderer(ctx, opt, s));
    rr->set_scene(&s);
    ctx.set_displaying(true);

    throttler throttle(opt.throttle);
    std::chrono::steady_clock::time_point start =
        std::chrono::steady_clock::now();
    float delta = 0.0f;
    while(opt.running)
    {
        if(ctx.init_frame())
            break;

        update(s, delta * 1000000, true);

        rr->reset_accumulation();

        rr->render();

        throttle.step();

        auto end = std::chrono::steady_clock::now();
        std::chrono::duration<double> elapsed = end-start;
        delta = elapsed.count();
        start = end;
    }

    // Ensure everything is finished before going to destructors.
    ctx.sync();
    TR_LOG("Server shutting down.");
}

void run(context& ctx, scene_data& sd, options& opt)
{
    if(opt.display == options::display_type::FRAME_CLIENT)
    {
        frame_client(opt);
    }
    else if(opt.renderer == options::DSHGI_SERVER)
    {
        headless_server(ctx, sd, opt);
    }
    else if(opt.replay)
    {
        replay_viewer(ctx, sd, opt);
    }
    else
    {
        interactive_viewer(ctx, sd, opt);
    }
}

}
