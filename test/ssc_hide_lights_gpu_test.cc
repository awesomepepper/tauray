#include "light.hh"
#include "model.hh"
#include "renderer.hh"
#include "tauray.hh"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace tr
{
renderer* create_renderer(context& ctx, options& opt, scene& s);
}

namespace
{

void configure_fixture(tr::scene& scene)
{
    bool found_light = false;
    scene.foreach([&](
        tr::transformable&,
        tr::point_light& light
    ){
        light.set_radius(0.45f);
        light.set_color(tr::vec3(20.0f, 5.0f, 1.0f));
        found_light = true;
    });
    if(!found_light)
        throw std::runtime_error(
            "The hide-lights fixture contains no point light."
        );

    scene.foreach([&](tr::model& model) {
        for(auto& group: model)
        {
            group.mat.albedo_factor = tr::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            // A bright rear surface makes the primary visibility difference
            // observable regardless of whether direct point-light hits are
            // represented as emission or through the NEE convention.
            group.mat.emission_factor =
                tr::vec3(0.25f, 0.5f, 1.0f);
            group.mat.metallic_factor = 0.0f;
            group.mat.roughness_factor = 1.0f;
        }
    });
}

}

int main(int argc, char** argv) try
{
    if(argc != 4)
    {
        std::cerr
            << "usage: ssc_hide_lights_gpu_test "
            << "<scene> <output-prefix> <hide-lights:0|1>"
            << std::endl;
        return EXIT_FAILURE;
    }
    const bool hide_lights = std::string(argv[3]) == "1";

    tr::options opt;
    opt.renderer = tr::options::SSC;
    opt.scene_paths = {argv[1]};
    opt.width = 65;
    opt.height = 67;
    opt.headless = argv[2];
    opt.filetype = tr::headless::EXR;
    opt.format = tr::headless::RGB32;
    opt.compression = tr::headless::NONE;
    opt.replay = true;
    opt.frames = 4;
    opt.samples_per_pixel = 1;
    opt.max_ray_depth = 2;
    opt.sample_point_lights = 0.0f;
    opt.hide_lights = hide_lights;
    opt.validation = true;
    opt.ssc.debug_stats = true;

    std::unique_ptr<tr::context> ctx(tr::create_context(opt));
    tr::scene_data scene_data = tr::load_scenes(*ctx, opt);
    tr::scene& scene = *scene_data.s;
    configure_fixture(scene);

    std::unique_ptr<tr::renderer> renderer(
        tr::create_renderer(*ctx, opt, scene)
    );
    renderer->set_scene(&scene);
    for(int frame = 0; frame < opt.frames; ++frame)
    {
        if(ctx->init_frame())
            throw std::runtime_error(
                "Headless context stopped during hide-lights test."
            );
        tr::update(scene, 0, true);
        renderer->reset_accumulation();
        renderer->render();
    }
    ctx->sync();
    std::cout
        << "SSC_HIDE_LIGHTS_RENDER hide=" << int(hide_lights)
        << " frames=" << opt.frames
        << std::endl;
    return EXIT_SUCCESS;
}
catch(const std::exception& error)
{
    std::cerr
        << "SSC hide-lights GPU helper failed: " << error.what()
        << std::endl;
    return EXIT_FAILURE;
}
