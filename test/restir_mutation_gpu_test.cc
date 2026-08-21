#include "light.hh"
#include "material.hh"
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

int main(int argc, char** argv) try
{
    if(argc != 4)
    {
        std::cerr
            << "usage: restir_mutation_gpu_test "
            << "<scene> <output-prefix> <accumulation-on|off>\n";
        return EXIT_FAILURE;
    }
    const std::string accumulation_arg = argv[3];
    if(accumulation_arg != "on" && accumulation_arg != "off")
        throw std::invalid_argument("accumulation must be on or off");

    tr::options opt;
    opt.renderer = tr::options::RESTIR;
    opt.scene_paths = {argv[1]};
    opt.width = 64;
    opt.height = 64;
    opt.headless = argv[2];
    opt.filetype = tr::headless::RAW;
    opt.format = tr::headless::RGBA32;
    opt.replay = true;
    opt.frames = 5;
    opt.samples_per_pixel = 1;
    opt.samples_per_pass = 1;
    opt.max_ray_depth = 3;
    opt.validation = true;
    opt.rng_seed = 17;
    opt.accumulation = accumulation_arg == "on";
    opt.tonemap = tr::tonemap_stage::LINEAR;
    opt.film = tr::film_filter::BOX;
    opt.film_radius = 0.5f;
    opt.restir.temporal_reuse = true;

    std::unique_ptr<tr::context> ctx(tr::create_context(opt));
    tr::scene_data scene_data = tr::load_scenes(*ctx, opt);
    tr::scene& scene = *scene_data.s;

    tr::material* emissive_material = nullptr;
    tr::transformable* animated_transform = nullptr;
    scene.foreach([&](tr::transformable& transform, tr::model& model){
        if(animated_transform == nullptr)
            animated_transform = &transform;
        for(size_t i = 0; i < model.group_count(); ++i)
        {
            tr::material& material = model[i].mat;
            if(emissive_material == nullptr &&
               tr::dot(material.emission_factor, material.emission_factor) > 0.0f)
                emissive_material = &material;
        }
    });
    tr::light* mutable_light = nullptr;
    scene.foreach([&](tr::point_light& light){
        if(mutable_light == nullptr) mutable_light = &light;
    });
    if(emissive_material == nullptr || animated_transform == nullptr ||
       mutable_light == nullptr)
        throw std::runtime_error(
            "mutation fixture requires emissive material, model and point light"
        );
    // glTF animation channels make their targets dynamic in the loader. Mark
    // this synthetic target the same way before scene_stage snapshots it.
    animated_transform->set_static(false);

    std::unique_ptr<tr::renderer> renderer(
        tr::create_renderer(*ctx, opt, scene)
    );
    renderer->set_scene(&scene);

    for(int frame = 0; frame < opt.frames; ++frame)
    {
        if(ctx->init_frame())
            throw std::runtime_error("headless context stopped too early");

        if(frame == 2)
        {
            emissive_material->emission_factor *= tr::vec3(0.5f, 0.7f, 0.9f);
            std::cout << "RESTIR_MUTATION kind=material frame=2\n";
        }
        else if(frame == 3)
        {
            mutable_light->set_color(
                mutable_light->get_color() * tr::vec3(0.6f, 0.8f, 0.4f)
            );
            std::cout << "RESTIR_MUTATION kind=light frame=3\n";
        }
        else if(frame == 4)
        {
            animated_transform->translate(tr::vec3(0.05f, 0.0f, 0.0f));
            std::cout << "RESTIR_MUTATION kind=animation-transform frame=4\n";
        }

        tr::update(scene, 0, true);
        renderer->render();
    }
    ctx->sync();
    return EXIT_SUCCESS;
}
catch(const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
