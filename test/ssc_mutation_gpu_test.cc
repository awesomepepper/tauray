#include "environment_map.hh"
#include "light.hh"
#include "material.hh"
#include "model.hh"
#include "renderer.hh"
#include "tauray.hh"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace tr
{
// create_renderer is implemented in tauray.cc. It is intentionally kept out
// of the public application API, but this in-process regression needs the same
// option-to-renderer construction path as the command-line executable.
renderer* create_renderer(context& ctx, options& opt, scene& s);
}

namespace
{

constexpr int WIDTH = 65;
constexpr int HEIGHT = 67;
constexpr int WARMUP_FRAMES = 4;
constexpr int MATERIAL_FRAMES = 4;
constexpr int LIGHT_FRAMES = 4;
constexpr int ENVIRONMENT_FRAMES = 4;
constexpr int TOPOLOGY_FRAMES = 4;
constexpr int REMOVAL_FRAMES = 4;
constexpr int TOTAL_FRAMES =
    WARMUP_FRAMES + MATERIAL_FRAMES +
    LIGHT_FRAMES + ENVIRONMENT_FRAMES +
    TOPOLOGY_FRAMES + REMOVAL_FRAMES;

struct mutation_target
{
    tr::entity id = tr::INVALID_ENTITY;
    tr::model* model = nullptr;
    tr::mesh* mesh = nullptr;
};

mutation_target find_mutation_target(tr::scene& scene)
{
    mutation_target result;
    scene.foreach([&](
        tr::entity id,
        tr::transformable&,
        tr::model& model
    ){
        if(result.model == nullptr && model.group_count() != 0u)
        {
            result.id = id;
            result.model = &model;
            result.mesh = model[0].m;
        }
    });
    return result;
}

void render_frames(
    tr::context& ctx,
    tr::scene& scene,
    tr::renderer& renderer,
    const char* phase,
    int count
){
    for(int i = 0; i < count; ++i)
    {
        if(ctx.init_frame())
            throw std::runtime_error(
                "The headless context stopped before the mutation "
                "regression completed."
            );

        tr::update(scene, 0, true);
        // This is deliberately called every frame to cover Tauray's
        // headless/XR integration contract. SSC must keep its own history.
        renderer.reset_accumulation();
        renderer.render();

        std::cout
            << "SSC_MUTATION_FRAME phase=" << phase
            << " frame=" << ctx.get_frame_counter()
            << std::endl;
    }
}

}

int main(int argc, char** argv) try
{
    if(argc != 4)
    {
        std::cerr
            << "usage: ssc_mutation_gpu_test "
            << "<scene> <output-prefix> <environment-map>"
            << std::endl;
        return EXIT_FAILURE;
    }

    tr::options opt;
    opt.renderer = tr::options::SSC;
    opt.scene_paths = {argv[1]};
    opt.envmap = argv[3];
    opt.width = WIDTH;
    opt.height = HEIGHT;
    opt.headless = argv[2];
    opt.filetype = tr::headless::EXR;
    opt.format = tr::headless::RGB32;
    opt.compression = tr::headless::NONE;
    opt.replay = true;
    opt.frames = TOTAL_FRAMES;
    opt.samples_per_pixel = 1;
    opt.max_ray_depth = 2;
    opt.validation = true;
    opt.ssc.debug_stats = true;

    std::unique_ptr<tr::context> ctx(tr::create_context(opt));
    tr::scene_data scene_data = tr::load_scenes(*ctx, opt);
    tr::scene& scene = *scene_data.s;

    const mutation_target target = find_mutation_target(scene);
    if(target.model == nullptr)
        throw std::runtime_error(
            "The SSC mutation regression scene contains no mesh instance."
        );

    tr::light* target_light = nullptr;
    scene.foreach([&](tr::directional_light& candidate){
        if(target_light == nullptr)
            target_light = &candidate;
    });
    scene.foreach([&](tr::point_light& candidate){
        if(target_light == nullptr)
            target_light = &candidate;
    });
    scene.foreach([&](tr::spotlight& candidate){
        if(target_light == nullptr)
            target_light = &candidate;
    });
    tr::environment_map* target_environment =
        tr::get_environment_map(scene);
    if(target_light == nullptr || target_environment == nullptr)
        throw std::runtime_error(
            "The SSC mutation regression requires a light and an "
            "environment map."
        );

    const size_t initial_instance_count = tr::get_instance_count(scene);
    const size_t removed_group_count = target.model->group_count();
    const float old_roughness =
        (*target.model)[0].mat.roughness_factor;
    const float new_roughness =
        old_roughness < 0.5f ? 0.93f : 0.07f;
    if(std::abs(new_roughness - old_roughness) < 0.1f)
        throw std::runtime_error(
            "The selected roughness mutation is not large enough."
        );

    std::unique_ptr<tr::renderer> renderer(
        tr::create_renderer(*ctx, opt, scene)
    );
    renderer->set_scene(&scene);

    render_frames(
        *ctx, scene, *renderer, "warmup", WARMUP_FRAMES
    );

    (*target.model)[0].mat.roughness_factor = new_roughness;
    const uint32_t material_frame = ctx->get_frame_counter() + 1u;
    std::cout
        << "SSC_MUTATION_EVENT kind=material"
        << " expected_frame=" << material_frame
        << " entity=" << target.id
        << " old_roughness=" << old_roughness
        << " new_roughness=" << new_roughness
        << std::endl;
    render_frames(
        *ctx, scene, *renderer, "material", MATERIAL_FRAMES
    );

    const tr::vec3 old_light_color = target_light->get_color();
    const tr::vec3 new_light_color =
        old_light_color * 0.37f + tr::vec3(0.17f, 0.29f, 0.41f);
    target_light->set_color(new_light_color);
    const uint32_t light_frame = ctx->get_frame_counter() + 1u;
    std::cout
        << "SSC_MUTATION_EVENT kind=light"
        << " expected_frame=" << light_frame
        << std::endl;
    render_frames(
        *ctx, scene, *renderer, "light", LIGHT_FRAMES
    );

    const tr::vec3 old_environment_factor =
        target_environment->get_factor();
    const tr::vec3 new_environment_factor =
        old_environment_factor * tr::vec3(0.31f, 0.53f, 0.79f);
    target_environment->set_factor(new_environment_factor);
    const uint32_t environment_frame =
        ctx->get_frame_counter() + 1u;
    std::cout
        << "SSC_MUTATION_EVENT kind=environment"
        << " expected_frame=" << environment_frame
        << std::endl;
    render_frames(
        *ctx, scene, *renderer, "environment", ENVIRONMENT_FRAMES
    );

    // mesh::refresh_buffers() intentionally changes the mesh identity used as
    // the BLAS cache key. Add a valid duplicate triangle so this covers both
    // a real topology-size change and a stable object address with a new ID.
    ctx->sync();
    std::vector<uint32_t>& indices = target.mesh->get_indices();
    if(indices.size() < 3u)
        throw std::runtime_error(
            "The selected topology target contains no triangle."
    );
    const uint64_t old_mesh_id = target.mesh->get_id();
    const size_t old_index_count = indices.size();
    const std::array<uint32_t, 3> duplicate_triangle = {
        indices[0], indices[1], indices[2]
    };
    indices.insert(
        indices.end(),
        duplicate_triangle.begin(),
        duplicate_triangle.end()
    );
    target.mesh->refresh_buffers();
    const uint64_t new_mesh_id = target.mesh->get_id();
    if(new_mesh_id == old_mesh_id ||
       indices.size() != old_index_count + 3u)
    {
        throw std::runtime_error(
            "The topology mutation did not replace the mesh identity."
        );
    }
    const uint32_t topology_frame =
        ctx->get_frame_counter() + 1u;
    std::cout
        << "SSC_MUTATION_EVENT kind=topology"
        << " expected_frame=" << topology_frame
        << " entity=" << target.id
        << " old_mesh_id=" << old_mesh_id
        << " new_mesh_id=" << new_mesh_id
        << " old_index_count=" << old_index_count
        << " new_index_count=" << indices.size()
        << std::endl;
    render_frames(
        *ctx, scene, *renderer, "topology", TOPOLOGY_FRAMES
    );

    scene.remove(target.id);
    const size_t remaining_instance_count =
        tr::get_instance_count(scene);
    if(
        initial_instance_count < removed_group_count ||
        remaining_instance_count !=
            initial_instance_count - removed_group_count
    ){
        throw std::runtime_error(
            "Removing the selected entity did not remove the expected "
            "number of mesh instances."
        );
    }

    const uint32_t removal_frame = ctx->get_frame_counter() + 1u;
    std::cout
        << "SSC_MUTATION_EVENT kind=remove-instance"
        << " expected_frame=" << removal_frame
        << " entity=" << target.id
        << " removed_groups=" << removed_group_count
        << " remaining_instances=" << remaining_instance_count
        << std::endl;
    render_frames(
        *ctx, scene, *renderer, "removal", REMOVAL_FRAMES
    );

    ctx->sync();
    std::cout
        << "SSC_MUTATION_TEST_PASS frames=" << TOTAL_FRAMES
        << " material_frame=" << material_frame
        << " light_frame=" << light_frame
        << " environment_frame=" << environment_frame
        << " topology_frame=" << topology_frame
        << " removal_frame=" << removal_frame
        << std::endl;
    return EXIT_SUCCESS;
}
catch(const std::exception& error)
{
    std::cerr
        << "SSC mutation GPU test failed: " << error.what()
        << std::endl;
    return EXIT_FAILURE;
}
