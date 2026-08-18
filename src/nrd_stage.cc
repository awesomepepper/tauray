#include "nrd_stage.hh"

#include "camera.hh"
#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "log.hh"
#include "sampler.hh"
#include "scene.hh"
#include "scene_stage.hh"
#include "shader_source.hh"
#include "texture.hh"
#include "transformable.hh"

#include "NRI.h"
#include "Extensions/NRIHelper.h"
#include "Extensions/NRIRayTracing.h"
#include "Extensions/NRIWrapperVK.h"
#include "NRD.h"
#include "NRDIntegration.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace
{
using namespace tr;

constexpr nrd::Identifier DENOISER_IDENTIFIER = 0;

enum adapter_texture: size_t
{
    NORMAL_ROUGHNESS,
    VIEWZ,
    MOTION,
    NOISY_DIFFUSE,
    NOISY_SPECULAR,
    DENOISED_DIFFUSE,
    DENOISED_SPECULAR,
    VALIDATION,
    ADAPTER_TEXTURE_COUNT
};

struct pack_push_constants
{
    pvec4 jitter;
    pvec4 projection_z;
    pvec4 nrd_params;
    puvec2 size;
    uint32_t flags;
    uint32_t padding;
};
static_assert(sizeof(pack_push_constants) == 64);

struct resolve_push_constants
{
    puvec2 size;
    uint32_t show_validation;
    uint32_t padding;
};
static_assert(sizeof(resolve_push_constants) == 16);

uint64_t get_image_handle(vk::Image image)
{
    VkImage handle = static_cast<VkImage>(image);
#if VK_USE_64_BIT_PTR_DEFINES
    return reinterpret_cast<uint64_t>(handle);
#else
    return static_cast<uint64_t>(handle);
#endif
}

void* get_dispatchable_handle(vk::Instance instance)
{
    return reinterpret_cast<void*>(static_cast<VkInstance>(instance));
}

void* get_dispatchable_handle(vk::PhysicalDevice physical_device)
{
    return reinterpret_cast<void*>(static_cast<VkPhysicalDevice>(physical_device));
}

void* get_dispatchable_handle(vk::Device logical_device)
{
    return reinterpret_cast<void*>(static_cast<VkDevice>(logical_device));
}

void* get_dispatchable_handle(vk::CommandBuffer command_buffer)
{
    return reinterpret_cast<void*>(static_cast<VkCommandBuffer>(command_buffer));
}

nrd::Resource make_nrd_resource(device& dev, const texture& tex)
{
    nrd::Resource resource = {};
    resource.vk.image = get_image_handle(tex.get_image(dev.id));
    resource.vk.format = static_cast<VKEnum>(static_cast<VkFormat>(tex.get_format()));
    resource.state.access = nri::AccessBits::SHADER_RESOURCE_STORAGE;
    resource.state.layout = nri::Layout::GENERAL;
    resource.state.stages = nri::StageBits::COMPUTE_SHADER;
    return resource;
}

void require_nrd_success(nrd::Result result, const char* operation)
{
    if(result != nrd::Result::SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with NRD result " +
            std::to_string(static_cast<uint32_t>(result)));
}

}

namespace tr
{

struct nrd_stage::state
{
    state(
        device& dev,
        scene_stage& scene,
        const gbuffer_target& input,
        uint32_t camera_index,
        const options& opt
    ):
        dev(&dev), scene(&scene), input(input), camera_index(camera_index), opt(opt),
        pack_descriptors(dev), pack_pipeline(dev),
        resolve_descriptors(dev), resolve_pipeline(dev),
        depth_sampler(
            dev,
            vk::Filter::eNearest,
            vk::Filter::eNearest,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerMipmapMode::eNearest,
            1,
            true,
            false,
            false,
            0.0f
        )
    {
        if(!input.color || !input.depth || !input.albedo || !input.material ||
           !input.normal || !input.screen_motion || !input.diffuse ||
           !input.reflection)
        {
            throw std::runtime_error(
                "NRD requires ReSTIR color, depth, albedo, material, normal, "
                "screen motion, diffuse and reflection buffers."
            );
        }
        if(input.color.layer_count != 1)
            throw std::runtime_error("Each NRD stage must target exactly one view layer.");
        const std::array<const render_target*, 8> required_targets = {
            &input.depth,
            &input.albedo,
            &input.material,
            &input.normal,
            &input.screen_motion,
            &input.diffuse,
            &input.reflection,
            &input.color
        };
        for(const render_target* target: required_targets)
        {
            if(target->size != input.color.size || target->layer_count != 1)
                throw std::runtime_error(
                    "NRD ReSTIR inputs must have matching dimensions and "
                    "exactly one visible array layer."
                );
        }
        if(input.depth.format != vk::Format::eD32Sfloat ||
           input.albedo.format != vk::Format::eR16G16B16A16Sfloat ||
           input.material.format != vk::Format::eR8G8B8A8Unorm ||
           input.normal.format != vk::Format::eR16G16Snorm ||
           input.screen_motion.format != vk::Format::eR32G32B32A32Sfloat ||
           input.diffuse.format != vk::Format::eR16G16B16A16Sfloat ||
           input.reflection.format != vk::Format::eR16G16B16A16Sfloat ||
           input.color.format != vk::Format::eR16G16B16A16Sfloat)
        {
            throw std::runtime_error(
                "NRD received a ReSTIR G-buffer format that its adapter does "
                "not support."
            );
        }
        if(input.color.size.x > UINT16_MAX || input.color.size.y > UINT16_MAX)
            throw std::runtime_error("NRD resource dimensions exceed uint16 limits.");
        if(opt.denoising_range <= 0.0f)
            throw std::runtime_error("NRD denoising range must be positive.");

        shader_source pack_source("shader/nrd_pack.comp");
        pack_descriptors.add(pack_source);
        pack_pipeline.init(pack_source, {&pack_descriptors});

        shader_source resolve_source("shader/nrd_resolve.comp");
        resolve_descriptors.add(resolve_source);
        resolve_pipeline.init(resolve_source, {&resolve_descriptors});

        const std::array<vk::Format, ADAPTER_TEXTURE_COUNT> formats = {
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR32Sfloat,
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR16G16B16A16Sfloat,
            vk::Format::eR8G8B8A8Unorm,
        };
        const vk::ImageUsageFlags usage =
            vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eStorage;
        for(size_t i = 0; i < textures.size(); ++i)
        {
            textures[i] = std::make_unique<texture>(
                dev,
                input.color.size,
                1,
                formats[i],
                0,
                nullptr,
                vk::ImageTiling::eOptimal,
                usage,
                vk::ImageLayout::eGeneral,
                vk::SampleCountFlagBits::e1
            );
        }

        const nrd::LibraryDesc& library_desc = *nrd::GetLibraryDesc();
        if(library_desc.versionMajor != NRD_VERSION_MAJOR ||
           library_desc.versionMinor != NRD_VERSION_MINOR ||
           library_desc.versionBuild != NRD_VERSION_BUILD)
        {
            throw std::runtime_error("NRD headers and linked library version differ.");
        }
        if(library_desc.normalEncoding != nrd::NormalEncoding::RGBA16_SNORM ||
           library_desc.roughnessEncoding != nrd::RoughnessEncoding::LINEAR)
        {
            throw std::runtime_error(
                "Tauray NRD adapter requires RGBA16_SNORM normal encoding and "
                "LINEAR roughness encoding."
            );
        }

        const nrd::DenoiserDesc denoiser_desc = {
            DENOISER_IDENTIFIER,
            nrd::Denoiser::RELAX_DIFFUSE_SPECULAR
        };
        nrd::InstanceCreationDesc instance_desc = {};
        instance_desc.denoisers = &denoiser_desc;
        instance_desc.denoisersNum = 1;

        nrd::IntegrationCreationDesc integration_desc = {};
        std::snprintf(
            integration_desc.name,
            sizeof(integration_desc.name),
            "tauray-nrd-d%u-v%u",
            dev.id,
            camera_index
        );
        integration_desc.resourceWidth = static_cast<uint16_t>(input.color.size.x);
        integration_desc.resourceHeight = static_cast<uint16_t>(input.color.size.y);
        integration_desc.queuedFrameNum = MAX_FRAMES_IN_FLIGHT;
        integration_desc.enableWholeLifetimeDescriptorCaching = true;
        integration_desc.autoWaitForIdle = true;

        const nri::QueueFamilyVKDesc queue_family = {
            1,
            nri::QueueType::GRAPHICS,
            dev.graphics_family_index
        };
        const char* device_extensions[] = {
            VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME,
            VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
            VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
            VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME
        };
        nri::DeviceCreationVKDesc device_desc = {};
        device_desc.vkBindingOffsets.sRegister =
            library_desc.spirvBindingOffsets.samplerOffset;
        device_desc.vkBindingOffsets.tRegister =
            library_desc.spirvBindingOffsets.textureOffset;
        device_desc.vkBindingOffsets.bRegister =
            library_desc.spirvBindingOffsets.constantBufferOffset;
        device_desc.vkBindingOffsets.uRegister =
            library_desc.spirvBindingOffsets.storageTextureAndBufferOffset;
        device_desc.vkExtensions.deviceExtensions = device_extensions;
        device_desc.vkExtensions.deviceExtensionNum = uint32_t(
            std::size(device_extensions)
        );
        device_desc.vkInstance = get_dispatchable_handle(dev.ctx->get_vulkan_instance());
        device_desc.vkPhysicalDevice = get_dispatchable_handle(dev.physical);
        device_desc.vkDevice = get_dispatchable_handle(dev.logical);
        device_desc.queueFamilies = &queue_family;
        device_desc.queueFamilyNum = 1;
        device_desc.minorVersion = 2;
        device_desc.enableNRIValidation = dev.ctx->has_validation();

        require_nrd_success(
            integration.RecreateVK(integration_desc, instance_desc, device_desc),
            "NRD Integration::RecreateVK"
        );

        relax_settings.hitDistanceReconstructionMode =
            nrd::HitDistanceReconstructionMode::AREA_3X3;
        relax_settings.diffuseMaxAccumulatedFrameNum = std::min(
            opt.max_history_frames,
            nrd::RELAX_MAX_HISTORY_FRAME_NUM
        );
        relax_settings.specularMaxAccumulatedFrameNum =
            relax_settings.diffuseMaxAccumulatedFrameNum;
        relax_settings.diffuseMaxFastAccumulatedFrameNum = std::min(
            6u,
            relax_settings.diffuseMaxAccumulatedFrameNum
        );
        relax_settings.specularMaxFastAccumulatedFrameNum =
            relax_settings.diffuseMaxFastAccumulatedFrameNum;
        require_nrd_success(
            integration.SetDenoiserSettings(DENOISER_IDENTIFIER, &relax_settings),
            "NRD Integration::SetDenoiserSettings"
        );

        TR_LOG(
            "Initialized NRD RELAX for device ", dev.id,
            ", view ", camera_index,
            " (", input.color.size.x, "x", input.color.size.y,
            ", ", integration.GetTotalMemoryUsageInMb(), " MiB)"
        );
    }

    camera& get_camera(transformable*& transform) const
    {
        tr::scene* current_scene = scene->get_scene();
        if(!current_scene)
            throw std::runtime_error("NRD stage has no scene.");
        std::vector<entity> cameras = get_sorted_cameras(*current_scene);
        if(camera_index >= cameras.size())
            throw std::runtime_error("NRD camera index is out of range.");
        camera* result = current_scene->get<camera>(cameras[camera_index]);
        transform = current_scene->get<transformable>(cameras[camera_index]);
        if(!result || !transform)
            throw std::runtime_error("NRD view is missing camera components.");
        return *result;
    }

    device* dev;
    scene_stage* scene;
    gbuffer_target input;
    uint32_t camera_index;
    options opt;

    push_descriptor_set pack_descriptors;
    compute_pipeline pack_pipeline;
    push_descriptor_set resolve_descriptors;
    compute_pipeline resolve_pipeline;
    sampler depth_sampler;
    std::array<std::unique_ptr<texture>, ADAPTER_TEXTURE_COUNT> textures;

    nrd::RelaxSettings relax_settings = {};
    nrd::Integration integration = {};

    mat4 previous_projection = mat4(1.0f);
    mat4 previous_world_to_view = mat4(1.0f);
    vec2 previous_jitter = vec2(0.0f);
    bool camera_history_valid = false;
    bool clear_history = true;
    bool restart_history = true;
};

nrd_stage::nrd_stage(
    device& dev,
    scene_stage& scene,
    const gbuffer_target& input,
    uint32_t camera_index,
    const options& opt
): single_device_stage(dev),
   data(std::make_unique<state>(dev, scene, input, camera_index, opt))
{
}

nrd_stage::~nrd_stage() = default;

void nrd_stage::reset_accumulation()
{
    data->restart_history = true;
}

void nrd_stage::update(uint32_t frame_index)
{
    clear_commands();

    transformable* camera_transform = nullptr;
    camera& current_camera = data->get_camera(camera_transform);
    const camera::projection_type projection_type =
        current_camera.get_projection_type();
    if(projection_type == camera::EQUIRECTANGULAR)
        throw std::runtime_error("NRD requires a matrix-based camera projection.");

    const mat4 projection = current_camera.get_unjittered_projection_matrix();
    const mat4 world_to_view = inverse(camera_transform->get_global_transform());
    // Tauray currently applies its projection jitter only to perspective
    // cameras. Do not advertise the shared scene jitter sequence for an
    // orthographic camera whose projection and G-buffer are unjittered.
    const vec2 jitter = projection_type == camera::PERSPECTIVE ?
        current_camera.get_jitter() : vec2(0.0f);
    if(!data->camera_history_valid)
    {
        data->previous_projection = projection;
        data->previous_world_to_view = world_to_view;
        data->previous_jitter = jitter;
    }

    nrd::CommonSettings common = {};
    std::memcpy(common.viewToClipMatrix, value_ptr(projection), sizeof(projection));
    std::memcpy(
        common.viewToClipMatrixPrev,
        value_ptr(data->previous_projection),
        sizeof(data->previous_projection)
    );
    std::memcpy(common.worldToViewMatrix, value_ptr(world_to_view), sizeof(world_to_view));
    std::memcpy(
        common.worldToViewMatrixPrev,
        value_ptr(data->previous_world_to_view),
        sizeof(data->previous_world_to_view)
    );
    common.motionVectorScale[0] = 1.0f / float(data->input.color.size.x);
    common.motionVectorScale[1] = 1.0f / float(data->input.color.size.y);
    common.motionVectorScale[2] = 1.0f;
    common.cameraJitter[0] = jitter.x * float(data->input.color.size.x) * 0.5f;
    common.cameraJitter[1] = -jitter.y * float(data->input.color.size.y) * 0.5f;
    common.cameraJitterPrev[0] =
        data->previous_jitter.x * float(data->input.color.size.x) * 0.5f;
    common.cameraJitterPrev[1] =
        -data->previous_jitter.y * float(data->input.color.size.y) * 0.5f;
    common.resourceSize[0] = static_cast<uint16_t>(data->input.color.size.x);
    common.resourceSize[1] = static_cast<uint16_t>(data->input.color.size.y);
    common.resourceSizePrev[0] = common.resourceSize[0];
    common.resourceSizePrev[1] = common.resourceSize[1];
    common.rectSize[0] = common.resourceSize[0];
    common.rectSize[1] = common.resourceSize[1];
    common.rectSizePrev[0] = common.resourceSize[0];
    common.rectSizePrev[1] = common.resourceSize[1];
    common.viewZScale = 1.0f;
    common.denoisingRange = data->opt.denoising_range;
    common.frameIndex = dev->ctx->get_frame_counter();
    common.accumulationMode = data->clear_history ?
        nrd::AccumulationMode::CLEAR_AND_RESTART :
        (data->restart_history ? nrd::AccumulationMode::RESTART :
            nrd::AccumulationMode::CONTINUE);
    common.isMotionVectorInWorldSpace = false;
    common.enableValidation = data->opt.validation;
    common.isHistoryConfidenceAvailable = false;

    data->integration.NewFrame();
    require_nrd_success(
        data->integration.SetCommonSettings(common),
        "NRD Integration::SetCommonSettings"
    );

    vk::CommandBuffer cb = begin_graphics(true);
    const uvec2 workgroups = (data->input.color.size + 15u) / 16u;

    data->pack_pipeline.bind(cb);
    data->pack_descriptors.set_image(dev->id, "in_depth", {{
        data->depth_sampler.get_sampler(dev->id),
        data->input.depth.view,
        vk::ImageLayout::eGeneral
    }});
    data->pack_descriptors.set_image(dev->id, "in_normal", {{{},
        data->input.normal.view, vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "in_material", {{{},
        data->input.material.view, vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "in_screen_motion", {{{},
        data->input.screen_motion.view, vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "in_diffuse", {{{},
        data->input.diffuse.view, vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "in_specular", {{{},
        data->input.reflection.view, vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "out_normal_roughness", {{{},
        data->textures[NORMAL_ROUGHNESS]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "out_viewz", {{{},
        data->textures[VIEWZ]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "out_motion", {{{},
        data->textures[MOTION]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "out_diffuse", {{{},
        data->textures[NOISY_DIFFUSE]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->pack_descriptors.set_image(dev->id, "out_specular", {{{},
        data->textures[NOISY_SPECULAR]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->pack_pipeline.push_descriptors(cb, data->pack_descriptors, 0);

    pack_push_constants pack_pc = {};
    pack_pc.jitter = pvec4(jitter, data->previous_jitter);
    pack_pc.projection_z = pvec4(
        projection[2][2], projection[3][2],
        projection[2][3], projection[3][3]
    );
    pack_pc.nrd_params.w = data->opt.denoising_range;
    pack_pc.size = data->input.color.size;
    if(projection_type == camera::PERSPECTIVE)
        pack_pc.flags |= 1u;
    data->pack_pipeline.push_constants(cb, pack_pc);
    cb.dispatch(workgroups.x, workgroups.y, 1);

    const vk::MemoryBarrier pack_barrier(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
    );
    cb.pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,
        {},
        pack_barrier,
        {},
        {}
    );

    nrd::ResourceSnapshot resources = {};
    resources.restoreInitialState = true;
    resources.SetResource(
        nrd::ResourceType::IN_MV,
        make_nrd_resource(*dev, *data->textures[MOTION])
    );
    resources.SetResource(
        nrd::ResourceType::IN_NORMAL_ROUGHNESS,
        make_nrd_resource(*dev, *data->textures[NORMAL_ROUGHNESS])
    );
    resources.SetResource(
        nrd::ResourceType::IN_VIEWZ,
        make_nrd_resource(*dev, *data->textures[VIEWZ])
    );
    resources.SetResource(
        nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST,
        make_nrd_resource(*dev, *data->textures[NOISY_DIFFUSE])
    );
    resources.SetResource(
        nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST,
        make_nrd_resource(*dev, *data->textures[NOISY_SPECULAR])
    );
    resources.SetResource(
        nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST,
        make_nrd_resource(*dev, *data->textures[DENOISED_DIFFUSE])
    );
    resources.SetResource(
        nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST,
        make_nrd_resource(*dev, *data->textures[DENOISED_SPECULAR])
    );
    resources.SetResource(
        nrd::ResourceType::OUT_VALIDATION,
        make_nrd_resource(*dev, *data->textures[VALIDATION])
    );

    nri::CommandBufferVKDesc command_buffer_desc = {};
    command_buffer_desc.vkCommandBuffer = get_dispatchable_handle(cb);
    command_buffer_desc.queueType = nri::QueueType::GRAPHICS;
    data->integration.DenoiseVK(
        &DENOISER_IDENTIFIER,
        1,
        command_buffer_desc,
        resources
    );

    const vk::MemoryBarrier nrd_barrier(
        vk::AccessFlagBits::eMemoryWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
    );
    cb.pipelineBarrier(
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eComputeShader,
        {},
        nrd_barrier,
        {},
        {}
    );

    data->resolve_pipeline.bind(cb);
    data->resolve_descriptors.set_image(dev->id, "in_depth", {{
        data->depth_sampler.get_sampler(dev->id),
        data->input.depth.view,
        vk::ImageLayout::eGeneral
    }});
    data->resolve_descriptors.set_image(dev->id, "inout_color", {{{},
        data->input.color.view, vk::ImageLayout::eGeneral}});
    data->resolve_descriptors.set_image(dev->id, "in_albedo", {{{},
        data->input.albedo.view, vk::ImageLayout::eGeneral}});
    data->resolve_descriptors.set_image(dev->id, "in_material", {{{},
        data->input.material.view, vk::ImageLayout::eGeneral}});
    data->resolve_descriptors.set_image(dev->id, "denoised_diffuse", {{{},
        data->textures[DENOISED_DIFFUSE]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->resolve_descriptors.set_image(dev->id, "denoised_specular", {{{},
        data->textures[DENOISED_SPECULAR]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->resolve_descriptors.set_image(dev->id, "validation_output", {{{},
        data->textures[VALIDATION]->get_image_view(dev->id),
        vk::ImageLayout::eGeneral}});
    data->resolve_pipeline.push_descriptors(cb, data->resolve_descriptors, 0);

    resolve_push_constants resolve_pc = {};
    resolve_pc.size = data->input.color.size;
    resolve_pc.show_validation = data->opt.validation ? 1u : 0u;
    data->resolve_pipeline.push_constants(cb, resolve_pc);
    cb.dispatch(workgroups.x, workgroups.y, 1);

    end_graphics(cb, frame_index);

    data->previous_projection = projection;
    data->previous_world_to_view = world_to_view;
    data->previous_jitter = jitter;
    data->camera_history_valid = true;
    data->clear_history = false;
    data->restart_history = false;
}

}
