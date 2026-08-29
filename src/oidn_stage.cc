#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "oidn_stage.hh"

#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "log.hh"
#include "misc.hh"
#include "sampler.hh"
#include "shader_source.hh"

#include <OpenImageDenoise/oidn.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#undef ERROR
#endif

namespace
{
using namespace tr;

constexpr size_t OIDN_AOV_COUNT = 3;
constexpr size_t OIDN_PIXEL_STRIDE = sizeof(vec4);
constexpr size_t OIDN_TZA_HEADER_SIZE = 12;
constexpr size_t OIDN_MAX_CUSTOM_WEIGHTS_SIZE = 64 * 1024 * 1024;

struct oidn_push_constants
{
    pivec2 size;
};

static_assert(sizeof(oidn_push_constants) <= 128);
static_assert(sizeof(vec4) == 16);

const char* oidn_error_name(oidn::Error error)
{
    switch(error)
    {
    case oidn::Error::None: return "none";
    case oidn::Error::Unknown: return "unknown";
    case oidn::Error::InvalidArgument: return "invalid argument";
    case oidn::Error::InvalidOperation: return "invalid operation";
    case oidn::Error::OutOfMemory: return "out of memory";
    case oidn::Error::UnsupportedHardware: return "unsupported hardware";
    case oidn::Error::Cancelled: return "cancelled";
    }
    return "unrecognized error";
}

std::string take_oidn_error(oidn::DeviceRef& oidn_device)
{
    const char* message = nullptr;
    const oidn::Error error = oidn_device.getError(message);
    if(error == oidn::Error::None)
        return {};

    std::ostringstream result;
    result << oidn_error_name(error);
    if(message && *message)
        result << ": " << message;
    return result.str();
}

void require_oidn_success(
    oidn::DeviceRef& oidn_device,
    const std::string& operation
)
{
    const std::string error = take_oidn_error(oidn_device);
    if(!error.empty())
        throw std::runtime_error(operation + " failed (" + error + ")");
}

oidn::Quality to_oidn_quality(oidn_stage::quality value)
{
    switch(value)
    {
    case oidn_stage::quality::FAST: return oidn::Quality::Fast;
    case oidn_stage::quality::BALANCED: return oidn::Quality::Balanced;
    case oidn_stage::quality::HIGH: return oidn::Quality::High;
    }
    return oidn::Quality::Balanced;
}

const char* quality_name(oidn_stage::quality value)
{
    switch(value)
    {
    case oidn_stage::quality::FAST: return "fast";
    case oidn_stage::quality::BALANCED: return "balanced";
    case oidn_stage::quality::HIGH: return "high";
    }
    return "balanced";
}

std::vector<char> load_oidn_weights(const std::string& path)
{
    if(path.empty()) return {};

    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if(!input)
        throw std::runtime_error(
            "Unable to open OIDN custom weights: " + path
        );

    const std::streampos end = input.tellg();
    if(end < 0)
        throw std::runtime_error(
            "Unable to determine OIDN custom weights size: " + path
        );
    const auto byte_size = static_cast<unsigned long long>(end);
    if(byte_size < OIDN_TZA_HEADER_SIZE)
        throw std::runtime_error(
            "OIDN custom weights are shorter than the TZA header: " + path
        );
    if(byte_size > OIDN_MAX_CUSTOM_WEIGHTS_SIZE ||
       byte_size > std::numeric_limits<size_t>::max())
        throw std::runtime_error(
            "OIDN custom weights exceed the 64 MiB safety limit: " + path
        );

    std::vector<char> result(static_cast<size_t>(byte_size));
    input.seekg(0, std::ios::beg);
    if(!input.read(result.data(), std::streamsize(result.size())))
        throw std::runtime_error(
            "Unable to read all OIDN custom weights: " + path
        );

    return result;
}

bool cuda_interop_disabled_by_environment()
{
#ifdef _WIN32
    char* value = nullptr;
    size_t value_size = 0;
    const bool disabled =
        _dupenv_s(&value, &value_size, "TAURAY_OIDN_DISABLE_CUDA_INTEROP") ==
            0 &&
        value && *value && std::strcmp(value, "0") != 0;
    std::free(value);
    return disabled;
#else
    const char* value = std::getenv("TAURAY_OIDN_DISABLE_CUDA_INTEROP");
    return value && *value && std::strcmp(value, "0") != 0;
#endif
}

#ifdef _WIN32

class win32_handle
{
public:
    explicit win32_handle(HANDLE value = nullptr): value(value) {}

    ~win32_handle()
    {
        if(value)
            CloseHandle(value);
    }

    win32_handle(const win32_handle&) = delete;
    win32_handle& operator=(const win32_handle&) = delete;

    HANDLE get() const { return value; }

private:
    HANDLE value;
};

uint32_t find_device_local_memory_type(device& dev, uint32_t compatible_types)
{
    const vk::PhysicalDeviceMemoryProperties memory =
        dev.physical.getMemoryProperties();
    uint32_t compatible_fallback = UINT32_MAX;
    for(uint32_t i = 0; i < memory.memoryTypeCount; ++i)
    {
        if((compatible_types & (1u << i)) == 0)
            continue;
        if(compatible_fallback == UINT32_MAX)
            compatible_fallback = i;
        if(memory.memoryTypes[i].propertyFlags &
           vk::MemoryPropertyFlagBits::eDeviceLocal)
            return i;
    }
    if(compatible_fallback != UINT32_MAX)
        return compatible_fallback;
    throw std::runtime_error(
        "No Vulkan memory type is compatible with the OIDN external buffer."
    );
}

struct external_buffer
{
    device* dev = nullptr;
    vk::Buffer buffer;
    vk::DeviceMemory memory;
    vk::DeviceSize allocation_size = 0;
    vk::DeviceSize buffer_size = 0;

    external_buffer() = default;
    external_buffer(const external_buffer&) = delete;
    external_buffer& operator=(const external_buffer&) = delete;

    ~external_buffer() { reset(); }

    void create(device& new_dev, vk::DeviceSize requested_size)
    {
        reset();
        dev = &new_dev;
        buffer_size = requested_size;
        try
        {
            const auto handle_type =
                vk::ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
            const vk::BufferUsageFlags usage =
                vk::BufferUsageFlagBits::eStorageBuffer;

            const vk::ExternalBufferProperties external_properties =
                dev->physical.getExternalBufferProperties(
                    vk::PhysicalDeviceExternalBufferInfo({}, usage, handle_type)
                );
            if(!(external_properties.externalMemoryProperties
                     .externalMemoryFeatures &
                 vk::ExternalMemoryFeatureFlagBits::eExportable))
                throw std::runtime_error(
                    "Vulkan opaque Win32 buffers are not exportable."
                );

            vk::ExternalMemoryBufferCreateInfo external_info(handle_type);
            vk::BufferCreateInfo buffer_info(
                {}, requested_size, usage, vk::SharingMode::eExclusive
            );
            buffer_info.pNext = &external_info;
            buffer = dev->logical.createBuffer(buffer_info);

            const vk::MemoryRequirements requirements =
                dev->logical.getBufferMemoryRequirements(buffer);
            allocation_size = requirements.size;
            vk::MemoryDedicatedAllocateInfo dedicated_info({}, buffer);
            vk::ExportMemoryAllocateInfo export_info(
                handle_type, &dedicated_info
            );
            vk::MemoryAllocateInfo allocation_info(
                requirements.size,
                find_device_local_memory_type(*dev, requirements.memoryTypeBits)
            );
            allocation_info.pNext = &export_info;
            memory = dev->logical.allocateMemory(allocation_info);
            dev->logical.bindBufferMemory(buffer, memory, 0);
        }
        catch(...)
        {
            reset();
            throw;
        }
    }

    HANDLE export_handle() const
    {
        const auto get_handle =
            reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(
                static_cast<VkDevice>(dev->logical), "vkGetMemoryWin32HandleKHR"
            ));
        if(!get_handle)
            throw std::runtime_error("vkGetMemoryWin32HandleKHR is unavailable."
            );
        VkMemoryGetWin32HandleInfoKHR info{
            VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
            nullptr,
            static_cast<VkDeviceMemory>(memory),
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT
        };
        HANDLE result = nullptr;
        const VkResult status =
            get_handle(static_cast<VkDevice>(dev->logical), &info, &result);
        if(status != VK_SUCCESS || !result)
            throw std::runtime_error(
                "Unable to export OIDN Vulkan memory (VkResult " +
                std::to_string(int(status)) + ")."
            );
        return result;
    }

    void reset()
    {
        if(!dev)
            return;
        if(buffer)
            dev->logical.destroyBuffer(buffer);
        if(memory)
            dev->logical.freeMemory(memory);
        dev = nullptr;
        buffer = nullptr;
        memory = nullptr;
        allocation_size = 0;
        buffer_size = 0;
    }
};

struct external_timeline
{
    device* dev = nullptr;
    vk::Semaphore semaphore;

    external_timeline() = default;
    external_timeline(const external_timeline&) = delete;
    external_timeline& operator=(const external_timeline&) = delete;

    ~external_timeline() { reset(); }

    void create(device& new_dev)
    {
        reset();
        dev = &new_dev;
        try
        {
            const auto handle_type =
                vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32;
            const vk::ExternalSemaphoreProperties properties =
                dev->physical.getExternalSemaphoreProperties(
                    vk::PhysicalDeviceExternalSemaphoreInfo(handle_type)
                );
            if(!(properties.externalSemaphoreFeatures &
                 vk::ExternalSemaphoreFeatureFlagBits::eExportable))
                throw std::runtime_error(
                    "Vulkan opaque Win32 semaphores are not exportable."
                );

            vk::ExportSemaphoreCreateInfo export_info(handle_type);
            vk::SemaphoreTypeCreateInfo timeline_info(
                vk::SemaphoreType::eTimeline, 0, &export_info
            );
            vk::SemaphoreCreateInfo create_info;
            create_info.pNext = &timeline_info;
            semaphore = dev->logical.createSemaphore(create_info);
        }
        catch(...)
        {
            reset();
            throw;
        }
    }

    HANDLE export_handle() const
    {
        const auto get_handle =
            reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
                vkGetDeviceProcAddr(
                    static_cast<VkDevice>(dev->logical),
                    "vkGetSemaphoreWin32HandleKHR"
                )
            );
        if(!get_handle)
            throw std::runtime_error(
                "vkGetSemaphoreWin32HandleKHR is unavailable."
            );
        VkSemaphoreGetWin32HandleInfoKHR info{
            VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR,
            nullptr,
            static_cast<VkSemaphore>(semaphore),
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT
        };
        HANDLE result = nullptr;
        const VkResult status =
            get_handle(static_cast<VkDevice>(dev->logical), &info, &result);
        if(status != VK_SUCCESS || !result)
            throw std::runtime_error(
                "Unable to export the OIDN Vulkan semaphore (VkResult " +
                std::to_string(int(status)) + ")."
            );
        return result;
    }

    void reset()
    {
        if(dev && semaphore)
            dev->logical.destroySemaphore(semaphore);
        dev = nullptr;
        semaphore = nullptr;
    }
};

void probe_cuda_interop(device& dev, oidn::DeviceRef& oidn_device)
{
    external_buffer memory;
    memory.create(dev, 4096);
    set_debug_object_name(dev, memory.buffer, "OIDN interop probe buffer");

    win32_handle memory_handle(memory.export_handle());
    oidn::BufferRef imported_memory = oidn_device.newBuffer(
        oidn::ExternalMemoryTypeFlag::OpaqueWin32 |
            oidn::ExternalMemoryTypeFlag::Dedicated,
        memory_handle.get(),
        nullptr,
        size_t(memory.allocation_size)
    );
    require_oidn_success(oidn_device, "OIDN external-memory probe import");
    if(!imported_memory)
        throw std::runtime_error(
            "OIDN external-memory probe returned a null buffer."
        );

    external_timeline timeline;
    timeline.create(dev);
    set_debug_object_name(
        dev, timeline.semaphore, "OIDN interop probe timeline"
    );

    win32_handle semaphore_handle(timeline.export_handle());
    oidn::SemaphoreRef imported_semaphore = oidn_device.newSemaphore(
        oidn::ExternalSemaphoreTypeFlag::TimelineSemaphoreWin32,
        semaphore_handle.get(),
        nullptr
    );
    require_oidn_success(oidn_device, "OIDN timeline-semaphore probe import");
    if(!imported_semaphore)
        throw std::runtime_error(
            "OIDN timeline-semaphore probe returned a null semaphore."
        );

    oidn_device.signalSemaphoreAsync(imported_semaphore, 1);
    require_oidn_success(
        oidn_device, "OIDN timeline-semaphore probe submission"
    );
    const vk::Semaphore semaphore = timeline.semaphore;
    const uint64_t expected_value = 1;
    const vk::SemaphoreWaitInfo wait_info({}, 1, &semaphore, &expected_value);
    const vk::Result wait_result =
        dev.logical.waitSemaphores(wait_info, 10'000'000'000ull);
    oidn_device.sync();
    require_oidn_success(oidn_device, "OIDN timeline-semaphore probe signal");
    if(wait_result != vk::Result::eSuccess)
        throw std::runtime_error(
            "OIDN timeline-semaphore probe did not signal Vulkan within 10 "
            "seconds (VkResult " +
            std::to_string(int(wait_result)) + ")."
        );
}

#endif

bool try_cuda_device(
    const std::function<oidn::DeviceRef()>& create,
    const char* identifier,
    oidn::DeviceRef& result,
    std::string& diagnostic
)
{
    oidn::DeviceRef candidate = create();
    if(!candidate)
    {
        std::string error = take_oidn_error(candidate);
        diagnostic += std::string(identifier) + " match failed";
        if(!error.empty())
            diagnostic += " (" + error + ")";
        return false;
    }

    candidate.commit();
    const std::string error = take_oidn_error(candidate);
    if(!error.empty())
    {
        diagnostic +=
            std::string(identifier) + " device commit failed (" + error + ")";
        return false;
    }
    if(candidate.get<oidn::DeviceType>("type") != oidn::DeviceType::CUDA)
    {
        diagnostic +=
            std::string(identifier) + " matched a non-CUDA OIDN backend";
        return false;
    }

    result = std::move(candidate);
    return true;
}

}

namespace tr
{

class oidn_stage::shared_device
{
public:
    shared_device(device& vulkan_device, const options& opt):
        vulkan_device(&vulkan_device),
        requested_type(opt.device),
        weights_path(opt.weights_path),
        weights_blob(load_oidn_weights(opt.weights_path))
    {
        if(!weights_blob.empty())
            TR_LOG(
                "Loaded OIDN custom weights once for shared device: ",
                weights_path,
                " (",
                weights_blob.size(),
                " bytes)"
            );

        if(requested_type == device_type::CPU)
        {
            initialize_cpu();
            return;
        }

        try
        {
            initialize_cuda();
        }
        catch(const std::exception& error)
        {
            if(requested_type == device_type::CUDA)
                throw;
            TR_WARN(
                "OIDN CUDA/Vulkan interop is unavailable on ",
                std::string(vulkan_device.props.deviceName.data()),
                ": ",
                error.what(),
                "; falling back to CPU staging."
            );
            initialize_cpu();
        }
    }

    ~shared_device()
    {
        try
        {
            oidn_device.sync();
            const std::string error = take_error();
            if(!error.empty())
                TR_ERR("OIDN shutdown error: ", error);
        }
        catch(const std::exception& error)
        {
            TR_ERR("OIDN shutdown error: ", error.what());
        }
    }

private:
    friend struct oidn_stage::impl;

    static void
    error_callback(void* user, oidn::Error error, const char* message) noexcept
    {
        if(error == oidn::Error::None)
            return;
        shared_device* self = static_cast<shared_device*>(user);
        std::lock_guard<std::mutex> lock(self->error_mutex);
        std::ostringstream text;
        text << oidn_error_name(error);
        if(message && *message)
            text << ": " << message;
        if(!self->callback_error.empty())
            self->callback_error += "; ";
        self->callback_error += text.str();
    }

    void initialize_cpu()
    {
        oidn_device.release();
        oidn_device = oidn::newDevice(oidn::DeviceType::CPU);
        if(!oidn_device)
        {
            std::string error = take_oidn_error(oidn_device);
            throw std::runtime_error(
                "Unable to create the OIDN CPU device" +
                (error.empty() ? std::string() : " (" + error + ")")
            );
        }
        oidn_device.commit();
        require_oidn_success(oidn_device, "OIDN CPU device commit");
        oidn_device.setErrorFunction(error_callback, this);
        cuda_backend = false;
        ++device_generation;
        TR_LOG(
            "OIDN device for ",
            std::string(vulkan_device->props.deviceName.data()),
            ": CPU staging"
        );
    }

    void initialize_cuda()
    {
#ifndef _WIN32
        throw std::runtime_error(
            "CUDA/Vulkan zero-copy is currently implemented only on Windows."
        );
#else
        if(cuda_interop_disabled_by_environment())
            throw std::runtime_error(
                "disabled by TAURAY_OIDN_DISABLE_CUDA_INTEROP"
            );
        if(!vulkan_device->has_oidn_external_interop)
            throw std::runtime_error(
                "required Win32 external-memory/semaphore Vulkan extensions "
                "are unavailable"
            );

        auto id_properties = vulkan_device->physical
                                 .getProperties2<
                                     vk::PhysicalDeviceProperties2,
                                     vk::PhysicalDeviceIDProperties>()
                                 .get<vk::PhysicalDeviceIDProperties>();
        static_assert(OIDN_UUID_SIZE == VK_UUID_SIZE);
        static_assert(OIDN_LUID_SIZE == VK_LUID_SIZE);

        oidn::UUID uuid{};
        std::memcpy(uuid.bytes, id_properties.deviceUUID.data(), VK_UUID_SIZE);
        std::string diagnostic;
        bool matched = try_cuda_device(
            [&]() { return oidn::newDevice(uuid); },
            "UUID",
            oidn_device,
            diagnostic
        );

        if(!matched && id_properties.deviceLUIDValid)
        {
            if(!diagnostic.empty())
                diagnostic += "; ";
            oidn::LUID luid{};
            std::memcpy(
                luid.bytes, id_properties.deviceLUID.data(), VK_LUID_SIZE
            );
            matched = try_cuda_device(
                [&]() { return oidn::newDevice(luid); },
                "LUID",
                oidn_device,
                diagnostic
            );
        }
        if(!matched)
            throw std::runtime_error(
                "no OIDN CUDA physical device matches the Vulkan UUID/LUID" +
                (diagnostic.empty() ? std::string() : ": " + diagnostic)
            );

        const unsigned memory_types =
            oidn_device.get<unsigned>("externalMemoryTypes");
        const unsigned required_memory_types =
            unsigned(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32) |
            unsigned(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_DEDICATED);
        if((memory_types & required_memory_types) != required_memory_types)
            throw std::runtime_error(
                "OIDN CUDA does not support dedicated opaque Win32 memory"
            );

        const unsigned semaphore_types =
            oidn_device.get<unsigned>("externalSemaphoreTypes");
        const unsigned required_semaphore_type =
            unsigned(OIDN_EXTERNAL_SEMAPHORE_TYPE_FLAG_TIMELINE_SEMAPHORE_WIN32
            );
        if((semaphore_types & required_semaphore_type) == 0)
            throw std::runtime_error(
                "OIDN CUDA does not support Win32 timeline semaphores"
            );

        probe_cuda_interop(*vulkan_device, oidn_device);
        oidn_device.setErrorFunction(error_callback, this);
        cuda_backend = true;
        ++device_generation;
        TR_LOG(
            "OIDN device for ",
            std::string(vulkan_device->props.deviceName.data()),
            ": CUDA/Vulkan zero-copy (UUID match preferred over LUID)"
        );
#endif
    }

    std::string take_error()
    {
        std::string result = take_oidn_error(oidn_device);
        std::lock_guard<std::mutex> lock(error_mutex);
        if(!callback_error.empty())
        {
            if(!result.empty())
                result += "; ";
            result += callback_error;
            callback_error.clear();
        }
        return result;
    }

    void require_success(const std::string& operation)
    {
        const std::string error = take_error();
        if(!error.empty())
            throw std::runtime_error(operation + " failed (" + error + ")");
    }

    void fallback_to_cpu(const std::string& reason)
    {
        if(requested_type != device_type::AUTO || execution_started)
            throw std::runtime_error(reason);
        TR_WARN(
            "OIDN CUDA/Vulkan per-view initialization failed on ",
            std::string(vulkan_device->props.deviceName.data()),
            ": ",
            reason,
            "; falling back to CPU staging."
        );
        initialize_cpu();
    }

    device* vulkan_device;
    device_type requested_type;
    oidn::DeviceRef oidn_device;
    bool cuda_backend = false;
    bool execution_started = false;
    size_t device_generation = 0;
    std::string weights_path;
    std::vector<char> weights_blob;
    std::mutex error_mutex;
    std::string callback_error;
};

struct oidn_stage::impl
{
    impl(
        device& dev,
        const gbuffer_target& features,
        std::shared_ptr<shared_device> shared,
        const options& opt
    ):
        dev(&dev),
        features(features),
        shared(std::move(shared)),
        opt(opt),
        size(features.get_size()),
        pixel_count(size_t(size.x) * size_t(size.y)),
        buffer_byte_size(OIDN_AOV_COUNT * pixel_count * OIDN_PIXEL_STRIDE),
        nearest_sampler(
            dev,
            vk::Filter::eNearest,
            vk::Filter::eNearest,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerMipmapMode::eNearest,
            0,
            true,
            false
        ),
        pack_descriptors(dev),
        unpack_descriptors(dev),
        pack_pipeline(dev),
        unpack_pipeline(dev)
    {
        if(!this->shared)
            throw std::runtime_error("OIDN stage received no shared device.");
        if(opt.weights_path != this->shared->weights_path)
            throw std::runtime_error(
                "OIDN stage custom weights do not match its shared device."
            );
        if(!features.color || !features.albedo || !features.normal ||
           !features.depth)
            throw std::runtime_error(
                "OIDN requires color, albedo, normal and depth G-buffer inputs."
            );
        if(features.get_layer_count() != 1)
            throw std::runtime_error("Each OIDN stage must target one view.");
        if(features.color.format != vk::Format::eR16G16B16A16Sfloat ||
           features.albedo.format != vk::Format::eR16G16B16A16Sfloat ||
           features.normal.format != vk::Format::eR16G16Snorm ||
           features.depth.format != vk::Format::eD32Sfloat)
            throw std::runtime_error(
                "OIDN ReSTIR integration requires RGBA16F color/albedo, "
                "RG16_SNORM normal and D32 depth."
            );

        shader_source pack_source("shader/oidn_pack.comp");
        pack_descriptors.add(pack_source);
        pack_pipeline.init(pack_source, {&pack_descriptors});

        shader_source unpack_source("shader/oidn_unpack.comp");
        unpack_descriptors.add(unpack_source);
        unpack_pipeline.init(unpack_source, {&unpack_descriptors});

        try
        {
            initialize_backend();
        }
        catch(const std::exception& error)
        {
            release_backend(false);
            if(opt.device != device_type::AUTO || !this->shared->cuda_backend)
                throw;
            this->shared->fallback_to_cpu(error.what());
            initialize_backend();
        }
    }

    ~impl() { release_backend(true); }

    void initialize_backend()
    {
        cuda_backend = shared->cuda_backend;
        if(cuda_backend)
            initialize_cuda_backend();
        else
            initialize_cpu_backend();
        initialize_filter();
        record_command_buffers();
        bound_generation = shared->device_generation;
        TR_LOG(
            "Initialized OIDN RT filter: ",
            size.x,
            "x",
            size.y,
            ", quality=",
            quality_name(opt.filter_quality),
            ", path=",
            cuda_backend ? "CUDA/Vulkan zero-copy" : "CPU staging"
        );
    }

    void initialize_cpu_backend()
    {
        cpu_buffer = create_download_buffer(*dev, buffer_byte_size);
        const VkResult map_result = vmaMapMemory(
            dev->allocator, cpu_buffer.get_allocation(), &cpu_mapping
        );
        if(map_result != VK_SUCCESS || !cpu_mapping)
            throw std::runtime_error(
                "Unable to map the OIDN CPU staging buffer (VkResult " +
                std::to_string(int(map_result)) + ")."
            );
        oidn_buffer =
            shared->oidn_device.newBuffer(cpu_mapping, buffer_byte_size);
        shared->require_success("OIDN CPU shared-buffer creation");
        if(!oidn_buffer)
            throw std::runtime_error(
                "OIDN CPU shared-buffer creation returned null."
            );
        cpu_timeline = create_timeline_semaphore(*dev);
        set_debug_object_name(*dev, *cpu_buffer, "OIDN CPU staging buffer");
        set_debug_object_name(*dev, *cpu_timeline, "OIDN CPU staging timeline");
    }

    void initialize_cuda_backend()
    {
#ifndef _WIN32
        throw std::runtime_error(
            "OIDN CUDA/Vulkan zero-copy is unavailable on this platform."
        );
#else
        gpu_buffer.create(*dev, buffer_byte_size);
        set_debug_object_name(
            *dev, gpu_buffer.buffer, "OIDN CUDA shared buffer"
        );
        win32_handle memory_handle(gpu_buffer.export_handle());
        oidn_buffer = shared->oidn_device.newBuffer(
            oidn::ExternalMemoryTypeFlag::OpaqueWin32 |
                oidn::ExternalMemoryTypeFlag::Dedicated,
            memory_handle.get(),
            nullptr,
            size_t(gpu_buffer.allocation_size)
        );
        shared->require_success("OIDN CUDA external-memory import");
        if(!oidn_buffer)
            throw std::runtime_error(
                "OIDN CUDA external-memory import returned null."
            );

        gpu_timeline.create(*dev);
        set_debug_object_name(
            *dev, gpu_timeline.semaphore, "OIDN CUDA shared timeline"
        );
        win32_handle semaphore_handle(gpu_timeline.export_handle());
        oidn_semaphore = shared->oidn_device.newSemaphore(
            oidn::ExternalSemaphoreTypeFlag::TimelineSemaphoreWin32,
            semaphore_handle.get(),
            nullptr
        );
        shared->require_success("OIDN CUDA timeline-semaphore import");
        if(!oidn_semaphore)
            throw std::runtime_error(
                "OIDN CUDA timeline-semaphore import returned null."
            );
#endif
    }

    void initialize_filter()
    {
        filter = shared->oidn_device.newFilter("RT");
        shared->require_success("OIDN RT filter creation");
        if(!filter)
            throw std::runtime_error("OIDN RT filter creation returned null.");

        const size_t aov_byte_size = pixel_count * OIDN_PIXEL_STRIDE;
        const size_t row_byte_stride = size_t(size.x) * OIDN_PIXEL_STRIDE;
        filter.setImage(
            "color",
            oidn_buffer,
            oidn::Format::Float3,
            size.x,
            size.y,
            0,
            OIDN_PIXEL_STRIDE,
            row_byte_stride
        );
        filter.setImage(
            "albedo",
            oidn_buffer,
            oidn::Format::Float3,
            size.x,
            size.y,
            aov_byte_size,
            OIDN_PIXEL_STRIDE,
            row_byte_stride
        );
        filter.setImage(
            "normal",
            oidn_buffer,
            oidn::Format::Float3,
            size.x,
            size.y,
            2 * aov_byte_size,
            OIDN_PIXEL_STRIDE,
            row_byte_stride
        );
        filter.setImage(
            "output",
            oidn_buffer,
            oidn::Format::Float3,
            size.x,
            size.y,
            0,
            OIDN_PIXEL_STRIDE,
            row_byte_stride
        );
        filter.set("hdr", true);
        filter.set("cleanAux", true);
        filter.set("quality", to_oidn_quality(opt.filter_quality));
        if(!shared->weights_blob.empty())
        {
            filter.setData(
                "weights",
                shared->weights_blob.data(),
                shared->weights_blob.size()
            );
            filter.set("inputScale", 1.0f);
            shared->require_success("OIDN custom weights assignment");
        }
        filter.commit();
        shared->require_success("OIDN RT filter commit");
    }

    vk::Buffer vulkan_buffer() const
    {
#ifdef _WIN32
        if(cuda_backend)
            return gpu_buffer.buffer;
#endif
        return *cpu_buffer;
    }

    vk::Semaphore progress_timeline() const
    {
#ifdef _WIN32
        if(cuda_backend)
            return gpu_timeline.semaphore;
#endif
        return *cpu_timeline;
    }

    void record_command_buffers()
    {
        pack_commands = create_compute_command_buffer(*dev);
        pack_commands->begin(vk::CommandBufferBeginInfo(
            vk::CommandBufferUsageFlagBits::eSimultaneousUse
        ));
        pack_descriptors.set_image(
            dev->id,
            "in_color",
            {{{}, features.color.view, vk::ImageLayout::eGeneral}}
        );
        pack_descriptors.set_image(
            dev->id,
            "in_albedo",
            {{{}, features.albedo.view, vk::ImageLayout::eGeneral}}
        );
        pack_descriptors.set_image(
            dev->id,
            "in_normal",
            {{{}, features.normal.view, vk::ImageLayout::eGeneral}}
        );
        pack_descriptors.set_image(
            dev->id,
            "in_depth",
            {{nearest_sampler.get_sampler(dev->id),
              features.depth.view,
              features.depth.layout}}
        );
        pack_descriptors.set_buffer(
            dev->id, "oidn_buffer", {{vulkan_buffer(), 0, buffer_byte_size}}
        );
        pack_pipeline.bind(*pack_commands);
        pack_pipeline.push_descriptors(*pack_commands, pack_descriptors, 0);
        pack_pipeline.push_constants(*pack_commands, oidn_push_constants{size});
        pack_commands->dispatch(
            (uint32_t(size.x) + 15u) / 16u, (uint32_t(size.y) + 15u) / 16u, 1
        );

        vk::BufferMemoryBarrier pack_barrier;
        pack_barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
        pack_barrier.buffer = vulkan_buffer();
        pack_barrier.offset = 0;
        pack_barrier.size = buffer_byte_size;
        vk::PipelineStageFlags pack_destination_stage;
        if(cuda_backend)
        {
            pack_barrier.srcQueueFamilyIndex = dev->compute_family_index;
            pack_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            pack_destination_stage = vk::PipelineStageFlagBits::eBottomOfPipe;
        }
        else
        {
            pack_barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
            pack_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pack_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pack_destination_stage = vk::PipelineStageFlagBits::eHost;
        }
        pack_commands->pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            pack_destination_stage,
            {},
            {},
            pack_barrier,
            {}
        );
        pack_commands->end();

        unpack_commands = create_compute_command_buffer(*dev);
        unpack_commands->begin(vk::CommandBufferBeginInfo(
            vk::CommandBufferUsageFlagBits::eSimultaneousUse
        ));
        vk::BufferMemoryBarrier unpack_barrier;
        unpack_barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
        unpack_barrier.buffer = vulkan_buffer();
        unpack_barrier.offset = 0;
        unpack_barrier.size = buffer_byte_size;
        vk::PipelineStageFlags unpack_source_stage;
        if(cuda_backend)
        {
            unpack_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
            unpack_barrier.dstQueueFamilyIndex = dev->compute_family_index;
            unpack_source_stage = vk::PipelineStageFlagBits::eTopOfPipe;
        }
        else
        {
            unpack_barrier.srcAccessMask = vk::AccessFlagBits::eHostWrite;
            unpack_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            unpack_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            unpack_source_stage = vk::PipelineStageFlagBits::eHost;
        }
        unpack_commands->pipelineBarrier(
            unpack_source_stage,
            vk::PipelineStageFlagBits::eComputeShader,
            {},
            {},
            unpack_barrier,
            {}
        );
        unpack_descriptors.set_buffer(
            dev->id, "oidn_buffer", {{vulkan_buffer(), 0, buffer_byte_size}}
        );
        unpack_descriptors.set_image(
            dev->id,
            "out_color",
            {{{}, features.color.view, vk::ImageLayout::eGeneral}}
        );
        unpack_pipeline.bind(*unpack_commands);
        unpack_pipeline.push_descriptors(
            *unpack_commands, unpack_descriptors, 0
        );
        unpack_pipeline.push_constants(
            *unpack_commands, oidn_push_constants{size}
        );
        unpack_commands->dispatch(
            (uint32_t(size.x) + 15u) / 16u, (uint32_t(size.y) + 15u) / 16u, 1
        );
        unpack_commands->end();
    }

    void submit_pack(dependencies& deps, uint64_t signal_value)
    {
        vk::TimelineSemaphoreSubmitInfo timeline_info =
            deps.get_timeline_info(dev->id);
        timeline_info.signalSemaphoreValueCount = 1;
        timeline_info.pSignalSemaphoreValues = &signal_value;
        vk::SubmitInfo submit_info =
            deps.get_submit_info(dev->id, timeline_info);
        const vk::Semaphore timeline = progress_timeline();
        const vk::CommandBuffer command = *pack_commands;
        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &timeline;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command;
        dev->compute_queue.submit(submit_info, {});
    }

    void submit_unpack_cpu(uint64_t signal_value)
    {
        vk::TimelineSemaphoreSubmitInfo timeline_info;
        timeline_info.signalSemaphoreValueCount = 1;
        timeline_info.pSignalSemaphoreValues = &signal_value;
        const vk::Semaphore timeline = progress_timeline();
        const vk::CommandBuffer command = *unpack_commands;
        vk::SubmitInfo submit_info;
        submit_info.pNext = &timeline_info;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command;
        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &timeline;
        dev->compute_queue.submit(submit_info, {});
    }

    void submit_unpack_cuda(uint64_t wait_value, uint64_t signal_value)
    {
        const vk::Semaphore timeline = progress_timeline();
        const vk::PipelineStageFlags wait_stage =
            vk::PipelineStageFlagBits::eComputeShader;
        const vk::CommandBuffer command = *unpack_commands;
        vk::TimelineSemaphoreSubmitInfo timeline_info;
        timeline_info.waitSemaphoreValueCount = 1;
        timeline_info.pWaitSemaphoreValues = &wait_value;
        timeline_info.signalSemaphoreValueCount = 1;
        timeline_info.pSignalSemaphoreValues = &signal_value;
        vk::SubmitInfo submit_info;
        submit_info.pNext = &timeline_info;
        submit_info.waitSemaphoreCount = 1;
        submit_info.pWaitSemaphores = &timeline;
        submit_info.pWaitDstStageMask = &wait_stage;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command;
        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &timeline;
        dev->compute_queue.submit(submit_info, {});
    }

    dependencies run(dependencies deps)
    {
        if(bound_generation != shared->device_generation)
        {
            release_backend(false);
            initialize_backend();
        }
        shared->require_success("OIDN asynchronous execution");
        shared->execution_started = true;

        dev->ctx->get_progress_tracker().set_timeline(
            dev->id, progress_timeline(), cuda_backend ? 3 : 2
        );

        if(cuda_backend)
            return run_cuda(std::move(deps));
        return run_cpu(std::move(deps));
    }

    dependencies run_cpu(dependencies deps)
    {
        const uint64_t packed_value = ++step_counter;
        submit_pack(deps, packed_value);

        const vk::Semaphore timeline = progress_timeline();
        const vk::SemaphoreWaitInfo wait_info({}, 1, &timeline, &packed_value);
        (void)dev->logical.waitSemaphores(wait_info, UINT64_MAX);

        const VkResult invalidate_result = vmaInvalidateAllocation(
            dev->allocator, cpu_buffer.get_allocation(), 0, VK_WHOLE_SIZE
        );
        if(invalidate_result != VK_SUCCESS)
            throw std::runtime_error(
                "Unable to invalidate the OIDN CPU staging buffer (VkResult " +
                std::to_string(int(invalidate_result)) + ")."
            );

        filter.execute();
        shared->require_success("OIDN CPU filter execution");

        const VkResult flush_result = vmaFlushAllocation(
            dev->allocator, cpu_buffer.get_allocation(), 0, VK_WHOLE_SIZE
        );
        if(flush_result != VK_SUCCESS)
            throw std::runtime_error(
                "Unable to flush the OIDN CPU staging buffer (VkResult " +
                std::to_string(int(flush_result)) + ")."
            );

        const uint64_t unpacked_value = ++step_counter;
        submit_unpack_cpu(unpacked_value);
        deps.clear(dev->id);
        deps.add(
            {dev->id,
             timeline,
             unpacked_value,
             vk::PipelineStageFlagBits::eComputeShader}
        );
        return deps;
    }

    dependencies run_cuda(dependencies deps)
    {
#ifndef _WIN32
        throw std::runtime_error(
            "OIDN CUDA/Vulkan zero-copy is unavailable on this platform."
        );
#else
        const uint64_t packed_value = ++step_counter;
        const uint64_t filtered_value = ++step_counter;
        const uint64_t unpacked_value = ++step_counter;
        submit_pack(deps, packed_value);

        shared->oidn_device.waitSemaphoreAsync(oidn_semaphore, packed_value);
        filter.executeAsync();
        shared->oidn_device.signalSemaphoreAsync(
            oidn_semaphore, filtered_value
        );
        shared->require_success("OIDN CUDA filter submission");

        submit_unpack_cuda(filtered_value, unpacked_value);
        deps.clear(dev->id);
        deps.add(
            {dev->id,
             gpu_timeline.semaphore,
             unpacked_value,
             vk::PipelineStageFlagBits::eComputeShader}
        );
        return deps;
#endif
    }

    void release_backend(bool wait)
    {
        if(wait)
        {
            try
            {
                if(cuda_backend)
                    shared->oidn_device.sync();
                dev->logical.waitIdle();
                const std::string error = shared->take_error();
                if(!error.empty())
                    TR_ERR("OIDN runtime error: ", error);
            }
            catch(const std::exception& error)
            {
                TR_ERR(
                    "Unable to synchronize OIDN during shutdown: ", error.what()
                );
            }
        }

        const vk::Semaphore timeline = progress_timeline();
        if(timeline)
            dev->ctx->get_progress_tracker().erase_timeline(timeline);

        filter.release();
        oidn_semaphore.release();
        oidn_buffer.release();
        if(cpu_mapping && cpu_buffer.get_allocation())
        {
            vmaUnmapMemory(dev->allocator, cpu_buffer.get_allocation());
            cpu_mapping = nullptr;
        }
        if(*pack_commands)
            pack_commands.destroy();
        if(*unpack_commands)
            unpack_commands.destroy();
        if(*cpu_timeline)
            cpu_timeline.destroy();
        if(*cpu_buffer)
            cpu_buffer.destroy();
#ifdef _WIN32
        gpu_timeline.reset();
        gpu_buffer.reset();
#endif
        step_counter = 0;
    }

    device* dev;
    gbuffer_target features;
    std::shared_ptr<shared_device> shared;
    options opt;
    pivec2 size;
    size_t pixel_count;
    size_t buffer_byte_size;
    sampler nearest_sampler;
    push_descriptor_set pack_descriptors;
    push_descriptor_set unpack_descriptors;
    compute_pipeline pack_pipeline;
    compute_pipeline unpack_pipeline;
    vkm<vk::CommandBuffer> pack_commands;
    vkm<vk::CommandBuffer> unpack_commands;

    vkm<vk::Buffer> cpu_buffer;
    void* cpu_mapping = nullptr;
    vkm<vk::Semaphore> cpu_timeline;
#ifdef _WIN32
    external_buffer gpu_buffer;
    external_timeline gpu_timeline;
#endif
    oidn::BufferRef oidn_buffer;
    oidn::SemaphoreRef oidn_semaphore;
    oidn::FilterRef filter;
    bool cuda_backend = false;
    size_t bound_generation = 0;
    uint64_t step_counter = 0;
};

std::shared_ptr<oidn_stage::shared_device>
oidn_stage::create_device(device& dev, const options& opt)
{
    return std::make_shared<shared_device>(dev, opt);
}

oidn_stage::oidn_stage(
    device& dev,
    const gbuffer_target& features,
    std::shared_ptr<shared_device> oidn_device,
    const options& opt
):
    state(std::make_unique<impl>(dev, features, std::move(oidn_device), opt))
{}

oidn_stage::~oidn_stage() = default;

dependencies oidn_stage::run(dependencies deps)
{
    return state->run(std::move(deps));
}

bool oidn_stage::uses_cuda() const
{
    return state->cuda_backend;
}

}
