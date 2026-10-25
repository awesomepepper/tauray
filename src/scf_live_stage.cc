#include "scf_live_stage.hh"
#include "camera.hh"
#include "scene.hh"
#include "compute_pipeline.hh"
#include "descriptor_set.hh"
#include "sampler.hh"
#include "shader_source.hh"
#include "misc.hh"
#include "json.hpp"
#include <cstring>
#include <stdexcept>
#ifdef __linux__
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace tr
{
#ifdef __linux__
using json = nlohmann::json;
struct scf_live_stage::impl
{
    device& dev;
    scene* world = nullptr;
    int socket = -1;
    vk::Buffer buffer;
    vk::DeviceMemory memory;
    vk::DeviceSize bytes = 0, allocation_bytes = 0;
    vkm<vk::Semaphore> timeline;
    vkm<vk::CommandBuffer> pack, unpack;
    sampler nearest;
    push_descriptor_set pd, ud;
    compute_pipeline pp, up;
    pivec2 size;
    uint64_t counter = 0;
    struct constants { pivec2 size; };

    void send_json(const json& value)
    {
        const std::string text = value.dump() + "\n";
        size_t sent = 0;
        while(sent < text.size())
        {
            ssize_t n = ::send(socket, text.data()+sent, text.size()-sent, MSG_NOSIGNAL);
            if(n <= 0) throw std::runtime_error("SCF worker disconnected while sending");
            sent += size_t(n);
        }
    }
    json receive()
    {
        std::string line;
        char c;
        while(line.size() < 1024*1024)
        {
            if(::recv(socket, &c, 1, 0) != 1)
                throw std::runtime_error("SCF worker disconnected/timed out");
            if(c == '\n')
            {
                json value = json::parse(line);
                if(!value.value("ok", false))
                    throw std::runtime_error("SCF worker failure: " + value.dump());
                return value;
            }
            line += c;
        }
        throw std::runtime_error("Oversized SCF worker response");
    }
    impl(device& d, gbuffer_target f, const char* path):
        dev(d), nearest(d, vk::Filter::eNearest, vk::Filter::eNearest,
            vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerMipmapMode::eNearest, 0, true, false),
        pd(d), ud(d), pp(d), up(d), size(f.get_size())
    {
        bytes = uint64_t(size.x)*size.y*2*20*sizeof(float);
        auto type = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd;
        vk::ExternalMemoryBufferCreateInfo external(type);
        vk::BufferCreateInfo info({}, bytes, vk::BufferUsageFlagBits::eStorageBuffer);
        info.pNext = &external;
        buffer = dev.logical.createBuffer(info);
        auto req = dev.logical.getBufferMemoryRequirements(buffer);
        allocation_bytes = req.size;
        auto types = dev.physical.getMemoryProperties();
        uint32_t index = UINT32_MAX;
        for(uint32_t i=0; i<types.memoryTypeCount; ++i)
            if((req.memoryTypeBits & (1u<<i)) &&
               (types.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal))
            { index=i; break; }
        if(index == UINT32_MAX) throw std::runtime_error("SCF: no device local memory");
        vk::MemoryDedicatedAllocateInfo dedicated({}, buffer);
        vk::ExportMemoryAllocateInfo export_info(type, &dedicated);
        vk::MemoryAllocateInfo ai(req.size, index);
        ai.pNext = &export_info;
        memory = dev.logical.allocateMemory(ai);
        dev.logical.bindBufferMemory(buffer, memory, 0);
        auto getfd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
            vkGetDeviceProcAddr(VkDevice(dev.logical), "vkGetMemoryFdKHR"));
        if(!getfd) throw std::runtime_error("SCF requires VK_KHR_external_memory_fd");
        VkMemoryGetFdInfoKHR fdinfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            nullptr, VkDeviceMemory(memory), VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
        int fd = -1;
        if(getfd(VkDevice(dev.logical), &fdinfo, &fd) != VK_SUCCESS)
            throw std::runtime_error("SCF memory export failed");
        socket = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if(socket < 0) { ::close(fd); throw std::runtime_error("SCF socket failed"); }
        timeval timeout{600,0};
        setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if(strlen(path) >= sizeof(address.sun_path))
            throw std::runtime_error("SCF socket path too long");
        strcpy(address.sun_path, path);
        if(::connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)))
        { ::close(fd); throw std::runtime_error("Cannot connect SCF worker"); }
        char marker='F', control[CMSG_SPACE(sizeof(int))]{};
        iovec io{&marker,1};
        msghdr message{};
        message.msg_iov=&io; message.msg_iovlen=1;
        message.msg_control=control; message.msg_controllen=sizeof(control);
        auto* cm=CMSG_FIRSTHDR(&message);
        cm->cmsg_level=SOL_SOCKET; cm->cmsg_type=SCM_RIGHTS; cm->cmsg_len=CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cm), &fd, sizeof(fd));
        ssize_t n=sendmsg(socket,&message,MSG_NOSIGNAL);
        ::close(fd);
        if(n!=1) throw std::runtime_error("SCF fd transmission failed");
        auto props=dev.physical.getProperties2<vk::PhysicalDeviceProperties2,
            vk::PhysicalDeviceIDProperties>();
        const auto& uuid=props.get<vk::PhysicalDeviceIDProperties>().deviceUUID;
        json id=json::array();
        for(auto b: uuid) id.push_back(b);
        send_json({{"width",size.x},{"height",size.y},{"bytes",bytes},
                   {"allocation_bytes",allocation_bytes},{"uuid",id},
                   {"layout","capture-20words-v1"},{"dedicated",true}});
        receive();
        timeline=create_timeline_semaphore(dev);
        shader_source ps("shader/stereo_oidn_capture.comp");
        pd.add(ps); pp.init(ps,{&pd});
        shader_source us("shader/scf_live_unpack.comp");
        ud.add(us); up.init(us,{&ud});
        auto image=[&](const char* name,const render_target& t){
            pd.set_image(dev.id,name,{{{},t.view,vk::ImageLayout::eGeneral}});
        };
        image("in_beauty",f.color); image("in_albedo",f.albedo);
        image("in_normal",f.normal); image("in_flat_normal",f.flat_normal);
        image("in_material",f.material); image("in_surface_key",f.surface_key);
        image("in_confidence",f.confidence);
        pd.set_image(dev.id,"in_depth",{{nearest.get_sampler(dev.id),f.depth.view,f.depth.layout}});
        pd.set_buffer(dev.id,"capture",{{buffer,0,VK_WHOLE_SIZE}});
        ud.set_buffer(dev.id,"capture",{{buffer,0,VK_WHOLE_SIZE}});
        ud.set_image(dev.id,"out_color",{{{},f.color.view,vk::ImageLayout::eGeneral}});
        pack=create_compute_command_buffer(dev);
        unpack=create_compute_command_buffer(dev);
        pack->begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eSimultaneousUse));
        pp.bind(*pack); pp.push_descriptors(*pack,pd,0);
        pp.push_constants(*pack,constants{size});
        pack->dispatch((size.x+15)/16,(size.y+15)/16,2);
        vk::BufferMemoryBarrier release(vk::AccessFlagBits::eShaderWrite,{},
            dev.compute_family_index,VK_QUEUE_FAMILY_EXTERNAL,buffer,0,bytes);
        pack->pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eBottomOfPipe,{}, {},release,{});
        pack->end();
        unpack->begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eSimultaneousUse));
        vk::BufferMemoryBarrier acquire({},vk::AccessFlagBits::eShaderRead,
            VK_QUEUE_FAMILY_EXTERNAL,dev.compute_family_index,buffer,0,bytes);
        unpack->pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
            vk::PipelineStageFlagBits::eComputeShader,{}, {},acquire,{});
        up.bind(*unpack); up.push_descriptors(*unpack,ud,0);
        up.push_constants(*unpack,constants{size});
        unpack->dispatch((size.x+15)/16,(size.y+15)/16,2);
        unpack->end();
    }
    ~impl()
    {
        dev.logical.waitIdle();
        if(socket>=0) ::close(socket);
        // Commands and descriptors must no longer refer to the allocation.
        pack.destroy(); unpack.destroy();
        if(buffer) dev.logical.destroyBuffer(buffer);
        if(memory) dev.logical.freeMemory(memory);
    }
    json cameras()
    {
        if(!world) throw std::runtime_error("SCF scene not set");
        auto cameras=get_sorted_cameras(*world);
        if(cameras.size()!=2) throw std::runtime_error("SCF needs two cameras");
        json out;
        for(unsigned e=0;e<2;++e)
        {
            auto* c=world->get<camera>(cameras[e]);
            auto* t=world->get<transformable>(cameras[e]);
            mat4 projection=c->get_projection_matrix();
            mat4 pose=t->get_global_transform();
            auto arr=[](const mat4& m){
                json a=json::array();
                for(int i=0;i<4;++i)for(int j=0;j<4;++j)a.push_back(m[i][j]);
                return a;
            };
            out[e==0?"left":"right"]={{"projection",arr(projection)},
                {"inverse_projection",arr(inverse(projection))},
                {"view",arr(inverse(pose))},{"inverse_view",arr(pose)}};
        }
        return out;
    }
    dependencies run(dependencies deps)
    {
        const vk::Semaphore sem=*timeline;
        uint64_t value=++counter;
        auto ti=deps.get_timeline_info(dev.id);
        ti.signalSemaphoreValueCount=1; ti.pSignalSemaphoreValues=&value;
        auto si=deps.get_submit_info(dev.id,ti);
        vk::CommandBuffer cb=*pack;
        si.signalSemaphoreCount=1;si.pSignalSemaphores=&sem;
        si.commandBufferCount=1;si.pCommandBuffers=&cb;
        dev.compute_queue.submit(si,{});
        if(dev.logical.waitSemaphores(vk::SemaphoreWaitInfo({},1,&sem,&value),
            600'000'000'000ull)!=vk::Result::eSuccess)
            throw std::runtime_error("SCF Vulkan pack timeout");
        // No image crosses host memory. Host waits/acknowledgements deliberately
        // serialize this latency benchmark; they are included in frame wall time.
        send_json({{"frame",counter/2},{"cameras",cameras()}});
        receive(); // Worker acknowledges only after CUDA stream synchronization.
        value=++counter;
        cb=*unpack;
        vk::TimelineSemaphoreSubmitInfo ui;
        ui.signalSemaphoreValueCount=1;ui.pSignalSemaphoreValues=&value;
        vk::SubmitInfo us;
        us.pNext=&ui;us.commandBufferCount=1;us.pCommandBuffers=&cb;
        us.signalSemaphoreCount=1;us.pSignalSemaphores=&sem;
        dev.compute_queue.submit(us,{});
        deps.clear(dev.id);
        deps.add({dev.id,sem,value,vk::PipelineStageFlagBits::eAllCommands});
        return deps;
    }
};
scf_live_stage::scf_live_stage(device& d, gbuffer_target f, const char* path):
    p(std::make_unique<impl>(d,f,path)) {}
scf_live_stage::~scf_live_stage() = default;
void scf_live_stage::set_scene(scene* s) { p->world=s; }
dependencies scf_live_stage::run(dependencies deps) { return p->run(deps); }
#else
struct scf_live_stage::impl {};
scf_live_stage::scf_live_stage(device&,gbuffer_target,const char*)
{ throw std::runtime_error("Experimental SCF live adapter requires Linux"); }
scf_live_stage::~scf_live_stage() = default;
void scf_live_stage::set_scene(scene*) {}
dependencies scf_live_stage::run(dependencies deps) { return deps; }
#endif
}
