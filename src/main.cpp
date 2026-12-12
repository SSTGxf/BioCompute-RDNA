#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what)+": "+std::to_string(r));
}
struct Buffer { VkBuffer b{}; VkDeviceMemory m{}; void* ptr{}; };
struct Context {
    VkInstance instance{}; VkDevice dev{}; VkDescriptorSetLayout dsl{}; VkPipelineLayout pl{};
    VkShaderModule shader{}; VkPipeline pipeline{}; VkDescriptorPool dp{}; VkCommandPool cp{};
    VkFence fence{}; VkQueryPool qp{}; std::array<Buffer,3> bufs{};
    ~Context() {
        if(dev) {
            vkDeviceWaitIdle(dev);
            if(qp) vkDestroyQueryPool(dev,qp,nullptr);
            if(fence) vkDestroyFence(dev,fence,nullptr);
            if(cp) vkDestroyCommandPool(dev,cp,nullptr);
            if(dp) vkDestroyDescriptorPool(dev,dp,nullptr);
            if(pipeline) vkDestroyPipeline(dev,pipeline,nullptr);
            if(shader) vkDestroyShaderModule(dev,shader,nullptr);
            if(pl) vkDestroyPipelineLayout(dev,pl,nullptr);
            if(dsl) vkDestroyDescriptorSetLayout(dev,dsl,nullptr);
            for(auto& b:bufs) {
                if(b.ptr) vkUnmapMemory(dev,b.m);
                if(b.b) vkDestroyBuffer(dev,b.b,nullptr);
                if(b.m) vkFreeMemory(dev,b.m,nullptr);
            }
            vkDestroyDevice(dev,nullptr);
        }
        if(instance) vkDestroyInstance(instance,nullptr);
    }
};
int main(int argc,char** argv) {
 try {
    const unsigned long parsed=argc>1?std::stoul(argv[1]):256;
    if(parsed<1||parsed>1024) throw std::runtime_error("Matrix size must be 1..1024 (CPU reference cost)");
    const uint32_t n=static_cast<uint32_t>(parsed);
    const char* spv=argc>2?argv[2]:"matmul.spv";
    const unsigned long deviceIndex=argc>3?std::stoul(argv[3]):0;
    const size_t count=size_t(n)*n;
    const VkDeviceSize bytes=count*sizeof(float);
    Context c;
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName="BioCompute-RDNA"; ai.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo=&ai;
    ck(vkCreateInstance(&ici,nullptr,&c.instance),"instance");
    uint32_t num=0;
    ck(vkEnumeratePhysicalDevices(c.instance,&num,nullptr),"device count");
    if(!num) throw std::runtime_error("No Vulkan device");
    std::vector<VkPhysicalDevice> devices(num);
    ck(vkEnumeratePhysicalDevices(c.instance,&num,devices.data()),"devices");
    for(uint32_t i=0;i<num;++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devices[i],&p);
        std::cout<<i<<": "<<p.deviceName<<"\n";
    }
    if(deviceIndex>=num) throw std::runtime_error("Invalid device index");
    VkPhysicalDevice phys=devices[deviceIndex];
    VkPhysicalDeviceProperties prop{};
    vkGetPhysicalDeviceProperties(phys,&prop);
    if(prop.apiVersion<VK_API_VERSION_1_1 || bytes>prop.limits.maxStorageBufferRange ||
       prop.limits.maxComputeWorkGroupInvocations<256 || prop.limits.maxComputeWorkGroupSize[0]<16 ||
       prop.limits.maxComputeWorkGroupSize[1]<16 || prop.limits.maxComputeSharedMemorySize<2048 ||
       prop.limits.maxComputeWorkGroupCount[0]<(n+15)/16 ||
       prop.limits.maxComputeWorkGroupCount[1]<(n+15)/16)
        throw std::runtime_error("Device limits insufficient");
    uint32_t qn=0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys,&qn,nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys,&qn,qs.data());
    uint32_t q=0;
    while(q<qn && !(qs[q].queueFlags&VK_QUEUE_COMPUTE_BIT)) ++q;
    if(q==qn) throw std::runtime_error("No compute queue");
    float priority=1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex=q; qi.queueCount=1; qi.pQueuePriorities=&priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
    ck(vkCreateDevice(phys,&di,nullptr,&c.dev),"logical device");
    VkQueue queue{}; vkGetDeviceQueue(c.dev,q,0,&queue);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys,&mp);
    for(auto& b:c.bufs) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size=bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        ck(vkCreateBuffer(c.dev,&bi,nullptr,&b.b),"buffer");
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(c.dev,b.b,&mr);
        uint32_t t=0;
        const auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(;t<mp.memoryTypeCount;++t)
            if((mr.memoryTypeBits&(1u<<t)) && (mp.memoryTypes[t].propertyFlags&flags)==flags) break;
        if(t==mp.memoryTypeCount) throw std::runtime_error("No host-coherent storage memory");
        VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ma.allocationSize=mr.size; ma.memoryTypeIndex=t;
        ck(vkAllocateMemory(c.dev,&ma,nullptr,&b.m),"allocation");
        ck(vkBindBufferMemory(c.dev,b.b,b.m,0),"bind");
        ck(vkMapMemory(c.dev,b.m,0,bytes,0,&b.ptr),"map");
    }
    std::mt19937 rng(42); std::uniform_real_distribution<float> dis(-1,1);
    auto* a=static_cast<float*>(c.bufs[0].ptr);
    auto* b=static_cast<float*>(c.bufs[1].ptr);
    auto* out=static_cast<float*>(c.bufs[2].ptr);
    for(size_t i=0;i<count;++i){a[i]=dis(rng);b[i]=dis(rng);out[i]=std::numeric_limits<float>::quiet_NaN();}
    std::array<VkDescriptorSetLayoutBinding,3> bindings{};
    for(uint32_t i=0;i<3;++i) {
        bindings[i].binding=i; bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount=1; bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount=3; li.pBindings=bindings.data();
    ck(vkCreateDescriptorSetLayout(c.dev,&li,nullptr,&c.dsl),"descriptor layout");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(n)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount=1; pi.pSetLayouts=&c.dsl; pi.pushConstantRangeCount=1; pi.pPushConstantRanges=&range;
    ck(vkCreatePipelineLayout(c.dev,&pi,nullptr,&c.pl),"pipeline layout");
    std::ifstream f(spv,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error("Cannot open SPIR-V file");
    const std::streamoff len=f.tellg();
    if(len<=0||len%4!=0) throw std::runtime_error("Invalid SPIR-V length");
    std::vector<uint32_t> code(static_cast<size_t>(len)/4);
    f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(code.data()),static_cast<std::streamsize>(len)))
        throw std::runtime_error("SPIR-V read failed");
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    si.codeSize=code.size()*4; si.pCode=code.data();
    ck(vkCreateShaderModule(c.dev,&si,nullptr,&c.shader),"shader");
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout=c.pl; ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module=c.shader; ci.stage.pName="main";
    ck(vkCreateComputePipelines(c.dev,VK_NULL_HANDLE,1,&ci,nullptr,&c.pipeline),"compute pipeline");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets=1; dpi.poolSizeCount=1; dpi.pPoolSizes=&ps;
    ck(vkCreateDescriptorPool(c.dev,&dpi,nullptr,&c.dp),"descriptor pool");
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool=c.dp; dsai.descriptorSetCount=1; dsai.pSetLayouts=&c.dsl;
    VkDescriptorSet ds{};
    ck(vkAllocateDescriptorSets(c.dev,&dsai,&ds),"descriptor set");
    std::array<VkDescriptorBufferInfo,3> infos{};
    std::array<VkWriteDescriptorSet,3> writes{};
    for(uint32_t i=0;i<3;++i) {
        infos[i]={c.bufs[i].b,0,bytes}; writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet=ds; writes[i].dstBinding=i; writes[i].descriptorCount=1;
        writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo=&infos[i];
    }
    vkUpdateDescriptorSets(c.dev,3,writes.data(),0,nullptr);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex=q;
    ck(vkCreateCommandPool(c.dev,&cpi,nullptr,&c.cp),"command pool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool=c.cp; cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount=1;
    VkCommandBuffer cmd{};
    ck(vkAllocateCommandBuffers(c.dev,&cai,&cmd),"command buffer");
    bool timestamps=qs[q].timestampValidBits!=0;
    if(timestamps) {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType=VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount=2;
        ck(vkCreateQueryPool(c.dev,&qpi,nullptr,&c.qp),"query pool");
    }
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    ck(vkCreateFence(c.dev,&fi,nullptr,&c.fence),"fence");
    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ck(vkBeginCommandBuffer(cmd,&cbi),"begin");
    if(timestamps) vkCmdResetQueryPool(cmd,c.qp,0,2);
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;
    before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,nullptr,0,nullptr);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,c.pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,c.pl,0,1,&ds,0,nullptr);
    vkCmdPushConstants(cmd,c.pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(n),&n);
    if(timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,c.qp,0);
    vkCmdDispatch(cmd,(n+15)/16,(n+15)/16,1);
    if(timestamps) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,c.qp,1);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    after.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);
    ck(vkEndCommandBuffer(cmd),"end");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount=1; submit.pCommandBuffers=&cmd;
    std::vector<double> wall,gpu;
    for(int rep=0;rep<12;++rep) {
        std::fill(out,out+count,std::numeric_limits<float>::quiet_NaN());
        ck(vkResetFences(c.dev,1,&c.fence),"reset fence");
        auto t0=std::chrono::steady_clock::now();
        ck(vkQueueSubmit(queue,1,&submit,c.fence),"submit");
        ck(vkWaitForFences(c.dev,1,&c.fence,VK_TRUE,UINT64_MAX),"wait");
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        if(rep>=2) wall.push_back(ms);
        if(timestamps) {
            uint64_t times[2];
            ck(vkGetQueryPoolResults(c.dev,c.qp,0,2,sizeof(times),times,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamps");
            uint32_t bits=qs[q].timestampValidBits;
            uint64_t delta=times[1]-times[0];
            if(bits<64) delta&=(uint64_t(1)<<bits)-1;
            if(rep>=2) gpu.push_back(delta*double(prop.limits.timestampPeriod)/1e6);
        }
        if(!std::all_of(out,out+count,[](float v){return std::isfinite(v);}))
            throw std::runtime_error("Nonfinite or unwritten output");
    }
    double maxerr=0; size_t failures=0;
    for(uint32_t y=0;y<n;++y) for(uint32_t x=0;x<n;++x) {
        double ref=0;
        for(uint32_t k=0;k<n;++k) ref+=double(a[size_t(y)*n+k])*b[size_t(k)*n+x];
        double val=out[size_t(y)*n+x], err=std::abs(val-ref);
        if(!std::isfinite(val)||err>0.002+0.0002*std::abs(ref)) ++failures;
        if(std::isfinite(err)) maxerr=std::max(maxerr,err);
    }
    auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return (v[4]+v[5])/2;};
    std::cout<<"Selected: "<<prop.deviceName<<" N="<<n<<"\nMedian submit/wait ms: "<<median(wall)<<"\n";
    if(timestamps) {
        double ms=median(gpu);
        std::cout<<"Median GPU timestamp ms: "<<ms<<"\n";
        if(ms>0) std::cout<<"Effective kernel GFLOPS: "<<2.0*n*n*n/(ms*1e6)<<"\n";
    }
    std::cout<<"Max finite absolute error: "<<maxerr<<" Failed elements: "<<failures<<"\n";
    return failures?2:0;
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
