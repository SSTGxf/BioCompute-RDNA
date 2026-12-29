// Portable Vulkan backend for the unified interface.
//
// Runs the same HLSL Fermi kernels, compiled to SPIR-V by glslang (BC_VK binding layout). Its
// purposes are (1) executing and validating the kernel logic on any Vulkan device, including
// Mesa lavapipe in Linux CI, and (2) letting the runtime pick Vulkan or DX11 through one API.
// The Apex RDNA training runtime is unchanged and remains the Radeon performance path.
//
// The Vulkan loader is opened at run time (no link-time vulkan-1.dll dependency), so the
// unified executable also starts on machines without Vulkan, such as Fermi GPUs.
#ifdef BC_HAVE_VULKAN
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "kernels.hpp"
#include "pooled.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace bc {
namespace {

#define BC_VK_INSTANCE_FNS(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkGetPhysicalDeviceProperties2)
#define BC_VK_DEVICE_FNS(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkUnmapMemory) X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
    X(vkResetDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkDestroyCommandPool) \
    X(vkAllocateCommandBuffers) X(vkResetCommandBuffer) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) \
    X(vkCmdBindDescriptorSets) X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdWriteTimestamp) X(vkCmdResetQueryPool) \
    X(vkQueueSubmit) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkGetFenceStatus) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) X(vkDeviceWaitIdle)

struct Loader {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = nullptr;
    std::string error;
    Loader() {
#ifdef _WIN32
        HMODULE m = LoadLibraryA("vulkan-1.dll");
        if (m) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(m, "vkGetInstanceProcAddr")));
#else
        void* m = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!m) m = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (m) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(m, "vkGetInstanceProcAddr"));
#endif
        if (!gipa) { error = "Vulkan loader not installed"; return; }
        vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(gipa(nullptr, "vkEnumerateInstanceVersion"));
    }
};
Loader& loader() { static Loader l; return l; }

struct Instance {
    VkInstance inst = VK_NULL_HANDLE;
    uint32_t api = VK_API_VERSION_1_1;
#define X(n) PFN_##n n = nullptr;
    BC_VK_INSTANCE_FNS(X)
#undef X
    std::string error;
    Instance() {
        Loader& L = loader();
        if (!L.gipa) { error = L.error; return; }
        uint32_t v = VK_API_VERSION_1_0;
        if (L.vkEnumerateInstanceVersion) L.vkEnumerateInstanceVersion(&v);
        if (v < VK_API_VERSION_1_1) { error = "Vulkan 1.1 loader required"; return; }
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "BioCompute backend"; ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &ai;
        if (L.vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) { error = "vkCreateInstance failed"; inst = VK_NULL_HANDLE; return; }
#define X(n) n = reinterpret_cast<PFN_##n>(L.gipa(inst, #n));
        BC_VK_INSTANCE_FNS(X)
#undef X
    }
    ~Instance() { if (inst && vkDestroyInstance) vkDestroyInstance(inst, nullptr); }
};

std::string uuid_hex(const uint8_t* p) {
    std::string s; char b[3];
    for (int i = 0; i < VK_UUID_SIZE; ++i) { std::snprintf(b, sizeof b, "%02x", p[i]); s += b; }
    return s;
}

std::vector<AdapterInfo> list(Instance& in, std::vector<VkPhysicalDevice>* handles) {
    std::vector<AdapterInfo> out;
    uint32_t n = 0;
    if (in.vkEnumeratePhysicalDevices(in.inst, &n, nullptr) != VK_SUCCESS || !n) return out;
    std::vector<VkPhysicalDevice> ds(n);
    in.vkEnumeratePhysicalDevices(in.inst, &n, ds.data());
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        in.vkGetPhysicalDeviceProperties2(ds[i], &p2);
        const auto& p = p2.properties;
        VkPhysicalDeviceMemoryProperties mp{};
        in.vkGetPhysicalDeviceMemoryProperties(ds[i], &mp);
        AdapterInfo a;
        a.backend = BackendKind::Vulkan; a.index = i; a.name = p.deviceName;
        a.vendor_id = p.vendorID; a.device_id = p.deviceID;
        a.software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        a.integrated = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h)
            if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) a.dedicated_vram += mp.memoryHeaps[h].size;
        if (a.software) a.dedicated_vram = 0;
        char drv[64];
        if (p.vendorID == 0x10de)
            std::snprintf(drv, sizeof drv, "%u.%u.%u.%u", (p.driverVersion >> 22) & 0x3ff, (p.driverVersion >> 14) & 0xff, (p.driverVersion >> 6) & 0xff, p.driverVersion & 0x3f);
        else
            std::snprintf(drv, sizeof drv, "%u.%u.%u", VK_VERSION_MAJOR(p.driverVersion), VK_VERSION_MINOR(p.driverVersion), VK_VERSION_PATCH(p.driverVersion));
        a.driver_version = drv;
        a.luid = uuid_hex(id.deviceUUID);
        a.api = "Vulkan " + std::to_string(VK_VERSION_MAJOR(p.apiVersion)) + "." + std::to_string(VK_VERSION_MINOR(p.apiVersion)) + "." +
                std::to_string(VK_VERSION_PATCH(p.apiVersion));
        out.push_back(a);
    }
    if (handles) *handles = ds;
    return out;
}

struct VkBlock { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* map = nullptr; };
struct ParamsVk { uint32_t m, n, k, rowBase, act, hasBias, vecA, vecB; };

class VulkanBackend final : public PooledBackend {
public:
    VulkanBackend(const AdapterInfo& a, const BackendRequest& r) : info_(a), req_(r) {
        if (!in_.inst) throw std::runtime_error("Vulkan: " + in_.error);
        if (a.software && !r.allow_software) throw std::runtime_error("refusing software Vulkan device '" + a.name + "' without --allow-software");
        std::vector<VkPhysicalDevice> ds;
        list(in_, &ds);
        if (a.index >= ds.size()) throw std::runtime_error("Vulkan adapter vanished");
        phys_ = ds[a.index];
        in_.vkGetPhysicalDeviceProperties(phys_, &props_);
        in_.vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
        uint32_t qn = 0;
        in_.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        in_.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, qs.data());
        family_ = qn;
        for (uint32_t i = 0; i < qn; ++i)
            if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { if (family_ == qn || (!qs[family_].timestampValidBits && qs[i].timestampValidBits)) family_ = i; }
        if (family_ == qn) throw std::runtime_error("Vulkan: no compute queue");
        timestamps_ = qs[family_].timestampValidBits != 0 && props_.limits.timestampPeriod > 0;
        float prio = 1.f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family_; qi.queueCount = 1; qi.pQueuePriorities = &prio;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
        ck(in_.vkCreateDevice(phys_, &di, nullptr, &dev_), "vkCreateDevice");
#define X(n) n = reinterpret_cast<PFN_##n>(in_.vkGetDeviceProcAddr(dev_, #n)); if (!n) throw std::runtime_error("Vulkan: missing " #n);
        BC_VK_DEVICE_FNS(X)
#undef X
        vkGetDeviceQueue(dev_, family_, 0, &queue_);
        create_objects();
        uint64_t budget = r.budget_bytes;
        if (!a.software && a.dedicated_vram > (256ull << 20)) budget = std::min<uint64_t>(budget, a.dedicated_vram - (128ull << 20));
        init_pool([this](uint64_t n) { return alloc_raw(n); }, [this](void* p) { free_raw(static_cast<VkBlock*>(p)); }, budget);
        dummy_ = alloc_raw(256);
        spirvDir_ = r.spirv_dir;
        cacheDir_ = r.cache_dir.empty() ? default_cache_dir() : r.cache_dir;
    }
    ~VulkanBackend() override {
        if (!dev_) return;
        vkDeviceWaitIdle(dev_);
        release_all();
        pool_.reset();
        if (dummy_) free_raw(static_cast<VkBlock*>(dummy_));
        if (paramsBuf_) free_raw(paramsBuf_);
        for (auto& [k, p] : pipes_) vkDestroyPipeline(dev_, p, nullptr);
        vkDestroyQueryPool(dev_, qpool_, nullptr);
        vkDestroyFence(dev_, fence_, nullptr);
        vkDestroyCommandPool(dev_, cpool_, nullptr);
        vkDestroyDescriptorPool(dev_, dpool_, nullptr);
        vkDestroyPipelineLayout(dev_, layout_, nullptr);
        vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
        vkDestroyDevice(dev_, nullptr);
    }
    const AdapterInfo& adapter() const override { return info_; }
    Capabilities capabilities() const override {
        Capabilities c;
        c.max_threads_per_group = std::min<uint32_t>(1024, props_.limits.maxComputeWorkGroupInvocations);
        c.max_shared_bytes = std::min<uint32_t>(32768, props_.limits.maxComputeSharedMemorySize);  // HLSL cs_5_0 parity
        c.max_buffer_bytes = props_.limits.maxStorageBufferRange;
        c.gpu_timestamps = timestamps_;
        c.async_readback = true;
        c.runtime_kernel_compile = !glslang().empty();
        c.shader_target = "spirv (HLSL via glslang)";
        return c;
    }
    std::string kernel_version() const override { return hlsl_kernel_version(); }
    void upload(BufferHandle h, const void* src, uint64_t bytes) override {
        wait_idle();
        std::memcpy(block(h, bytes)->map, src, bytes);
    }
    void download(BufferHandle h, void* dst, uint64_t bytes) override {
        wait_idle();
        std::memcpy(dst, block(h, bytes)->map, bytes);
    }
    uint64_t download_async(BufferHandle h, uint64_t bytes) override {
        pending_[++ticket_] = {h, bytes};
        return ticket_;
    }
    bool readback_ready(uint64_t t) override {
        return pending_.count(t) && (!inFlight_ || vkGetFenceStatus(dev_, fence_) == VK_SUCCESS);
    }
    void readback_take(uint64_t t, void* dst, uint64_t bytes) override {
        auto it = pending_.find(t);
        if (it == pending_.end()) throw std::runtime_error("unknown readback ticket");
        download(it->second.first, dst, std::min(bytes, it->second.second));
        pending_.erase(it);
    }
    void prepare_kernel(const KernelConfig& c) override { pipeline(c); }
    void release_kernel(const KernelConfig& c) override {
        auto it = pipes_.find(c.canonical());
        if (it == pipes_.end()) return;
        wait_idle();
        vkDestroyPipeline(dev_, it->second, nullptr);
        pipes_.erase(it);
    }
    DispatchTiming gemm(const GemmArgs& g, const KernelConfig& cfg, const DispatchPolicy& p) override {
        const GemmShape s = g.shape;
        if (!s.m || !s.n || !s.k) throw std::runtime_error("GEMM dimensions must be positive");
        VkBlock* A = block(g.a, uint64_t(s.m) * s.k * 4);
        VkBlock* B = block(g.b, uint64_t(s.k) * s.n * 4);
        VkBlock* C = block(g.c, uint64_t(s.m) * s.n * 4);
        VkBlock* Bias = g.has_bias ? block(g.bias, uint64_t(s.n) * 4) : static_cast<VkBlock*>(dummy_);
        if (C == A || C == B || C == Bias) throw std::runtime_error("GEMM output aliases an input (read/write hazard)");
        VkPipeline gemmPipe = pipeline(cfg);
        const bool fuse = g.fused_epilogue;
        wait_idle();
        vkResetDescriptorPool(dev_, dpool_, 0);
        vkResetCommandBuffer(cmd_, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd_, &bi);
        if (timestamps_ && p.timestamps) { vkCmdResetQueryPool(cmd_, qpool_, 0, 2); vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, 0); }
        DispatchTiming t;
        uint32_t slot = 0;
        auto dispatch = [&](VkPipeline pipe, const ParamsVk& prm, uint32_t gx, uint32_t gy) {
            if (slot >= kSlots) throw std::runtime_error("too many dispatch chunks for one call");
            std::memcpy(static_cast<uint8_t*>(paramsBuf_->map) + slot * kSlotBytes, &prm, sizeof prm);
            VkDescriptorSet set = descriptor(A, B, Bias, C, slot);
            vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(cmd_, gx, gy, 1);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            ++slot; ++t.dispatches;
        };
        const uint32_t rb = kernel_row_block(cfg);
        uint64_t rows = uint64_t(p.max_gflop_per_dispatch * 1e9 / std::max(2.0 * s.n * double(s.k), 1.0));
        rows = std::max<uint64_t>(rb, rows / rb * rb);
        rows = std::min<uint64_t>(rows, uint64_t(props_.limits.maxComputeWorkGroupCount[1]) * rb);
        const ParamsVk base{s.m, s.n, s.k, 0, 0, 0, s.k % 4 == 0 ? 1u : 0u, s.n % 4 == 0 ? 1u : 0u};
        for (uint64_t r0 = 0; r0 < s.m; r0 += rows) {
            const uint32_t chunk = uint32_t(std::min<uint64_t>(rows, s.m - r0));
            ParamsVk prm = base;
            prm.rowBase = uint32_t(r0); prm.act = fuse ? uint32_t(g.act) : 0; prm.hasBias = fuse && g.has_bias;
            uint32_t gx, gy;
            kernel_groups(cfg, s.n, chunk, gx, gy);
            dispatch(gemmPipe, prm, gx, gy);
        }
        if (!fuse && (g.has_bias || g.act != Activation::None)) {
            VkPipeline ba = pipeline_named("bias_act", "fermi_bias_act.hlsl", {});
            for (uint64_t r0 = 0; r0 < s.m; r0 += 65535) {
                ParamsVk prm = base;
                prm.rowBase = uint32_t(r0); prm.act = uint32_t(g.act); prm.hasBias = g.has_bias;
                dispatch(ba, prm, (s.n + 255) / 256, uint32_t(std::min<uint64_t>(65535, s.m - r0)));
            }
        }
        if (timestamps_ && p.timestamps) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 1);
        vkEndCommandBuffer(cmd_);
        submit();
        if (timestamps_ && p.timestamps) {
            wait_idle();
            uint64_t ts[2] = {};
            if (vkGetQueryPoolResults(dev_, qpool_, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS && ts[1] >= ts[0])
                t.gpu_ms = double(ts[1] - ts[0]) * props_.limits.timestampPeriod / 1e6;
        }
        return t;
    }
    void synchronize() override { wait_idle(); }
    bool recover(std::string& reason) override {
        reason = "Vulkan device-loss recovery is not implemented in the portable backend; restart the process";
        return false;
    }

private:
    static constexpr uint32_t kSlots = 256, kSlotBytes = 256;
    void ck(VkResult r, const char* what) {
        if (r == VK_SUCCESS) return;
        if (r == VK_ERROR_DEVICE_LOST) throw DeviceLost(std::string(what) + ": VK_ERROR_DEVICE_LOST");
        throw std::runtime_error(std::string(what) + " failed: " + std::to_string(r));
    }
    void create_objects() {
        VkDescriptorSetLayoutBinding b[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            b[i].binding = i; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            b[i].descriptorType = i == 4 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 5; li.pBindings = b;
        ck(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &dsl_), "descriptor layout");
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pi.setLayoutCount = 1; pi.pSetLayouts = &dsl_;
        ck(vkCreatePipelineLayout(dev_, &pi, nullptr, &layout_), "pipeline layout");
        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * kSlots}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlots}};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = kSlots; dp.poolSizeCount = 2; dp.pPoolSizes = ps;
        ck(vkCreateDescriptorPool(dev_, &dp, nullptr, &dpool_), "descriptor pool");
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cp.queueFamilyIndex = family_;
        ck(vkCreateCommandPool(dev_, &cp, nullptr, &cpool_), "command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = cpool_; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
        ck(vkAllocateCommandBuffers(dev_, &ca, &cmd_), "command buffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        ck(vkCreateFence(dev_, &fi, nullptr, &fence_), "fence");
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2;
        ck(vkCreateQueryPool(dev_, &qi, nullptr, &qpool_), "query pool");
        paramsBuf_ = static_cast<VkBlock*>(alloc_raw(uint64_t(kSlots) * kSlotBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT));
        if (!paramsBuf_) throw std::runtime_error("Vulkan: parameter buffer allocation failed");
    }
    void* alloc_raw(uint64_t bytes, VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        auto* b = new VkBlock;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev_, &bi, nullptr, &b->buf) != VK_SUCCESS) { delete b; return nullptr; }
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev_, b->buf, &mr);
        const VkMemoryPropertyFlags want[2] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
        for (auto w : want) {
            for (uint32_t t = 0; t < mem_.memoryTypeCount && !b->mem; ++t) {
                if (!(mr.memoryTypeBits & (1u << t)) || (mem_.memoryTypes[t].propertyFlags & w) != w) continue;
                VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ma.allocationSize = mr.size; ma.memoryTypeIndex = t;
                if (vkAllocateMemory(dev_, &ma, nullptr, &b->mem) != VK_SUCCESS) b->mem = VK_NULL_HANDLE;
            }
            if (b->mem) break;
        }
        if (!b->mem) { vkDestroyBuffer(dev_, b->buf, nullptr); delete b; return nullptr; }
        vkBindBufferMemory(dev_, b->buf, b->mem, 0);
        vkMapMemory(dev_, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map);
        return b;
    }
    void free_raw(VkBlock* b) {
        if (!b) return;
        if (b->map) vkUnmapMemory(dev_, b->mem);
        vkDestroyBuffer(dev_, b->buf, nullptr);
        vkFreeMemory(dev_, b->mem, nullptr);
        delete b;
    }
    VkBlock* block(BufferHandle h, uint64_t bytes) {
        const Entry& e = entry(h);
        if (bytes > e.bytes) throw std::runtime_error("access beyond buffer '" + e.tag + "'");
        return static_cast<VkBlock*>(e.block.raw);
    }
    VkDescriptorSet descriptor(VkBlock* a, VkBlock* b, VkBlock* bias, VkBlock* c, uint32_t slot) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool_; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl_;
        VkDescriptorSet set{};
        ck(vkAllocateDescriptorSets(dev_, &ai, &set), "descriptor set");
        VkDescriptorBufferInfo info[5] = {{a->buf, 0, VK_WHOLE_SIZE}, {b->buf, 0, VK_WHOLE_SIZE}, {bias->buf, 0, VK_WHOLE_SIZE},
                                          {c->buf, 0, VK_WHOLE_SIZE}, {paramsBuf_->buf, VkDeviceSize(slot) * kSlotBytes, sizeof(ParamsVk)}};
        VkWriteDescriptorSet w[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = set; w[i].dstBinding = i; w[i].descriptorCount = 1;
            w[i].descriptorType = i == 4 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &info[i];
        }
        vkUpdateDescriptorSets(dev_, 5, w, 0, nullptr);
        return set;
    }
    void submit() {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd_;
        ck(vkResetFences(dev_, 1, &fence_), "reset fence");
        ck(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
        inFlight_ = true;
    }
    void wait_idle() {
        if (!inFlight_) return;
        ck(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 120ull * 1000000000ull), "vkWaitForFences");
        inFlight_ = false;
    }
    static std::vector<uint32_t> read_spv(const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) return {};
        const auto n = f.tellg();
        if (n <= 0 || n % 4) return {};
        std::vector<uint32_t> w(size_t(n) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(w.data()), n);
        return w.size() > 5 && w[0] == 0x07230203 ? w : std::vector<uint32_t>{};
    }
    std::string glslang() const {
        if (const char* e = std::getenv("BC_GLSLANG")) return e;
        for (const char* dir : {"/usr/bin", "/usr/local/bin"}) {
            std::filesystem::path p = std::filesystem::path(dir) / "glslangValidator";
            std::error_code ec;
            if (std::filesystem::exists(p, ec)) return p.string();
        }
        return {};
    }
    // SPIR-V for a kernel: prebuilt file in spirv_dir, else compiled now with glslang.
    std::vector<uint32_t> spirv(const std::string& name, const std::string& source, const std::vector<std::pair<std::string, std::string>>& macros) {
        if (!spirvDir_.empty()) {
            auto w = read_spv(std::filesystem::path(spirvDir_) / (name + ".spv"));
            if (!w.empty()) return w;
        }
        std::string key = name + "|" + hlsl_kernel_version();
        const std::filesystem::path dir = std::filesystem::path(cacheDir_) / "spirv";
        const std::filesystem::path out = dir / (hex64(fnv1a64(key)) + ".spv");
        auto cached = read_spv(out);
        if (!cached.empty()) return cached;
        const std::string tool = glslang();
        if (tool.empty()) throw KernelUnavailable(name + ": no prebuilt SPIR-V and glslangValidator not found (set BC_GLSLANG)");
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        for (const char* f : {"fermi_common.hlsli", "fermi_gemm_ref.hlsl", "fermi_gemm_tiled.hlsl", "fermi_gemm_rb.hlsl", "fermi_bias_act.hlsl"}) {
            std::ofstream o(dir / f, std::ios::trunc);
            o << hlsl_source(f);
        }
        std::ostringstream cmd;
        cmd << '"' << tool << "\" -D -V -S comp -e main -DBC_VK=1";
        for (auto& [k, v] : macros) cmd << " -D" << k << "=" << v;
        cmd << " \"" << (dir / source).string() << "\" -o \"" << out.string() << "\" > \"" << (dir / "last-compile.log").string() << "\" 2>&1";
        if (std::system(cmd.str().c_str()) != 0) {
            std::ifstream lg(dir / "last-compile.log");
            std::string msg((std::istreambuf_iterator<char>(lg)), {});
            throw KernelUnavailable(name + ": glslang failed: " + msg);
        }
        auto w = read_spv(out);
        if (w.empty()) throw KernelUnavailable(name + ": glslang produced no SPIR-V");
        return w;
    }
    VkPipeline pipeline_named(const std::string& name, const std::string& source, const std::vector<std::pair<std::string, std::string>>& macros) {
        auto it = pipes_.find(name);
        if (it != pipes_.end()) return it->second;
        auto code = spirv(name, source, macros);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = code.size() * 4; si.pCode = code.data();
        VkShaderModule mod{};
        ck(vkCreateShaderModule(dev_, &si, nullptr, &mod), "shader module");
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = layout_;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = mod; ci.stage.pName = "main";
        VkPipeline p{};
        VkResult r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
        vkDestroyShaderModule(dev_, mod, nullptr);
        ck(r, "compute pipeline");
        return pipes_[name] = p;
    }
    VkPipeline pipeline(const KernelConfig& c) {
        const std::string why = check_config(c, capabilities());
        if (!why.empty()) throw KernelUnavailable(c.canonical() + ": " + why);
        return pipeline_named(c.canonical(), kernel_source_name(c), kernel_macros(c));
    }

    Instance in_;
    AdapterInfo info_;
    BackendRequest req_;
    VkPhysicalDevice phys_{};
    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceMemoryProperties mem_{};
    uint32_t family_ = 0;
    bool timestamps_ = false, inFlight_ = false;
    VkDevice dev_{};
    VkQueue queue_{};
    VkDescriptorSetLayout dsl_{};
    VkPipelineLayout layout_{};
    VkDescriptorPool dpool_{};
    VkCommandPool cpool_{};
    VkCommandBuffer cmd_{};
    VkFence fence_{};
    VkQueryPool qpool_{};
    VkBlock* paramsBuf_ = nullptr;
    void* dummy_ = nullptr;
    std::map<std::string, VkPipeline> pipes_;
    std::map<uint64_t, std::pair<BufferHandle, uint64_t>> pending_;
    uint64_t ticket_ = 0;
    std::string spirvDir_, cacheDir_;
#define X(n) PFN_##n n = nullptr;
    BC_VK_DEVICE_FNS(X)
#undef X
};

}  // namespace

std::vector<AdapterInfo> vulkan_enumerate(std::string* error) {
    Instance in;
    if (!in.inst) { if (error) *error = in.error; return {}; }
    return list(in, nullptr);
}
std::unique_ptr<ComputeBackend> vulkan_create(const AdapterInfo& a, const BackendRequest& r) {
    return std::make_unique<VulkanBackend>(a, r);
}

}  // namespace bc
#endif  // BC_HAVE_VULKAN
