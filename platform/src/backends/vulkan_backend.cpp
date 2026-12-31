// Vulkan backend: dynamically loaded Vulkan 1.1, caching allocator, lazily
// batched command submission with two frames in flight, embedded SPIR-V.
#include "vulkan_backend.hpp"
#include "biocompute/vulkan_interop.hpp"

#include "bc_embedded_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef VK_API_VERSION_MAJOR
#define VK_API_VERSION_MAJOR(v) VK_VERSION_MAJOR(v)
#define VK_API_VERSION_MINOR(v) VK_VERSION_MINOR(v)
#define VK_API_VERSION_PATCH(v) VK_VERSION_PATCH(v)
#endif

namespace bc {
namespace detail {

namespace {

void* open_library() {
#if defined(_WIN32)
    if (const char* p = std::getenv("BIOCOMPUTE_VULKAN_LIBRARY")) return LoadLibraryA(p);
    return LoadLibraryA("vulkan-1.dll");
#else
    if (const char* p = std::getenv("BIOCOMPUTE_VULKAN_LIBRARY")) return dlopen(p, RTLD_NOW | RTLD_LOCAL);
    void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

void* library_symbol(void* lib, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

void close_library(void* lib) {
    if (!lib) return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(lib));
#else
    dlclose(lib);
#endif
}

// Process exit: drivers (e.g. Mesa) may tear themselves down through their
// own atexit handlers before static objects holding Vulkan devices are
// destroyed. An atexit handler registered after device creation runs first,
// waits for the GPU and then turns further Vulkan teardown into no-ops (the
// OS reclaims everything at exit).
std::atomic<bool> g_exiting{false};
std::mutex g_live_mutex;
std::vector<VulkanBackend*>& live_backends() {
    static std::vector<VulkanBackend*> v;
    return v;
}
void on_process_exit() {
    std::lock_guard<std::mutex> lock(g_live_mutex);
    for (auto* b : live_backends()) b->wait_idle_for_exit();
    g_exiting.store(true);
}

std::string version_string(uint32_t v) {
    return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." +
           std::to_string(VK_API_VERSION_PATCH(v));
}

std::string profile_for(const VkPhysicalDeviceProperties& p) {
    std::string name = p.deviceName;
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) return "software";
    if (p.vendorID == 0x1002 && name.find("5700 XT") != std::string::npos) return "rdna1_rx5700xt";
    if (p.vendorID == 0x1002 && name.find("9070 XT") != std::string::npos) return "rdna4_rx9070xt";
    if (p.vendorID == 0x1002) return "amd_generic";
    return "generic";
}

Capabilities describe(const VulkanInstance& inst, VkPhysicalDevice phys) {
    Capabilities c;
    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
    sub.pNext = &m3;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sub;
    inst.fn.vkGetPhysicalDeviceProperties2(phys, &p2);
    const auto& p = p2.properties;
    VkPhysicalDeviceMemoryProperties mem{};
    inst.fn.vkGetPhysicalDeviceMemoryProperties(phys, &mem);
    c.name = p.deviceName;
    c.api = "vulkan " + version_string(p.apiVersion);
    std::ostringstream drv;
    drv << "0x" << std::hex << p.driverVersion;
    c.driver = drv.str();
    c.profile = profile_for(p);
    c.vendor_id = p.vendorID;
    c.device_id = p.deviceID;
    uint64_t local = 0;
    bool all_host_visible = true;
    for (uint32_t i = 0; i < mem.memoryHeapCount; ++i)
        if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local += mem.memoryHeaps[i].size;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
        if ((mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            all_host_visible = false;
    c.memory_bytes = local;
    c.max_allocation_bytes = std::min<uint64_t>(m3.maxMemoryAllocationSize ? m3.maxMemoryAllocationSize : local,
                                                p.limits.maxStorageBufferRange);
    c.subgroup_size = sub.subgroupSize;
    c.software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    c.unified_memory = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || c.software || all_host_visible;
    c.timestamps = p.limits.timestampComputeAndGraphics == VK_TRUE;
    c.fp16_storage = true;    // stored as packed 16-bit words
    c.fp16_compute = false;   // F16 math is promoted to F32 kernels
    c.fp64_compute = false;
    c.int8_compute = false;
    return c;
}

}  // namespace

VulkanInstance::~VulkanInstance() {
    if (g_exiting.load()) return;  // leave the loader alone during process exit
    if (instance && fn.vkDestroyInstance) fn.vkDestroyInstance(instance, nullptr);
    close_library(library);
}

std::shared_ptr<VulkanInstance> vulkan_instance() {
    static std::mutex m;
    static std::shared_ptr<VulkanInstance> inst;
    std::lock_guard<std::mutex> lock(m);
    if (inst) return inst;
    inst = std::make_shared<VulkanInstance>();
    if (const char* off = std::getenv("BIOCOMPUTE_DISABLE_VULKAN"); off && std::string(off) == "1") {
        inst->error = "disabled by BIOCOMPUTE_DISABLE_VULKAN=1";
        return inst;
    }
    inst->library = open_library();
    if (!inst->library) {
        inst->error = "Vulkan loader not found (install a GPU driver with Vulkan support)";
        return inst;
    }
    inst->get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(library_symbol(inst->library, "vkGetInstanceProcAddr"));
    if (!inst->get_proc) {
        inst->error = "Vulkan loader lacks vkGetInstanceProcAddr";
        return inst;
    }
    auto enum_version =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(inst->get_proc(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    uint32_t loader = VK_API_VERSION_1_0;
    if (enum_version) enum_version(&loader);
    if (loader < VK_API_VERSION_1_1) {
        inst->error = "Vulkan 1.1 loader required, found " + version_string(loader);
        return inst;
    }
    auto create = reinterpret_cast<PFN_vkCreateInstance>(inst->get_proc(VK_NULL_HANDLE, "vkCreateInstance"));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "BioCompute Platform";
    app.applicationVersion = VK_MAKE_VERSION(BIOCOMPUTE_VERSION_MAJOR, BIOCOMPUTE_VERSION_MINOR, BIOCOMPUTE_VERSION_PATCH);
    app.pEngineName = "BioCompute";
    app.apiVersion = std::min<uint32_t>(loader, VK_API_VERSION_1_3);
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkResult r = create ? create(&ci, nullptr, &inst->instance) : VK_ERROR_INITIALIZATION_FAILED;
    if (r != VK_SUCCESS) {
        inst->error = "vkCreateInstance failed (" + std::to_string(int(r)) + ")";
        inst->instance = VK_NULL_HANDLE;
        return inst;
    }
    inst->api_version = app.apiVersion;
#define BC_LOAD(name) inst->fn.name = reinterpret_cast<PFN_##name>(inst->get_proc(inst->instance, #name));
    BC_VK_INSTANCE_FNS(BC_LOAD)
#undef BC_LOAD
    uint32_t n = 0;
    inst->fn.vkEnumeratePhysicalDevices(inst->instance, &n, nullptr);
    inst->physical.resize(n);
    if (n) inst->fn.vkEnumeratePhysicalDevices(inst->instance, &n, inst->physical.data());
    if (!n) inst->error = "no Vulkan physical devices";
    return inst;
}

std::vector<VulkanSummary> vulkan_enumerate(std::string* reason) {
    auto inst = vulkan_instance();
    std::vector<VulkanSummary> out;
    if (reason) *reason = inst->error;
    for (size_t i = 0; i < inst->physical.size(); ++i) {
        VkPhysicalDeviceProperties p{};
        inst->fn.vkGetPhysicalDeviceProperties(inst->physical[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_1) continue;
        VulkanSummary s;
        s.index = int(i);
        s.name = p.deviceName;
        s.caps = describe(*inst, inst->physical[i]);
        out.push_back(s);
    }
    return out;
}

std::shared_ptr<Backend> create_vulkan_backend(int index) {
    auto inst = vulkan_instance();
    BC_CHECK(inst->instance != VK_NULL_HANDLE, Unsupported, "Vulkan unavailable: " + inst->error);
    BC_CHECK(index >= 0 && size_t(index) < inst->physical.size(), InvalidArgument,
             "gpu:" + std::to_string(index) + " not found (" + std::to_string(inst->physical.size()) +
                 " Vulkan device(s) present)");
    return std::make_shared<VulkanBackend>(inst, index);
}

// ---- backend -------------------------------------------------------------------
VkBuf::~VkBuf() {
    if (owner) owner->release(alloc);
}

void VulkanBackend::check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    if (r == VK_ERROR_DEVICE_LOST) {
        mark_lost(std::string(what) + " reported VK_ERROR_DEVICE_LOST");
        fail(ErrorCode::DeviceLost, "Vulkan device lost during " + std::string(what));
    }
    if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY)
        fail(ErrorCode::OutOfMemory, std::string(what) + ": out of memory (" + std::to_string(int(r)) + ")");
    fail(ErrorCode::Internal, std::string(what) + " failed with VkResult " + std::to_string(int(r)));
}

VulkanBackend::VulkanBackend(std::shared_ptr<VulkanInstance> instance, int index)
    : inst_(std::move(instance)), index_(index) {
    phys_ = inst_->physical[size_t(index)];
    auto& ifn = inst_->fn;
    ifn.vkGetPhysicalDeviceProperties(phys_, &props_);
    ifn.vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
    caps_ = describe(*inst_, phys_);
    const auto& l = props_.limits;
    BC_CHECK(props_.apiVersion >= VK_API_VERSION_1_1, Unsupported, "device does not support Vulkan 1.1");
    BC_CHECK(l.maxPerStageDescriptorStorageBuffers >= kVkBindings && l.maxPushConstantsSize >= kVkPushBytes &&
                 l.maxComputeWorkGroupInvocations >= 256 && l.maxComputeSharedMemorySize >= 8192 &&
                 l.maxComputeWorkGroupSize[0] >= 256,
             Unsupported, std::string("device limits are below BioCompute requirements: ") + props_.deviceName);

    uint32_t qn = 0;
    ifn.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    ifn.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, qs.data());
    uint32_t pick = qn;
    for (uint32_t i = 0; i < qn; ++i) {
        if (!(qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qs[i].queueCount) continue;
        if (pick == qn || (!qs[pick].timestampValidBits && qs[i].timestampValidBits)) pick = i;
    }
    BC_CHECK(pick < qn, Unsupported, "no compute queue on " + caps_.name);
    queue_family_ = pick;
    timestamp_bits_ = qs[pick].timestampValidBits;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = queue_family_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    check(ifn.vkCreateDevice(phys_, &di, nullptr, &dev_), "vkCreateDevice");
#define BC_LOAD(name) fn_.name = reinterpret_cast<PFN_##name>(ifn.vkGetDeviceProcAddr(dev_, #name));
    BC_VK_DEVICE_FNS(BC_LOAD)
#undef BC_LOAD
    fn_.vkGetDeviceQueue(dev_, queue_family_, 0, &queue_);

    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
        auto f = mem_.memoryTypes[i].propertyFlags;
        if (device_type_ == UINT32_MAX && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) device_type_ = i;
        bool host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (host && (host_type_ == UINT32_MAX || ((f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
                                                   !(mem_.memoryTypes[host_type_].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))))
            host_type_ = i;
    }
    BC_CHECK(host_type_ != UINT32_MAX, Unsupported, "no host-visible coherent memory type");
    if (device_type_ == UINT32_MAX) device_type_ = host_type_;

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = queue_family_;
    check(fn_.vkCreateCommandPool(dev_, &cp, nullptr, &cmd_pool_), "vkCreateCommandPool");
    for (auto& f : frames_) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmd_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        check(fn_.vkAllocateCommandBuffers(dev_, &ai, &f.cmd), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(fn_.vkCreateFence(dev_, &fi, nullptr, &f.fence), "vkCreateFence");
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 * kVkBindings};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1024;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &ps;
        check(fn_.vkCreateDescriptorPool(dev_, &dp, nullptr, &f.pool), "vkCreateDescriptorPool");
    }
    std::array<VkDescriptorSetLayoutBinding, kVkBindings> b{};
    for (uint32_t i = 0; i < kVkBindings; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = kVkBindings;
    dl.pBindings = b.data();
    check(fn_.vkCreateDescriptorSetLayout(dev_, &dl, nullptr, &dsl_), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, kVkPushBytes};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &dsl_;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pr;
    check(fn_.vkCreatePipelineLayout(dev_, &pl, nullptr, &layout_), "vkCreatePipelineLayout");

    std::vector<char> initial;
    if (const char* path = std::getenv("BIOCOMPUTE_PIPELINE_CACHE")) {
        cache_path_ = std::string(path) + "." + std::to_string(props_.vendorID) + "." + std::to_string(props_.deviceID);
        std::ifstream f(cache_path_, std::ios::binary);
        if (f) initial.assign(std::istreambuf_iterator<char>(f), {});
        if (initial.size() >= sizeof(VkPipelineCacheHeaderVersionOne)) {
            VkPipelineCacheHeaderVersionOne h{};
            std::memcpy(&h, initial.data(), sizeof(h));
            if (h.vendorID != props_.vendorID || h.deviceID != props_.deviceID ||
                std::memcmp(h.pipelineCacheUUID, props_.pipelineCacheUUID, VK_UUID_SIZE) != 0)
                initial.clear();
        } else {
            initial.clear();
        }
    }
    VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pc.initialDataSize = initial.size();
    pc.pInitialData = initial.empty() ? nullptr : initial.data();
    check(fn_.vkCreatePipelineCache(dev_, &pc, nullptr, &cache_), "vkCreatePipelineCache");

    if (timestamp_bits_ && props_.limits.timestampComputeAndGraphics) {
        VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = 4;
        check(fn_.vkCreateQueryPool(dev_, &qp, nullptr, &query_), "vkCreateQueryPool");
    }
    for (const auto& k : kEmbeddedKernels) code_[k.name] = std::vector<uint32_t>(k.words, k.words + k.count);
    dummy_ = create_alloc(256, false);
    BC_CHECK(dummy_.buffer != VK_NULL_HANDLE, OutOfMemory, "cannot allocate Vulkan placeholder buffer");
    {
        std::lock_guard<std::mutex> lock(g_live_mutex);
        live_backends().push_back(this);
        static std::once_flag registered;
        std::call_once(registered, [] { std::atexit(on_process_exit); });
    }
}

void VulkanBackend::wait_idle_for_exit() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!dev_ || lost_) return;
    try {
        submit_frame();
    } catch (...) {
    }
    fn_.vkDeviceWaitIdle(dev_);
}

VulkanBackend::~VulkanBackend() {
    {
        std::lock_guard<std::mutex> live(g_live_mutex);
        auto& v = live_backends();
        v.erase(std::remove(v.begin(), v.end(), this), v.end());
    }
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!dev_ || g_exiting.load()) return;
    if (!lost_) {
        try {
            synchronize();
        } catch (...) {
        }
    }
    fn_.vkDeviceWaitIdle(dev_);
    if (!cache_path_.empty() && cache_) {
        size_t n = 0;
        if (fn_.vkGetPipelineCacheData(dev_, cache_, &n, nullptr) == VK_SUCCESS && n) {
            std::vector<char> data(n);
            if (fn_.vkGetPipelineCacheData(dev_, cache_, &n, data.data()) == VK_SUCCESS) {
                std::ofstream f(cache_path_, std::ios::binary);
                f.write(data.data(), std::streamsize(n));
            }
        }
    }
    for (auto& f : frames_) {
        for (auto& a : f.deferred) destroy_alloc(a);
        for (auto& a : f.staging) destroy_alloc(a);
        if (f.fence) fn_.vkDestroyFence(dev_, f.fence, nullptr);
        if (f.pool) fn_.vkDestroyDescriptorPool(dev_, f.pool, nullptr);
    }
    for (auto& [k, a] : device_cache_) destroy_alloc(a);
    for (auto& [k, a] : staging_cache_) destroy_alloc(a);
    destroy_alloc(dummy_);
    for (auto& [k, p] : pipelines_) fn_.vkDestroyPipeline(dev_, p, nullptr);
    if (query_) fn_.vkDestroyQueryPool(dev_, query_, nullptr);
    if (cache_) fn_.vkDestroyPipelineCache(dev_, cache_, nullptr);
    if (layout_) fn_.vkDestroyPipelineLayout(dev_, layout_, nullptr);
    if (dsl_) fn_.vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
    if (cmd_pool_) fn_.vkDestroyCommandPool(dev_, cmd_pool_, nullptr);
    fn_.vkDestroyDevice(dev_, nullptr);
}

size_t VulkanBackend::size_class(size_t bytes) {
    if (bytes <= 256) return 256;
    if (bytes <= (size_t(1) << 20)) {
        size_t s = 256;
        while (s < bytes) s <<= 1;
        return s;
    }
    const size_t mb = size_t(1) << 20;
    return (bytes + mb - 1) / mb * mb;
}

VkAlloc VulkanBackend::create_alloc(size_t bytes, bool host) {
    VkAlloc a;
    a.capacity = bytes;
    a.host = host;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (fn_.vkCreateBuffer(dev_, &bi, nullptr, &a.buffer) != VK_SUCCESS) return VkAlloc{};
    VkMemoryRequirements req{};
    fn_.vkGetBufferMemoryRequirements(dev_, a.buffer, &req);
    uint32_t type = host ? host_type_ : device_type_;
    if (!(req.memoryTypeBits & (1u << type))) {
        type = UINT32_MAX;
        for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
            bool ok = req.memoryTypeBits & (1u << i);
            if (host) ok = ok && (mem_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                           (mem_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (ok) { type = i; break; }
        }
    }
    VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mi.allocationSize = req.size;
    mi.memoryTypeIndex = type;
    if (type == UINT32_MAX || fn_.vkAllocateMemory(dev_, &mi, nullptr, &a.memory) != VK_SUCCESS) {
        fn_.vkDestroyBuffer(dev_, a.buffer, nullptr);
        return VkAlloc{};
    }
    fn_.vkBindBufferMemory(dev_, a.buffer, a.memory, 0);
    if (host && fn_.vkMapMemory(dev_, a.memory, 0, VK_WHOLE_SIZE, 0, &a.mapped) != VK_SUCCESS) {
        destroy_alloc(a);
        return VkAlloc{};
    }
    return a;
}

void VulkanBackend::destroy_alloc(const VkAlloc& a) {
    if (a.mapped) fn_.vkUnmapMemory(dev_, a.memory);
    if (a.buffer) fn_.vkDestroyBuffer(dev_, a.buffer, nullptr);
    if (a.memory) fn_.vkFreeMemory(dev_, a.memory, nullptr);
}

std::shared_ptr<Buffer> VulkanBackend::allocate(size_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    size_t size = size_class(std::max<size_t>(bytes, 4));
    VkAlloc a;
    auto it = device_cache_.find(size);
    if (it != device_cache_.end()) {
        a = it->second;
        device_cache_.erase(it);
        cached_bytes_ -= a.capacity;
        std::lock_guard<std::mutex> s(stats_mutex_);
        ++stats_.cache_hits;
    } else {
        if (memory_limit_) {
            uint64_t in_use;
            {
                std::lock_guard<std::mutex> s(stats_mutex_);
                in_use = stats_.bytes_in_use;
            }
            if (in_use + size > memory_limit_)
                fail(ErrorCode::OutOfMemory, "allocation of " + std::to_string(bytes) + " bytes exceeds the " +
                                                 device().str() + " memory limit (" + std::to_string(memory_limit_) +
                                                 " bytes, " + std::to_string(in_use) + " in use)");
        }
        a = create_alloc(size, false);
        if (!a.buffer) {
            // Memory pressure: drain in-flight work and the cache, then retry once.
            synchronize();
            release_cached();
            a = create_alloc(size, false);
        }
        BC_CHECK(a.buffer != VK_NULL_HANDLE, OutOfMemory,
                 "Vulkan allocation of " + std::to_string(bytes) + " bytes failed on " + caps_.name);
        std::lock_guard<std::mutex> s(stats_mutex_);
        ++stats_.allocations;
    }
    {
        std::lock_guard<std::mutex> s(stats_mutex_);
        stats_.bytes_in_use += a.capacity;
        stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.bytes_in_use);
    }
    auto buf = std::make_shared<VkBuf>();
    buf->alloc = a;
    buf->bytes = bytes;
    buf->owner = this;
    return buf;
}

void VulkanBackend::release(VkAlloc a) {
    if (g_exiting.load()) return;  // driver may already be torn down
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    {
        std::lock_guard<std::mutex> s(stats_mutex_);
        stats_.bytes_in_use -= a.capacity;
    }
    Frame& cur = frames_[current_];
    Frame& prev = frames_[current_ ^ 1u];
    if (cur.recording) cur.deferred.push_back(a);
    else if (prev.submitted) prev.deferred.push_back(a);
    else if (cur.submitted) cur.deferred.push_back(a);
    else {
        uint64_t cap = std::max<uint64_t>(uint64_t(256) << 20, caps_.memory_bytes / 4);
        if (cached_bytes_ + a.capacity > cap || lost_) {
            destroy_alloc(a);
        } else {
            device_cache_.emplace(a.capacity, a);
            cached_bytes_ += a.capacity;
        }
    }
}

void VulkanBackend::release_cached() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    for (auto& [k, a] : device_cache_) destroy_alloc(a);
    for (auto& [k, a] : staging_cache_) destroy_alloc(a);
    device_cache_.clear();
    staging_cache_.clear();
    cached_bytes_ = 0;
}

BackendStats VulkanBackend::stats() const {
    BackendStats s = Backend::stats();
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    s.bytes_cached = cached_bytes_;
    return s;
}

VkAlloc VulkanBackend::take_staging(size_t bytes) {
    size_t size = size_class(bytes);
    auto it = staging_cache_.find(size);
    if (it != staging_cache_.end()) {
        VkAlloc a = it->second;
        staging_cache_.erase(it);
        return a;
    }
    VkAlloc a = create_alloc(size, true);
    if (!a.buffer) {
        synchronize();
        release_cached();
        a = create_alloc(size, true);
    }
    BC_CHECK(a.buffer != VK_NULL_HANDLE, OutOfMemory, "staging allocation of " + std::to_string(bytes) + " bytes failed");
    return a;
}

void VulkanBackend::barrier(VkCommandBuffer cmd, bool to_host) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                       VK_ACCESS_TRANSFER_WRITE_BIT | (to_host ? VK_ACCESS_HOST_READ_BIT : 0);
    VkPipelineStageFlags src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkPipelineStageFlags dst = src | (to_host ? VK_PIPELINE_STAGE_HOST_BIT : 0);
    fn_.vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

VulkanBackend::Frame& VulkanBackend::begin_frame() {
    Frame& f = frames_[current_];
    if (f.recording) return f;
    if (f.submitted) wait_frame(f);
    check(fn_.vkResetDescriptorPool(dev_, f.pool, 0), "vkResetDescriptorPool");
    check(fn_.vkResetCommandBuffer(f.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(fn_.vkBeginCommandBuffer(f.cmd, &bi), "vkBeginCommandBuffer");
    if (query_) {
        fn_.vkCmdResetQueryPool(f.cmd, query_, current_ * 2, 2);
        fn_.vkCmdWriteTimestamp(f.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_, current_ * 2);
    }
    f.recording = true;
    f.sets = 0;
    f.dispatches = 0;
    return f;
}

void VulkanBackend::submit_frame() {
    Frame& f = frames_[current_];
    if (!f.recording) return;
    if (query_) fn_.vkCmdWriteTimestamp(f.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_, current_ * 2 + 1);
    check(fn_.vkEndCommandBuffer(f.cmd), "vkEndCommandBuffer");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.cmd;
    f.recording = false;
    check(fn_.vkQueueSubmit(queue_, 1, &si, f.fence), "vkQueueSubmit");
    f.submitted = true;
    f.serial = ++serial_;
    {
        std::lock_guard<std::mutex> s(stats_mutex_);
        ++stats_.submissions;
    }
    current_ ^= 1u;
}

void VulkanBackend::wait_frame(Frame& f) {
    if (!f.submitted) return;
    check(fn_.vkWaitForFences(dev_, 1, &f.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    uint32_t idx = uint32_t(&f - frames_.data());
    if (query_) {
        uint64_t ts[2] = {0, 0};
        if (fn_.vkGetQueryPoolResults(dev_, query_, idx * 2, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            uint64_t d = ts[1] - ts[0];
            if (timestamp_bits_ < 64) d &= (uint64_t(1) << timestamp_bits_) - 1;
            std::lock_guard<std::mutex> s(stats_mutex_);
            stats_.gpu_ms += double(d) * double(props_.limits.timestampPeriod) / 1e6;
        }
    }
    check(fn_.vkResetFences(dev_, 1, &f.fence), "vkResetFences");
    f.submitted = false;
    uint64_t cap = std::max<uint64_t>(uint64_t(256) << 20, caps_.memory_bytes / 4);
    for (auto& a : f.deferred) {
        if (cached_bytes_ + a.capacity > cap) {
            destroy_alloc(a);
        } else {
            device_cache_.emplace(a.capacity, a);
            cached_bytes_ += a.capacity;
        }
    }
    f.deferred.clear();
    for (auto& a : f.staging) {
        if (staging_cache_.size() < 32) staging_cache_.emplace(a.capacity, a);
        else destroy_alloc(a);
    }
    f.staging.clear();
}

void VulkanBackend::flush() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    submit_frame();
}

void VulkanBackend::synchronize() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    submit_frame();
    for (auto& f : frames_) wait_frame(f);
}

void VulkanBackend::write(Buffer& dst, size_t offset, const void* src, size_t bytes) {
    if (!bytes) return;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    auto& d = static_cast<VkBuf&>(dst);
    BC_CHECK(offset + bytes <= d.alloc.capacity, InvalidArgument, "Vulkan write out of bounds");
    VkAlloc s = take_staging(bytes);
    std::memcpy(s.mapped, src, bytes);
    Frame& f = begin_frame();
    f.staging.push_back(s);
    VkBufferCopy region{0, offset, bytes};
    fn_.vkCmdCopyBuffer(f.cmd, s.buffer, d.alloc.buffer, 1, &region);
    barrier(f.cmd, false);
    std::lock_guard<std::mutex> st(stats_mutex_);
    ++stats_.uploads;
    stats_.upload_bytes += bytes;
}

void VulkanBackend::read(const Buffer& src, size_t offset, void* dst, size_t bytes) {
    if (!bytes) return;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    auto& s = static_cast<const VkBuf&>(src);
    BC_CHECK(offset + bytes <= s.alloc.capacity, InvalidArgument, "Vulkan read out of bounds");
    VkAlloc st = take_staging(bytes);
    Frame& f = begin_frame();
    uint32_t idx = current_;
    VkBufferCopy region{offset, 0, bytes};
    fn_.vkCmdCopyBuffer(f.cmd, s.alloc.buffer, st.buffer, 1, &region);
    barrier(f.cmd, true);
    submit_frame();
    wait_frame(frames_[idx]);
    // Copy out before the staging buffer can be recycled.
    std::memcpy(dst, st.mapped, bytes);
    if (staging_cache_.size() < 32) staging_cache_.emplace(st.capacity, st);
    else destroy_alloc(st);
    std::lock_guard<std::mutex> l(stats_mutex_);
    ++stats_.downloads;
    stats_.download_bytes += bytes;
}

void VulkanBackend::copy(const Buffer& src, size_t so, Buffer& dst, size_t doff, size_t bytes) {
    if (!bytes) return;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    auto& s = static_cast<const VkBuf&>(src);
    auto& d = static_cast<VkBuf&>(dst);
    BC_CHECK(so + bytes <= s.alloc.capacity && doff + bytes <= d.alloc.capacity, InvalidArgument,
             "Vulkan copy out of bounds");
    Frame& f = begin_frame();
    VkBufferCopy region{so, doff, bytes};
    fn_.vkCmdCopyBuffer(f.cmd, s.alloc.buffer, d.alloc.buffer, 1, &region);
    barrier(f.cmd, false);
}

void VulkanBackend::fill(Buffer& dst, size_t offset, size_t bytes, uint32_t pattern) {
    if (!bytes) return;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    auto& d = static_cast<VkBuf&>(dst);
    BC_CHECK(offset % 4 == 0 && bytes % 4 == 0 && offset + bytes <= d.alloc.capacity, InvalidArgument,
             "Vulkan fill must be 4-byte aligned and in bounds");
    Frame& f = begin_frame();
    fn_.vkCmdFillBuffer(f.cmd, d.alloc.buffer, offset, bytes, pattern);
    barrier(f.cmd, false);
}

bool VulkanBackend::supports_dtype(DType dtype, bool compute) const {
    if (!compute) return true;
    return dtype == DType::F32 || dtype == DType::I32;
}

void VulkanBackend::register_kernel(const std::string& name, const std::vector<uint32_t>& code) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    BC_CHECK(code.size() >= 5 && code[0] == 0x07230203u, InvalidArgument, "kernel '" + name + "' is not SPIR-V");
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) {
        synchronize();
        fn_.vkDestroyPipeline(dev_, it->second, nullptr);
        pipelines_.erase(it);
    }
    code_[name] = code;
}

bool VulkanBackend::has_kernel(const std::string& name) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return code_.count(name) != 0;
}

VkPipeline VulkanBackend::pipeline(const std::string& name) {
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) return it->second;
    auto code = code_.find(name);
    BC_CHECK(code != code_.end(), Unsupported, "Vulkan kernel '" + name + "' is not registered");
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = code->second.size() * 4;
    sm.pCode = code->second.data();
    VkShaderModule module;
    check(fn_.vkCreateShaderModule(dev_, &sm, nullptr, &module), "vkCreateShaderModule");
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = layout_;
    VkPipeline p;
    VkResult r = fn_.vkCreateComputePipelines(dev_, cache_, 1, &ci, nullptr, &p);
    fn_.vkDestroyShaderModule(dev_, module, nullptr);
    check(r, ("pipeline " + name).c_str());
    pipelines_[name] = p;
    return p;
}

void VulkanBackend::grid(uint64_t groups, uint32_t* gx, uint32_t* gy) {
    groups = std::max<uint64_t>(groups, 1);
    *gx = uint32_t(std::min<uint64_t>(groups, 65535));
    *gy = uint32_t((groups + *gx - 1) / *gx);
    BC_CHECK(*gy <= 65535, InvalidArgument, "dispatch too large");
}

void VulkanBackend::dispatch(const std::string& name, const std::vector<const Buffer*>& buffers, const void* push,
                             size_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ensure_healthy();
    BC_CHECK(buffers.size() <= kVkBindings && push_bytes <= kVkPushBytes, InvalidArgument,
             "kernel '" + name + "' exceeds binding or push-constant limits");
    if (!gx || !gy || !gz) return;
    VkPipeline pipe = pipeline(name);
    Frame* f = &begin_frame();
    if (f->sets >= 1024) {
        submit_frame();
        f = &begin_frame();
    }
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = f->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl_;
    VkDescriptorSet set;
    check(fn_.vkAllocateDescriptorSets(dev_, &ai, &set), "vkAllocateDescriptorSets");
    ++f->sets;
    std::array<VkDescriptorBufferInfo, kVkBindings> infos{};
    std::array<VkWriteDescriptorSet, kVkBindings> writes{};
    for (uint32_t i = 0; i < kVkBindings; ++i) {
        const auto* b = i < buffers.size() ? static_cast<const VkBuf*>(buffers[i]) : nullptr;
        infos[i].buffer = b ? b->alloc.buffer : dummy_.buffer;
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    fn_.vkUpdateDescriptorSets(dev_, kVkBindings, writes.data(), 0, nullptr);
    fn_.vkCmdBindPipeline(f->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    fn_.vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    uint8_t pc[kVkPushBytes] = {};
    if (push && push_bytes) std::memcpy(pc, push, push_bytes);
    fn_.vkCmdPushConstants(f->cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, kVkPushBytes, pc);
    fn_.vkCmdDispatch(f->cmd, gx, gy, gz);
    barrier(f->cmd, false);
    ++f->dispatches;
    {
        std::lock_guard<std::mutex> s(stats_mutex_);
        ++stats_.dispatches;
    }
    // Keep the GPU fed: submit long batches without waiting.
    if (f->dispatches >= 256) submit_frame();
}

VulkanBackend& vk_backend(const Tensor& t) {
    BC_CHECK(t.device().kind == DeviceKind::Vulkan, DeviceMismatch, "expected a Vulkan tensor");
    return static_cast<VulkanBackend&>(t.backend());
}

VkBuffer vk_buffer(const Tensor& t) { return static_cast<VkBuf*>(t.storage()->buffer.get())->alloc.buffer; }

}  // namespace detail

bool vulkan_handles(const Device& device, VulkanHandles* out) {
    if (device.kind != DeviceKind::Vulkan || !out) return false;
    auto backend = std::dynamic_pointer_cast<detail::VulkanBackend>(get_backend(device));
    if (!backend) return false;
    auto inst = detail::vulkan_instance();
    out->instance = reinterpret_cast<void*>(inst->instance);
    out->physical_device = reinterpret_cast<void*>(backend->vk_physical());
    out->device = reinterpret_cast<void*>(backend->vk_device());
    out->queue_family = backend->queue_family();
    out->api_version = inst->api_version;
    return true;
}

void* vulkan_buffer(const Tensor& tensor) {
    return reinterpret_cast<void*>(detail::vk_buffer(tensor));
}

}  // namespace bc
