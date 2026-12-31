// Internal Vulkan backend interface (dynamically loaded Vulkan 1.1).
#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "../internal.hpp"

#include <array>
#include <mutex>

namespace bc {
namespace detail {

#define BC_VK_INSTANCE_FNS(X)                     \
    X(vkDestroyInstance)                          \
    X(vkEnumeratePhysicalDevices)                 \
    X(vkGetPhysicalDeviceProperties)              \
    X(vkGetPhysicalDeviceProperties2)             \
    X(vkGetPhysicalDeviceMemoryProperties)        \
    X(vkGetPhysicalDeviceQueueFamilyProperties)   \
    X(vkEnumerateDeviceExtensionProperties)       \
    X(vkCreateDevice)                             \
    X(vkGetDeviceProcAddr)

#define BC_VK_DEVICE_FNS(X)              \
    X(vkDestroyDevice)                   \
    X(vkGetDeviceQueue)                  \
    X(vkCreateBuffer)                    \
    X(vkDestroyBuffer)                   \
    X(vkGetBufferMemoryRequirements)     \
    X(vkAllocateMemory)                  \
    X(vkFreeMemory)                      \
    X(vkBindBufferMemory)                \
    X(vkMapMemory)                       \
    X(vkUnmapMemory)                     \
    X(vkInvalidateMappedMemoryRanges)    \
    X(vkFlushMappedMemoryRanges)         \
    X(vkCreateCommandPool)               \
    X(vkDestroyCommandPool)              \
    X(vkAllocateCommandBuffers)          \
    X(vkResetCommandBuffer)              \
    X(vkBeginCommandBuffer)              \
    X(vkEndCommandBuffer)                \
    X(vkQueueSubmit)                     \
    X(vkCreateFence)                     \
    X(vkDestroyFence)                    \
    X(vkWaitForFences)                   \
    X(vkResetFences)                     \
    X(vkCreateShaderModule)              \
    X(vkDestroyShaderModule)             \
    X(vkCreateDescriptorSetLayout)       \
    X(vkDestroyDescriptorSetLayout)      \
    X(vkCreatePipelineLayout)            \
    X(vkDestroyPipelineLayout)           \
    X(vkCreateComputePipelines)          \
    X(vkDestroyPipeline)                 \
    X(vkCreatePipelineCache)             \
    X(vkDestroyPipelineCache)            \
    X(vkGetPipelineCacheData)            \
    X(vkCreateDescriptorPool)            \
    X(vkDestroyDescriptorPool)           \
    X(vkResetDescriptorPool)             \
    X(vkAllocateDescriptorSets)          \
    X(vkUpdateDescriptorSets)            \
    X(vkCmdBindPipeline)                 \
    X(vkCmdBindDescriptorSets)           \
    X(vkCmdPushConstants)                \
    X(vkCmdDispatch)                     \
    X(vkCmdPipelineBarrier)              \
    X(vkCmdCopyBuffer)                   \
    X(vkCmdFillBuffer)                   \
    X(vkCreateQueryPool)                 \
    X(vkDestroyQueryPool)                \
    X(vkCmdResetQueryPool)               \
    X(vkCmdWriteTimestamp)               \
    X(vkGetQueryPoolResults)             \
    X(vkDeviceWaitIdle)

struct VkInstanceFns {
#define BC_DECL(name) PFN_##name name = nullptr;
    BC_VK_INSTANCE_FNS(BC_DECL)
#undef BC_DECL
};

struct VkDeviceFns {
#define BC_DECL(name) PFN_##name name = nullptr;
    BC_VK_DEVICE_FNS(BC_DECL)
#undef BC_DECL
};

// Process-wide Vulkan loader + instance.
struct VulkanInstance {
    void* library = nullptr;
    PFN_vkGetInstanceProcAddr get_proc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    uint32_t api_version = 0;
    VkInstanceFns fn;
    std::vector<VkPhysicalDevice> physical;
    std::string error;
    ~VulkanInstance();
};
std::shared_ptr<VulkanInstance> vulkan_instance();

struct VkAlloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t capacity = 0;
    void* mapped = nullptr;
    bool host = false;
};

class VulkanBackend;

struct VkBuf : Buffer {
    VkAlloc alloc;
    VulkanBackend* owner = nullptr;
    ~VkBuf() override;
};

// Maximum descriptor bindings per kernel and push constant bytes.
constexpr uint32_t kVkBindings = 8;
constexpr uint32_t kVkPushBytes = 128;

class VulkanBackend final : public Backend {
public:
    VulkanBackend(std::shared_ptr<VulkanInstance> instance, int index);
    ~VulkanBackend() override;

    Device device() const override { return Device(DeviceKind::Vulkan, index_); }
    const Capabilities& capabilities() const override { return caps_; }
    std::shared_ptr<Buffer> allocate(size_t bytes) override;
    void write(Buffer& dst, size_t offset, const void* src, size_t bytes) override;
    void read(const Buffer& src, size_t offset, void* dst, size_t bytes) override;
    void copy(const Buffer& src, size_t so, Buffer& dst, size_t doff, size_t bytes) override;
    void fill(Buffer& dst, size_t offset, size_t bytes, uint32_t pattern) override;
    void flush() override;
    void synchronize() override;
    bool supports_dtype(DType dtype, bool compute) const override;
    void register_kernel(const std::string& name, const std::vector<uint32_t>& code) override;
    bool has_kernel(const std::string& name) const override;
    void dispatch(const std::string& name, const std::vector<const Buffer*>& buffers, const void* push,
                  size_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz) override;
    void release_cached() override;
    BackendStats stats() const override;

    void release(VkAlloc alloc);
    void wait_idle_for_exit();
    // Native handles for acceleration providers recording into this stream.
    VkDevice vk_device() const { return dev_; }
    VkPhysicalDevice vk_physical() const { return phys_; }
    uint32_t queue_family() const { return queue_family_; }
    const VkDeviceFns& fns() const { return fn_; }
    // Grid helper: splits a 1D group count into (x, y) with x <= 65535.
    static void grid(uint64_t groups, uint32_t* gx, uint32_t* gy);

private:
    struct Frame {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        bool recording = false;
        bool submitted = false;
        uint32_t sets = 0;
        uint32_t dispatches = 0;
        std::vector<VkAlloc> deferred;  // device buffers released while in flight
        std::vector<VkAlloc> staging;   // staging buffers used by this frame
        uint64_t serial = 0;
    };

    VkAlloc create_alloc(size_t bytes, bool host);
    void destroy_alloc(const VkAlloc& a);
    VkAlloc take_staging(size_t bytes);
    VkPipeline pipeline(const std::string& name);
    Frame& begin_frame();
    void submit_frame();
    void wait_frame(Frame& f);
    void barrier(VkCommandBuffer cmd, bool to_host);
    void check(VkResult r, const char* what);
    static size_t size_class(size_t bytes);

    std::shared_ptr<VulkanInstance> inst_;
    int index_;
    Capabilities caps_;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{};
    VkPhysicalDeviceProperties props_{};
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    uint32_t timestamp_bits_ = 0;
    VkDeviceFns fn_;
    uint32_t device_type_ = UINT32_MAX, host_type_ = UINT32_MAX;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkQueryPool query_ = VK_NULL_HANDLE;
    std::map<std::string, VkPipeline> pipelines_;
    std::map<std::string, std::vector<uint32_t>> code_;
    std::array<Frame, 2> frames_;
    uint32_t current_ = 0;
    uint64_t serial_ = 0;
    VkAlloc dummy_;
    std::multimap<size_t, VkAlloc> device_cache_, staging_cache_;
    uint64_t cached_bytes_ = 0;
    mutable std::recursive_mutex mutex_;
    std::string cache_path_;
};

VulkanBackend& vk_backend(const Tensor& t);
VkBuffer vk_buffer(const Tensor& t);

}  // namespace detail
}  // namespace bc
