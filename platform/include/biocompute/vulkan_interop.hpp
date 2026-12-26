// Advanced interop for acceleration engines (Apex Tech) that record their own
// Vulkan work. Handles are returned as void* so this header does not require
// vulkan.h. Prefer Backend::register_kernel + Backend::dispatch, which keep
// all work on BioCompute's command stream with correct synchronization.
#pragma once

#include "biocompute/tensor.hpp"

namespace bc {

struct VulkanHandles {
    void* instance = nullptr;         // VkInstance
    void* physical_device = nullptr;  // VkPhysicalDevice
    void* device = nullptr;           // VkDevice
    uint32_t queue_family = 0;
    uint32_t api_version = 0;
};

// False when `device` is not a Vulkan device or this build has no Vulkan backend.
bool vulkan_handles(const Device& device, VulkanHandles* out);
// VkBuffer of a Vulkan tensor's storage (element offset: tensor.offset()).
// The caller must synchronize() the device before using it outside BioCompute.
void* vulkan_buffer(const Tensor& tensor);

}  // namespace bc
