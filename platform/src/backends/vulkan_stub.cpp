// Used when BioCompute is built without Vulkan support: GPU devices are
// reported as unavailable and every op runs on the CPU reference backend.
#include "../internal.hpp"
#include "biocompute/vulkan_interop.hpp"

namespace bc {
namespace detail {

std::shared_ptr<Backend> create_vulkan_backend(int index) {
    fail(ErrorCode::Unsupported, "gpu:" + std::to_string(index) +
                                     " requested, but this BioCompute build has no Vulkan backend "
                                     "(rebuild with -DBIOCOMPUTE_WITH_VULKAN=ON)");
}

std::vector<VulkanSummary> vulkan_enumerate(std::string* reason) {
    if (reason) *reason = "built without Vulkan support";
    return {};
}

void register_vulkan_kernels() {}

}  // namespace detail

bool vulkan_handles(const Device&, VulkanHandles*) { return false; }
void* vulkan_buffer(const Tensor&) { fail(ErrorCode::Unsupported, "built without Vulkan support"); }

}  // namespace bc
