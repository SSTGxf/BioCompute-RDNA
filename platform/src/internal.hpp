// Internal helpers shared by backend and op implementation files.
#pragma once

#include "biocompute/autograd.hpp"
#include "biocompute/device.hpp"
#include "biocompute/ops.hpp"
#include "biocompute/tensor.hpp"

#include <chrono>
#include <functional>

namespace bc {
namespace detail {

// ---- backends ------------------------------------------------------------
std::shared_ptr<Backend> create_cpu_backend(int index);
std::shared_ptr<Backend> create_vulkan_backend(int index);

struct VulkanSummary {
    int index = 0;
    std::string name;
    Capabilities caps;
};
// Enumerates Vulkan physical devices without creating logical devices.
std::vector<VulkanSummary> vulkan_enumerate(std::string* reason);

// CPU buffer exposes raw memory.
struct CpuBuffer : Buffer {
    void* data = nullptr;
    std::function<void(CpuBuffer*)> release;
    ~CpuBuffer() override { if (release) release(this); }
};

void* cpu_ptr(const Tensor& t);  // address of element 0 (includes offset)
template <class T> T* cpu_data(const Tensor& t) { return static_cast<T*>(cpu_ptr(t)); }

// Thread pool parallel loop over [0, n) in chunks.
void parallel_for(int64_t n, int64_t grain, const std::function<void(int64_t, int64_t)>& fn);
int cpu_threads();

// ---- op registration -----------------------------------------------------
void register_core_ops();          // schemas, backward formulas, composites
void register_cpu_kernels();
void register_vulkan_kernels();
void ensure_ops_registered();

// Strided iteration helper: maps a linear logical index to element offsets.
struct StridedIndexer {
    Shape shape;
    std::vector<Shape> strides;   // one per operand
    std::vector<int64_t> offsets;
    StridedIndexer(const Shape& s, const std::vector<const Tensor*>& operands);
    // Fills offs[k] for the element at linear index i.
    void offsets_at(int64_t i, int64_t* offs) const;
};

// Broadcast strides of `t` to `shape` (stride 0 on broadcast dims).
Shape broadcast_strides(const Tensor& t, const Shape& shape);

// Can the batch dimensions [0, rank-2) of t be addressed with one stride?
bool batch_collapsible(const Tensor& t, int64_t* batch_stride);

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Raw device transfer outside autograd and tracing (defined in runtime.cpp).
Tensor transfer(const Tensor& t, const Device& target);

// Tensor that shares data with t but has no autograd history.
Tensor alias(const Tensor& t);
Tensor empty_like(const Tensor& t, DType dtype);
Tensor empty_on(const Shape& shape, DType dtype, const Device& device);

// Dispatcher nesting depth (graph tracing records depth-0 calls only).
int& dispatch_depth();

// Device whose kernel is currently executing (CPU kernels allocate outputs on
// the same logical CPU device as their inputs).
Device& kernel_device();

// Registry without lazy registration (used while registering built-ins).
OpRegistry& raw_registry();

}  // namespace detail
}  // namespace bc
