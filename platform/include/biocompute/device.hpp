// BioCompute Device — backend-independent hardware abstraction layer.
#pragma once

#include "biocompute/core.hpp"

#include <functional>
#include <mutex>

namespace bc {

enum class DeviceKind : uint8_t { CPU = 0, Vulkan = 1 };

const char* device_kind_name(DeviceKind kind);

struct Device {
    DeviceKind kind = DeviceKind::CPU;
    int index = 0;

    Device() = default;
    Device(DeviceKind k, int i) : kind(k), index(i) {}
    // Accepts "cpu", "cpu:N", "gpu", "gpu:N", "vulkan:N".
    static Device parse(const std::string& text);
    std::string str() const;
    bool operator==(const Device& o) const { return kind == o.kind && index == o.index; }
    bool operator!=(const Device& o) const { return !(*this == o); }
    bool operator<(const Device& o) const {
        return kind != o.kind ? kind < o.kind : index < o.index;
    }
};

Device cpu();

struct Capabilities {
    std::string name;
    std::string api;          // "host" or "vulkan 1.x.y"
    std::string driver;
    std::string profile;      // e.g. rdna1_rx5700xt, generic, software
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint64_t memory_bytes = 0;          // device-local heap total
    uint64_t max_allocation_bytes = 0;
    uint32_t subgroup_size = 0;
    uint32_t compute_units = 0;         // CPU threads or 0 if unknown
    bool software = false;              // CPU-emulated GPU (e.g. Lavapipe)
    bool unified_memory = false;
    bool timestamps = false;
    bool fp16_storage = false;          // can hold F16 tensors
    bool fp16_compute = false;          // native F16 arithmetic kernels
    bool fp64_compute = false;
    bool int8_compute = false;
    std::string to_json() const;
};

// Opaque device allocation. Backends subclass.
struct Buffer {
    virtual ~Buffer() = default;
    size_t bytes = 0;
};

struct OpStats {
    uint64_t calls = 0;
    double host_ms = 0;
};

struct BackendStats {
    uint64_t allocations = 0;     // fresh backend allocations
    uint64_t cache_hits = 0;      // allocations served from the caching allocator
    uint64_t bytes_in_use = 0;
    uint64_t peak_bytes = 0;
    uint64_t bytes_cached = 0;
    uint64_t uploads = 0, downloads = 0;
    uint64_t upload_bytes = 0, download_bytes = 0;
    uint64_t submissions = 0, dispatches = 0;
    uint64_t fallbacks = 0;       // ops executed on CPU on this device's behalf
    double gpu_ms = 0;            // measured device time (timestamps), 0 if unavailable
    std::map<std::string, OpStats> ops;
    std::string to_json() const;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual Device device() const = 0;
    virtual const Capabilities& capabilities() const = 0;

    // Memory ownership: the returned buffer releases itself (possibly into a
    // cache) when the last owner drops it.
    virtual std::shared_ptr<Buffer> allocate(size_t bytes) = 0;
    virtual void write(Buffer& dst, size_t offset, const void* src, size_t bytes) = 0;
    virtual void read(const Buffer& src, size_t offset, void* dst, size_t bytes) = 0;
    virtual void copy(const Buffer& src, size_t src_offset, Buffer& dst, size_t dst_offset, size_t bytes) = 0;
    virtual void fill(Buffer& dst, size_t offset, size_t bytes, uint32_t pattern) = 0;

    // Submit queued work without waiting (asynchronous backends).
    virtual void flush() {}
    // Wait until all queued work has finished.
    virtual void synchronize() {}

    virtual bool supports_dtype(DType dtype, bool compute) const = 0;

    // Raw kernel compilation / dispatch for backend-native code (SPIR-V on
    // Vulkan). CPU backends report Unsupported.
    virtual void register_kernel(const std::string& name, const std::vector<uint32_t>& code);
    virtual bool has_kernel(const std::string& name) const;
    virtual void dispatch(const std::string& name, const std::vector<const Buffer*>& buffers,
                          const void* push, size_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz);

    virtual BackendStats stats() const;
    virtual void reset_stats();
    virtual void release_cached() {}
    virtual void set_memory_limit(uint64_t bytes) { memory_limit_ = bytes; }
    uint64_t memory_limit() const { return memory_limit_; }

    // Error recovery. A lost backend rejects every operation; the registry
    // creates a fresh context on the next request after reset_device().
    virtual bool healthy() const { return !lost_; }
    void mark_lost(const std::string& reason);
    const std::string& lost_reason() const { return lost_reason_; }
    // Testing hook: simulate a lost device without hardware faults.
    void inject_device_loss() { mark_lost("injected device loss (test)"); }
    void ensure_healthy() const;

    void record_op(const std::string& op, double ms);
    void record_fallback();

protected:
    mutable std::mutex stats_mutex_;
    BackendStats stats_;
    uint64_t memory_limit_ = 0;  // 0 = unlimited
    bool lost_ = false;
    std::string lost_reason_;
};

// ---- Device registry -------------------------------------------------------
std::vector<Device> enumerate_devices();
std::shared_ptr<Backend> get_backend(const Device& device);
// Drop the backend context so the next get_backend() creates a new one.
void reset_device(const Device& device);
bool vulkan_available(std::string* reason = nullptr);
std::string devices_json();
// Default device used by factory functions when none is given.
void set_default_device(const Device& device);
Device default_device();
// Number of logical CPU devices (cpu:0..N-1) for heterogeneous/distributed
// testing. All share the host but keep separate statistics.
constexpr int kMaxLogicalCpuDevices = 8;

}  // namespace bc
