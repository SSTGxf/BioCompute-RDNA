// BioCompute unified compute backend interface (Project Fermi, DX11 backend v0.1).
//
// One interface for the CPU reference, portable Vulkan and native Direct3D 11 backends; future
// CUDA or other CPU backends implement the same class. The Apex Vulkan training runtime keeps
// its own specialised executables (src/apex_v2.cpp and friends) and is not routed through this
// layer, so its performance and checkpoints are unaffected.
#pragma once
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bc {

enum class BackendKind { Cpu, Vulkan, Dx11 };
const char* to_string(BackendKind k);
bool parse_backend(const std::string& s, BackendKind& out);  // "cpu", "vulkan", "dx11"

struct AdapterInfo {
    BackendKind backend = BackendKind::Cpu;
    uint32_t index = 0;             // index within its backend's enumeration
    std::string name;
    uint32_t vendor_id = 0, device_id = 0, subsys_id = 0, revision = 0;
    std::string driver_version;     // "unavailable" when the API does not expose it
    std::string luid;               // DXGI LUID or Vulkan device UUID (hex)
    uint64_t dedicated_vram = 0, shared_memory = 0;
    bool software = false;          // WARP, Basic Render Driver, lavapipe/llvmpipe, CPU
    bool integrated = false;
    std::string api;                // "Direct3D 11 feature level 11_0", "Vulkan 1.1", ...
};

struct Capabilities {
    uint32_t max_threads_per_group = 0;
    uint32_t max_shared_bytes = 0;
    uint64_t max_buffer_bytes = 0;
    bool gpu_timestamps = false;
    bool async_readback = false;
    bool runtime_kernel_compile = false;  // can build Catalyst candidates on the fly
    std::string shader_target;            // "cs_5_0", "spirv1.0", "native"
};

enum class Activation : uint32_t { None = 0, Relu = 1, Gelu = 2 };
const char* to_string(Activation a);

struct GemmShape { uint32_t m = 0, n = 0, k = 0; };
inline double gemm_flops(const GemmShape& s) { return 2.0 * s.m * double(s.n) * s.k; }

// Kernel configuration. Families: 0 reference (F0), 1 one-output-per-thread tiled (F1-F3),
// 2 register-blocked template (F4-F8 and Catalyst candidates).
struct KernelConfig {
    std::string id;  // "F0".."F8" or canonical "tl_..."/"rb_..." for generated candidates
    int family = 2;
    uint32_t bm = 64, bn = 64, bk = 16, tm = 4, tn = 4, pad = 1;
    bool vec = false, unroll = false, dbuf = false;
    std::string canonical() const;  // stable configuration string (ids F4..F8 map to rb_...)
    uint32_t threads() const;
    uint32_t shared_bytes() const;
};

struct BufferHandle {
    uint32_t id = 0;
    explicit operator bool() const { return id != 0; }
};

struct GemmArgs {
    BufferHandle a, b, bias, c;
    GemmShape shape;
    Activation act = Activation::None;
    bool has_bias = false;
    bool fused_epilogue = true;  // false: GEMM then a separate bias/activation pass
};

struct DispatchPolicy {
    // Upper bound of work per dispatch, so one dispatch never approaches the Windows TDR
    // watchdog (2 s by default). Larger problems are split into row chunks.
    double max_gflop_per_dispatch = 4.0;
    bool timestamps = true;
};

struct DispatchTiming {
    double gpu_ms = std::numeric_limits<double>::quiet_NaN();  // NaN: no valid GPU timing
    bool disjoint = false;    // timestamp frequency changed; sample must be discarded
    uint32_t dispatches = 0;
    double host_ms = std::numeric_limits<double>::quiet_NaN();  // idle GPU -> completion event, host clock
    double raw_timestamp_ms = std::numeric_limits<double>::quiet_NaN();
    const char* source = "gpu-timestamp";  // or "host-event" when timestamps were implausible
};

struct MemoryStats {
    uint64_t budget = 0, in_use = 0, cached = 0, peak_in_use = 0, peak_total = 0;
    uint64_t requests = 0, reuses = 0, raw_allocations = 0, raw_frees = 0, failures = 0, evictions = 0;
    uint64_t os_budget = 0, os_usage = 0;  // DXGI/VK_EXT_memory_budget when available, else 0
    std::map<std::string, uint64_t> by_tag;
};

// Thrown for recoverable situations the caller may handle.
struct OutOfBudget : std::runtime_error { using std::runtime_error::runtime_error; };
struct DeviceLost : std::runtime_error { using std::runtime_error::runtime_error; };
struct KernelUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    virtual const AdapterInfo& adapter() const = 0;
    virtual Capabilities capabilities() const = 0;

    virtual BufferHandle create_buffer(uint64_t bytes, const std::string& tag) = 0;
    virtual void release(BufferHandle h) = 0;
    virtual uint64_t buffer_size(BufferHandle h) const = 0;
    virtual void upload(BufferHandle h, const void* src, uint64_t bytes) = 0;
    virtual void download(BufferHandle h, void* dst, uint64_t bytes) = 0;
    // Asynchronous readback: copy into a staging buffer now, collect later without stalling.
    virtual uint64_t download_async(BufferHandle h, uint64_t bytes) = 0;
    virtual bool readback_ready(uint64_t ticket) = 0;
    virtual void readback_take(uint64_t ticket, void* dst, uint64_t bytes) = 0;

    virtual void prepare_kernel(const KernelConfig& cfg) = 0;  // compile/cache; throws KernelUnavailable
    // Drops a compiled kernel (bytecode disk cache is kept). Used by the tuner so a sweep over
    // hundreds of candidates does not keep every pipeline resident.
    virtual void release_kernel(const KernelConfig&) {}
    virtual DispatchTiming gemm(const GemmArgs& args, const KernelConfig& cfg, const DispatchPolicy& p) = 0;
    virtual void synchronize() = 0;

    virtual MemoryStats memory_stats() const = 0;
    virtual void set_memory_budget(uint64_t bytes) = 0;
    virtual void trim_memory() = 0;
    // After DeviceLost: recreate the device on the same adapter. All buffers become invalid.
    virtual bool recover(std::string& reason) = 0;
    virtual std::string kernel_version() const = 0;  // hash of kernel sources in use
};

struct BackendRequest {
    std::string backend = "auto";   // auto | cpu | vulkan | dx11
    std::string adapter = "auto";   // auto | <index> | name substring | vendor:10de | warp
    bool allow_software = false;    // never true for hardware benchmarks
    uint64_t budget_bytes = 1024ull << 20;
    std::string cache_dir;          // shader/bytecode cache; empty = platform default
    std::string spirv_dir;          // Vulkan: prebuilt SPIR-V of the HLSL kernels
};

// Enumerate every adapter of every backend compiled in and loadable on this machine.
// Backends that fail to load are reported in `errors`, never silently replaced.
std::vector<AdapterInfo> enumerate_adapters(std::vector<std::string>* errors = nullptr);
// Selects and creates a backend. Throws with a precise reason, including when only a
// software adapter matches and allow_software is false.
std::unique_ptr<ComputeBackend> create_backend(const BackendRequest& req, std::string* selection_log = nullptr);
// Ranking used by "auto": hardware before software, discrete before integrated, more dedicated
// memory first, then Vulkan before DX11 on the same device (Apex remains the Radeon path).
std::vector<AdapterInfo> rank_adapters(std::vector<AdapterInfo> all, bool allow_software);
bool adapter_matches(const AdapterInfo& a, const std::string& selector);

// Backend factories (defined only when compiled in).
std::vector<AdapterInfo> cpu_enumerate();
std::unique_ptr<ComputeBackend> cpu_create(const AdapterInfo&, const BackendRequest&);
#ifdef BC_HAVE_VULKAN
std::vector<AdapterInfo> vulkan_enumerate(std::string* error);
std::unique_ptr<ComputeBackend> vulkan_create(const AdapterInfo&, const BackendRequest&);
#endif
#ifdef BC_HAVE_DX11
std::vector<AdapterInfo> dx11_enumerate(std::string* error);
std::unique_ptr<ComputeBackend> dx11_create(const AdapterInfo&, const BackendRequest&);
#endif

std::string default_cache_dir();
uint64_t fnv1a64(const std::string& s, uint64_t h = 1469598103934665603ull);
std::string hex64(uint64_t v);

}  // namespace bc
