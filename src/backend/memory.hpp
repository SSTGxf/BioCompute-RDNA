// Memory engine shared by every backend: budget ceiling, persistent pooled buffers with reuse,
// allocation tracking by tag, eviction and recovery on allocation failure, peak reporting,
// host offloading and budget-aware GEMM chunk planning.
#pragma once
#include "backend.hpp"
#include <mutex>
#include <unordered_map>

namespace bc {

// Opaque raw allocation owned by a backend (ID3D11Buffer*, VkBuffer+memory, host vector...).
struct RawBlock {
    void* raw = nullptr;
    uint64_t size = 0;
};

class MemoryPool {
public:
    using Alloc = std::function<void*(uint64_t)>;  // returns nullptr on out-of-memory
    using Free = std::function<void(void*)>;
    MemoryPool(Alloc alloc, Free free, uint64_t budget);
    ~MemoryPool();
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // Returns a block of at least `bytes`. Throws OutOfBudget when the request cannot fit the
    // budget even after evicting every cached block, or when the device itself refuses.
    RawBlock acquire(uint64_t bytes, const std::string& tag);
    void release(const RawBlock& block, const std::string& tag);  // returns to the cache
    void trim();                                                   // frees all cached blocks
    void set_budget(uint64_t bytes);
    void forget_all();  // after device loss: drop every record without calling free
    MemoryStats stats() const;
    static uint64_t round_size(uint64_t bytes);  // allocation granularity (64 KiB classes)

private:
    void evict_until(uint64_t needed_total);
    Alloc alloc_;
    Free free_;
    mutable std::mutex mu_;
    std::vector<RawBlock> cache_;
    MemoryStats s_;
};

// Budget-aware decomposition of C = A*B (+bias) into panels that fit device memory:
// rows of A/C in blocks of `rows`, columns of B/C in blocks of `cols` (cols == n means B is
// resident). Used for host offloading of problems larger than the memory budget.
struct GemmChunkPlan {
    uint32_t rows = 0, cols = 0;
    uint64_t device_bytes = 0;  // peak device bytes of one panel step
    bool fits_without_chunking = false;
};
GemmChunkPlan plan_gemm_chunks(const GemmShape& s, uint64_t budget_bytes, bool bias, uint32_t row_align = 64,
                               uint64_t max_resource_bytes = ~0ull);  // per-buffer API limit (D3D11: max(128 MiB, VRAM/4))

// Runs a host-resident GEMM on any backend through device panels (B column panels are packed on
// the host when B does not fit). Results are exactly those of the selected kernel on each panel.
struct ChunkedGemmReport {
    GemmChunkPlan plan;
    uint32_t panel_steps = 0;
    double wall_ms = 0;
};
ChunkedGemmReport chunked_gemm(ComputeBackend& be, const KernelConfig& cfg, const float* a, const float* b,
                               const float* bias, float* c, const GemmShape& s, Activation act,
                               uint64_t budget_bytes, const DispatchPolicy& p);

// Host offloading: move a device buffer's contents to host memory and release the device
// buffer; restore later into a new device buffer.
class HostOffload {
public:
    explicit HostOffload(ComputeBackend& be) : be_(be) {}
    uint32_t stash(BufferHandle& h, const std::string& tag);  // h is released and cleared
    BufferHandle restore(uint32_t token);
    uint64_t host_bytes() const;
private:
    ComputeBackend& be_;
    struct Entry { std::vector<uint8_t> bytes; std::string tag; };
    std::unordered_map<uint32_t, Entry> entries_;
    uint32_t next_ = 1;
};

}  // namespace bc
