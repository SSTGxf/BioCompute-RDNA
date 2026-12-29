// CPU backend: host buffers and a multithreaded FP32 GEMM. Exists as the reference backend,
// for testing the runtime without a GPU, and to prove the interface admits non-GPU backends.
// It is never chosen by "auto" selection for GPU benchmarks.
#include "kernels.hpp"
#include "pooled.hpp"
#include <chrono>
#include <cstring>
#include <thread>

namespace bc {
namespace {
class CpuBackend final : public PooledBackend {
public:
    CpuBackend(const AdapterInfo& a, const BackendRequest& r) : info_(a) {
        init_pool([](uint64_t n) -> void* { return new (std::nothrow) uint8_t[n]; },
                  [](void* p) { delete[] static_cast<uint8_t*>(p); }, r.budget_bytes);
    }
    ~CpuBackend() override { release_all(); pool_.reset(); }
    const AdapterInfo& adapter() const override { return info_; }
    Capabilities capabilities() const override {
        Capabilities c;
        c.max_threads_per_group = 1024; c.max_shared_bytes = 32768; c.max_buffer_bytes = 1ull << 40;
        c.gpu_timestamps = false; c.async_readback = true; c.runtime_kernel_compile = true; c.shader_target = "native";
        return c;
    }
    void upload(BufferHandle h, const void* src, uint64_t bytes) override {
        check(h, bytes); std::memcpy(raw(h), src, bytes);
    }
    void download(BufferHandle h, void* dst, uint64_t bytes) override {
        check(h, bytes); std::memcpy(dst, raw(h), bytes);
    }
    uint64_t download_async(BufferHandle h, uint64_t bytes) override {
        check(h, bytes);
        auto& v = pending_[++ticket_];
        v.assign(static_cast<uint8_t*>(raw(h)), static_cast<uint8_t*>(raw(h)) + bytes);
        return ticket_;
    }
    bool readback_ready(uint64_t t) override { return pending_.count(t) != 0; }
    void readback_take(uint64_t t, void* dst, uint64_t bytes) override {
        auto it = pending_.find(t);
        if (it == pending_.end()) throw std::runtime_error("unknown readback ticket");
        std::memcpy(dst, it->second.data(), std::min<uint64_t>(bytes, it->second.size()));
        pending_.erase(it);
    }
    void prepare_kernel(const KernelConfig& c) override {
        std::string why = check_config(c, capabilities());
        if (!why.empty()) throw KernelUnavailable(c.canonical() + ": " + why);
    }
    DispatchTiming gemm(const GemmArgs& g, const KernelConfig& c, const DispatchPolicy&) override {
        prepare_kernel(c);
        const GemmShape s = g.shape;
        check(g.a, uint64_t(s.m) * s.k * 4); check(g.b, uint64_t(s.k) * s.n * 4); check(g.c, uint64_t(s.m) * s.n * 4);
        if (g.has_bias) check(g.bias, uint64_t(s.n) * 4);
        auto t0 = std::chrono::steady_clock::now();
        cpu_gemm(static_cast<float*>(raw(g.a)), static_cast<float*>(raw(g.b)), g.has_bias ? static_cast<float*>(raw(g.bias)) : nullptr,
                 static_cast<float*>(raw(g.c)), s, g.act);
        DispatchTiming t;
        t.dispatches = 1;
        t.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return t;
    }
    void synchronize() override {}
    bool recover(std::string& reason) override { reason = "CPU backend cannot lose its device"; return true; }
    std::string kernel_version() const override { return "cpu-v1"; }
private:
    void check(BufferHandle h, uint64_t bytes) const {
        if (bytes > entry(h).bytes) throw std::runtime_error("transfer larger than buffer");
    }
    AdapterInfo info_;
    std::map<uint64_t, std::vector<uint8_t>> pending_;
    uint64_t ticket_ = 0;
};
}  // namespace

std::vector<AdapterInfo> cpu_enumerate() {
    AdapterInfo a;
    a.backend = BackendKind::Cpu;
    a.name = "CPU reference (" + std::to_string(std::max(1u, std::thread::hardware_concurrency())) + " threads)";
    a.software = true;
    a.driver_version = "n/a";
    a.api = "host C++";
    return {a};
}
std::unique_ptr<ComputeBackend> cpu_create(const AdapterInfo& a, const BackendRequest& r) {
    return std::make_unique<CpuBackend>(a, r);
}
}  // namespace bc
