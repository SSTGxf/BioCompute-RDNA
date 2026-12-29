// Native Direct3D 11 compute backend (feature level 11_0, HLSL cs_5_0).
//
// No CUDA, Vulkan or PyTorch dependency. Links d3d11/dxgi only; the HLSL compiler
// (d3dcompiler_47.dll, part of Windows 8.1+) is loaded at run time and compiled bytecode is
// cached on disk. Software adapters (WARP / Microsoft Basic Render Driver) are reported as
// software and are only created when explicitly requested with allow_software.
#ifdef BC_HAVE_DX11
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include "kernels.hpp"
#include "pooled.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <cstdlib>
#include <deque>

namespace bc {
namespace {

template <class T> class Com {
public:
    Com() = default;
    ~Com() { reset(); }
    Com(const Com& o) : p_(o.p_) { if (p_) p_->AddRef(); }
    Com& operator=(const Com& o) { if (this != &o) { reset(); p_ = o.p_; if (p_) p_->AddRef(); } return *this; }
    T* operator->() const { return p_; }
    T* get() const { return p_; }
    T** put() { reset(); return &p_; }
    void reset() { if (p_) { p_->Release(); p_ = nullptr; } }
    explicit operator bool() const { return p_ != nullptr; }
private:
    T* p_ = nullptr;
};

std::string narrow(const wchar_t* w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
std::string hr_hex(HRESULT hr) { char b[16]; std::snprintf(b, sizeof b, "0x%08lx", static_cast<unsigned long>(hr)); return b; }
bool is_removed(HRESULT hr) {
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_DEVICE_HUNG ||
           hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR;
}
std::string removed_name(HRESULT hr) {
    switch (hr) {
    case DXGI_ERROR_DEVICE_HUNG: return "DXGI_ERROR_DEVICE_HUNG (GPU hang / TDR)";
    case DXGI_ERROR_DEVICE_REMOVED: return "DXGI_ERROR_DEVICE_REMOVED";
    case DXGI_ERROR_DEVICE_RESET: return "DXGI_ERROR_DEVICE_RESET";
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return "DXGI_ERROR_DRIVER_INTERNAL_ERROR";
    case DXGI_ERROR_INVALID_CALL: return "DXGI_ERROR_INVALID_CALL";
    default: return hr_hex(hr);
    }
}

// UMD version from DXGI, e.g. 23.21.13.8813; NVIDIA marketing version is the last five digits.
std::string driver_version(IDXGIAdapter1* a, uint32_t vendor) {
    LARGE_INTEGER v{};
    if (FAILED(a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v))) return "unavailable";
    const unsigned p0 = HIWORD(v.HighPart), p1 = LOWORD(v.HighPart), p2 = HIWORD(v.LowPart), p3 = LOWORD(v.LowPart);
    char b[96];
    std::snprintf(b, sizeof b, "%u.%u.%u.%u", p0, p1, p2, p3);
    std::string s = b;
    if (vendor == 0x10de) {
        const unsigned nv = (p2 % 10) * 10000 + p3;
        std::snprintf(b, sizeof b, " (NVIDIA %u.%02u)", nv / 100, nv % 100);
        s += b;
    }
    return s;
}

struct DxAdapterRecord { AdapterInfo info; LUID luid{}; bool synthetic_warp = false; };

std::vector<DxAdapterRecord> dx_list(std::string* error) {
    std::vector<DxAdapterRecord> out;
    Com<IDXGIFactory1> f;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(f.put()));
    if (FAILED(hr)) { if (error) *error = "CreateDXGIFactory1 failed " + hr_hex(hr); return out; }
    bool haveSoftware = false;
    for (UINT i = 0;; ++i) {
        Com<IDXGIAdapter1> a;
        if (f->EnumAdapters1(i, a.put()) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        DxAdapterRecord r;
        r.luid = d.AdapterLuid;
        AdapterInfo& x = r.info;
        x.backend = BackendKind::Dx11;
        x.index = i;
        x.name = narrow(d.Description);
        x.vendor_id = d.VendorId; x.device_id = d.DeviceId; x.subsys_id = d.SubSysId; x.revision = d.Revision;
        x.dedicated_vram = d.DedicatedVideoMemory; x.shared_memory = d.SharedSystemMemory;
        x.software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || (d.VendorId == 0x1414 && d.DeviceId == 0x8c);
        x.integrated = !x.software && (d.VendorId == 0x8086 || d.DedicatedVideoMemory < (256ull << 20));
        x.driver_version = driver_version(a.get(), d.VendorId);
        char luid[40]; std::snprintf(luid, sizeof luid, "%08lx%08lx", static_cast<unsigned long>(d.AdapterLuid.HighPart), static_cast<unsigned long>(d.AdapterLuid.LowPart));
        x.luid = luid;
        x.api = "Direct3D 11 (feature level checked at device creation)";
        haveSoftware = haveSoftware || x.software;
        out.push_back(r);
    }
    if (!haveSoftware) {  // WARP is not always enumerated (e.g. some RDP sessions)
        DxAdapterRecord r;
        r.synthetic_warp = true;
        r.info.backend = BackendKind::Dx11; r.info.index = UINT(out.size()); r.info.name = "Microsoft WARP (software rasterizer)";
        r.info.vendor_id = 0x1414; r.info.device_id = 0x8c; r.info.software = true; r.info.driver_version = "unavailable";
        r.info.api = "Direct3D 11 WARP";
        out.push_back(r);
    }
    return out;
}

using PFN_Compile = decltype(&D3DCompile);

class EmbeddedInclude final : public ID3DInclude {
public:
    HRESULT __stdcall Open(D3D_INCLUDE_TYPE, LPCSTR name, LPCVOID, LPCVOID* data, UINT* bytes) override {
        try {
            const std::string& s = hlsl_source(name);
            *data = s.data();
            *bytes = UINT(s.size());
            return S_OK;
        } catch (...) { return E_FAIL; }
    }
    HRESULT __stdcall Close(LPCVOID) override { return S_OK; }
};

struct DxBlock {
    ID3D11Buffer* buf = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    void destroy() { if (uav) uav->Release(); if (srv) srv->Release(); if (buf) buf->Release(); uav = nullptr; srv = nullptr; buf = nullptr; }
};

struct Staging {
    Com<ID3D11Buffer> buf;
    Com<ID3D11Query> done;
    uint64_t size = 0;
    bool read = false, busy = false;
};

struct Params { UINT m, n, k, rowBase, act, hasBias, vecA, vecB; };
static_assert(sizeof(Params) == 32, "cbuffer layout");

class Dx11Backend final : public PooledBackend {
public:
    Dx11Backend(const AdapterInfo& a, const BackendRequest& req) : info_(a), req_(req) {
        cacheDir_ = req.cache_dir.empty() ? default_cache_dir() : req.cache_dir;
        load_compiler();
        create_device();
        uint64_t budget = req.budget_bytes;
        if (info_.dedicated_vram > (256ull << 20)) budget = std::min<uint64_t>(budget, info_.dedicated_vram - (128ull << 20));  // driver reserve
        uint64_t osBudget = 0, osUsage = 0;
        os_memory(osBudget, osUsage);
        if (osBudget) budget = std::min<uint64_t>(budget, osBudget / 10 * 9);
        init_pool([this](uint64_t n) { return alloc_raw(n); }, [](void* p) { auto* b = static_cast<DxBlock*>(p); b->destroy(); delete b; }, budget);
    }
    ~Dx11Backend() override {
        if (ctx_) ctx_->ClearState();
        release_all();
        pool_.reset();
        shaders_.clear();
    }
    const AdapterInfo& adapter() const override { return info_; }
    Capabilities capabilities() const override {
        Capabilities c;
        c.max_threads_per_group = D3D11_CS_THREAD_GROUP_MAX_THREADS_PER_GROUP;  // 1024
        c.max_shared_bytes = D3D11_CS_TGSM_REGISTER_COUNT * 4;                 // 32768
        const uint64_t quarter = info_.dedicated_vram / 4;
        c.max_buffer_bytes = std::min<uint64_t>(2048ull << 20, std::max<uint64_t>(128ull << 20, quarter));
        c.gpu_timestamps = true;
        c.async_readback = true;
        c.runtime_kernel_compile = compile_ != nullptr;
        c.shader_target = "cs_5_0";
        return c;
    }
    std::string kernel_version() const override { return hlsl_kernel_version(); }

    // ---- transfers --------------------------------------------------------------------
    void upload(BufferHandle h, const void* src, uint64_t bytes) override {
        DxBlock* b = block(h, bytes);
        Staging& s = staging_[staging(bytes, false)];
        D3D11_MAPPED_SUBRESOURCE m{};
        check(ctx_->Map(s.buf.get(), 0, D3D11_MAP_WRITE, 0, &m), "Map upload staging");
        std::memcpy(m.pData, src, bytes);
        ctx_->Unmap(s.buf.get(), 0);
        D3D11_BOX box{0, 0, 0, UINT(bytes), 1, 1};
        ctx_->CopySubresourceRegion(b->buf, 0, 0, 0, 0, s.buf.get(), 0, &box);
        ctx_->End(s.done.get());
        s.busy = true;
    }
    void download(BufferHandle h, void* dst, uint64_t bytes) override {
        uint64_t t = download_async(h, bytes);
        readback_take(t, dst, bytes);
    }
    uint64_t download_async(BufferHandle h, uint64_t bytes) override {
        DxBlock* b = block(h, bytes);
        const size_t si = staging(bytes, true);
        Staging& s = staging_[si];
        D3D11_BOX box{0, 0, 0, UINT(bytes), 1, 1};
        ctx_->CopySubresourceRegion(s.buf.get(), 0, 0, 0, 0, b->buf, 0, &box);
        ctx_->End(s.done.get());
        ctx_->Flush();
        s.busy = true;
        tickets_[++ticket_] = si;
        return ticket_;
    }
    bool readback_ready(uint64_t t) override {
        auto it = tickets_.find(t);
        if (it == tickets_.end()) return false;
        HRESULT hr = ctx_->GetData(staging_[it->second].done.get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH);
        check(hr, "readback query");
        return hr == S_OK;
    }
    void readback_take(uint64_t t, void* dst, uint64_t bytes) override {
        auto it = tickets_.find(t);
        if (it == tickets_.end()) throw std::runtime_error("unknown readback ticket");
        Staging& s = staging_[it->second];
        D3D11_MAPPED_SUBRESOURCE m{};
        check(ctx_->Map(s.buf.get(), 0, D3D11_MAP_READ, 0, &m), "Map readback staging");
        std::memcpy(dst, m.pData, std::min<uint64_t>(bytes, s.size));
        ctx_->Unmap(s.buf.get(), 0);
        s.busy = false;
        tickets_.erase(it);
        check_removed("readback");
    }

    // ---- kernels ----------------------------------------------------------------------
    void prepare_kernel(const KernelConfig& cfg) override { shader(cfg); }
    void release_kernel(const KernelConfig& cfg) override { shaders_.erase(cfg.canonical()); }

    DispatchTiming gemm(const GemmArgs& g, const KernelConfig& cfg, const DispatchPolicy& p) override {
        const GemmShape s = g.shape;
        if (!s.m || !s.n || !s.k) throw std::runtime_error("GEMM dimensions must be positive");
        DxBlock* A = block(g.a, uint64_t(s.m) * s.k * 4);
        DxBlock* B = block(g.b, uint64_t(s.k) * s.n * 4);
        DxBlock* C = block(g.c, uint64_t(s.m) * s.n * 4);
        DxBlock* Bias = g.has_bias ? block(g.bias, uint64_t(s.n) * 4) : nullptr;
        if (C == A || C == B || (Bias && C == Bias)) throw std::runtime_error("GEMM output aliases an input (read/write hazard)");
        ID3D11ComputeShader* cs = shader(cfg);
        const bool fuse = g.fused_epilogue;
        DispatchTiming t;
        const bool ts = p.timestamps;
        {
            uint32_t gx, gy;
            kernel_groups(cfg, s.n, 1, gx, gy);
            if (gx > D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) throw std::runtime_error("N too large for one dispatch row");
        }
        // Any exception below must not leave the disjoint query begun or inputs bound.
        bool begun = false;
        struct Cleanup {
            Dx11Backend* self; bool* begun;
            ~Cleanup() { self->unbind(); if (*begun) self->ctx_->End(self->qDisjoint_.get()); }
        } cleanup{this, &begun};
        // Drain earlier work (uploads) so the host clock below starts with an idle GPU.
        if (ts) drain();
        const auto hostStart = std::chrono::steady_clock::now();
        if (ts) { ctx_->Begin(qDisjoint_.get()); begun = true; ctx_->End(qStart_.get()); }

        ctx_->CSSetShader(cs, nullptr, 0);
        bind(A, B, Bias, C);
        const uint32_t rb = kernel_row_block(cfg);
        const double rowFlops = 2.0 * s.n * double(s.k);
        uint64_t rows = uint64_t(p.max_gflop_per_dispatch * 1e9 / std::max(rowFlops, 1.0));
        rows = std::max<uint64_t>(rb, rows / rb * rb);
        rows = std::min<uint64_t>(rows, uint64_t(D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) * rb);
        for (uint64_t r0 = 0; r0 < s.m; r0 += rows) {
            const uint32_t chunk = uint32_t(std::min<uint64_t>(rows, s.m - r0));
            set_params(s, uint32_t(r0), fuse ? g.act : Activation::None, fuse && g.has_bias);
            uint32_t gx, gy;
            kernel_groups(cfg, s.n, chunk, gx, gy);
            ctx_->Dispatch(gx, gy, 1);
            ++t.dispatches;
            // Submit each chunk separately: Fermi under WDDM is preempted only between DMA
            // buffers, so batching chunks would put their sum under one TDR window.
            if (r0 + rows < s.m) ctx_->Flush();
        }
        if (!fuse && (g.has_bias || g.act != Activation::None)) {
            ctx_->CSSetShader(biasAct(), nullptr, 0);
            for (uint64_t r0 = 0; r0 < s.m; r0 += 65535) {
                const uint32_t chunk = uint32_t(std::min<uint64_t>(65535, s.m - r0));
                set_params(s, uint32_t(r0), g.act, g.has_bias);
                ctx_->Dispatch((s.n + 255) / 256, chunk, 1);
                ++t.dispatches;
            }
        }
        unbind();
        if (ts) {
            ctx_->End(qEnd_.get());
            ctx_->End(qDisjoint_.get());
            begun = false;
            // Event query: signalled only after all preceding GPU work has completed.
            ctx_->End(qSync_.get());
            ctx_->Flush();
            BOOL done = FALSE;
            wait(qSync_.get(), &done, sizeof done, true);
            t.host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hostStart).count();
            UINT64 a = 0, b = 0;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            wait(qDisjoint_.get(), &dj, sizeof dj);
            wait(qStart_.get(), &a, sizeof a);
            wait(qEnd_.get(), &b, sizeof b);
            t.disjoint = dj.Disjoint != FALSE;
            if (!t.disjoint && dj.Frequency && b >= a) t.raw_timestamp_ms = double(b - a) * 1000.0 / double(dj.Frequency);
            // Some drivers (observed: GeForce GTX 570, driver 388.13) return timestamps that do
            // not bracket compute work: a few ticks for a multi-millisecond GEMM. Such samples
            // fall back to the host event time, which is an upper bound (includes submission).
            const double g = t.raw_timestamp_ms;
            const bool implausible = !std::isfinite(g) || g > t.host_ms * 1.05 + 0.05 ||
                                     (t.host_ms >= 0.5 && g < 0.2 * t.host_ms) || (t.host_ms >= 0.05 && g < 0.002);
            if (!implausible) t.gpu_ms = g;
            else if (!t.disjoint) { t.gpu_ms = t.host_ms; t.source = "host-event"; }
        }
        check_removed("dispatch");
        return t;
    }
    void synchronize() override {
        ctx_->End(qSync_.get());
        ctx_->Flush();
        BOOL done = FALSE;
        wait(qSync_.get(), &done, sizeof done);
        check_removed("synchronize");
    }
    bool recover(std::string& reason) override {
        HRESULT why = dev_ ? dev_->GetDeviceRemovedReason() : S_OK;
        reason = "device removed reason: " + removed_name(why);
        for (auto& s : staging_) s.busy = false;
        staging_.clear();
        stagingBytes_ = 0;
        tickets_.clear();
        shaders_.clear();
        biasAct_.reset();
        // Objects of a removed device can still be released; then forget every handle.
        pool_->trim();
        for (auto& [id, e] : buffers_)
            if (e.generation == generation_) { auto* b = static_cast<DxBlock*>(e.block.raw); b->destroy(); delete b; }
        invalidate_all();
        ctx_.reset(); dev_.reset();
        try { create_device(); } catch (const std::exception& e) { reason += "; recreate failed: " + std::string(e.what()); return false; }
        reason += "; device recreated on the same adapter, all buffers invalidated, shader bytecode reused";
        return true;
    }

    MemoryStats memory_stats() const override {
        MemoryStats s = PooledBackend::memory_stats();
        s.by_tag["staging (system memory, outside budget)"] = stagingBytes_;
        return s;
    }

protected:
    void os_memory(uint64_t& budget, uint64_t& usage) const override {
        budget = usage = 0;
        if (!adapter3_) return;
        DXGI_QUERY_VIDEO_MEMORY_INFO q{};
        if (SUCCEEDED(adapter3_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &q))) { budget = q.Budget; usage = q.CurrentUsage; }
    }

private:
    void load_compiler() {
        for (const char* dll : {"d3dcompiler_47.dll", "d3dcompiler_46.dll", "d3dcompiler_43.dll"}) {
            HMODULE m = LoadLibraryA(dll);
            if (m) { compile_ = reinterpret_cast<PFN_Compile>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile"))); compilerName_ = dll; if (compile_) break; }
        }
    }
    void create_device() {
        Com<IDXGIFactory1> f;
        check(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(f.put())), "CreateDXGIFactory1");
        std::string err;
        auto list = dx_list(&err);
        const DxAdapterRecord* rec = nullptr;
        for (auto& r : list) if (r.info.index == info_.index && r.info.name == info_.name) rec = &r;
        if (!rec) throw std::runtime_error("DX11 adapter " + info_.name + " is no longer present");
        if (rec->info.software && !req_.allow_software)
            throw std::runtime_error("refusing software adapter '" + rec->info.name + "' without --allow-software");
        UINT flags = 0;
        if (const char* dbg = std::getenv("BC_D3D11_DEBUG")) if (*dbg == '1') flags |= D3D11_CREATE_DEVICE_DEBUG;
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        Com<IDXGIAdapter1> ad;
        HRESULT hr;
        if (rec->synthetic_warp) {
            hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels, 2, D3D11_SDK_VERSION, dev_.put(), &level_, ctx_.put());
            if (hr == E_INVALIDARG) hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels + 1, 1, D3D11_SDK_VERSION, dev_.put(), &level_, ctx_.put());
        } else {
            check(f->EnumAdapters1(info_.index, ad.put()), "EnumAdapters1");
            hr = D3D11CreateDevice(ad.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels, 2, D3D11_SDK_VERSION, dev_.put(), &level_, ctx_.put());
            if (hr == E_INVALIDARG)  // runtimes without 11_1
                hr = D3D11CreateDevice(ad.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels + 1, 1, D3D11_SDK_VERSION, dev_.put(), &level_, ctx_.put());
            if (hr == DXGI_ERROR_SDK_COMPONENT_MISSING && (flags & D3D11_CREATE_DEVICE_DEBUG)) {  // debug layer not installed
                std::fprintf(stderr, "note: D3D11 debug layer unavailable; continuing without it\n");
                flags &= ~UINT(D3D11_CREATE_DEVICE_DEBUG);
                hr = D3D11CreateDevice(ad.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels + 1, 1, D3D11_SDK_VERSION, dev_.put(), &level_, ctx_.put());
            }
            adapter3_.reset();
            ad->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(adapter3_.put()));
        }
        if (FAILED(hr))
            throw std::runtime_error("D3D11CreateDevice failed on '" + info_.name + "' " + hr_hex(hr) +
                                     " (over Remote Desktop, enable 'Use hardware graphics adapters for all Remote Desktop Services sessions' if needed)");
        if (level_ < D3D_FEATURE_LEVEL_11_0) throw std::runtime_error("feature level below 11_0");
        info_.api = std::string("Direct3D 11 feature level ") + (level_ >= D3D_FEATURE_LEVEL_11_1 ? "11_1" : "11_0") +
                    (rec->synthetic_warp ? " (WARP)" : "");
        D3D11_QUERY_DESC q{D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        check(dev_->CreateQuery(&q, qDisjoint_.put()), "disjoint query");
        q.Query = D3D11_QUERY_TIMESTAMP;
        check(dev_->CreateQuery(&q, qStart_.put()), "timestamp query");
        check(dev_->CreateQuery(&q, qEnd_.put()), "timestamp query");
        q.Query = D3D11_QUERY_EVENT;
        check(dev_->CreateQuery(&q, qSync_.put()), "event query");
        D3D11_BUFFER_DESC cb{};
        cb.ByteWidth = sizeof(Params); cb.Usage = D3D11_USAGE_DYNAMIC; cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        check(dev_->CreateBuffer(&cb, nullptr, params_.put()), "constant buffer");
    }
    void check(HRESULT hr, const char* what) {
        if (SUCCEEDED(hr)) return;
        if (is_removed(hr)) {
            HRESULT why = dev_ ? dev_->GetDeviceRemovedReason() : hr;
            throw DeviceLost(std::string(what) + ": " + removed_name(hr) + ", reason " + removed_name(why));
        }
        throw std::runtime_error(std::string(what) + " failed " + hr_hex(hr));
    }
    void check_removed(const char* what) {
        HRESULT why = dev_->GetDeviceRemovedReason();
        if (why != S_OK) throw DeviceLost(std::string(what) + ": " + removed_name(why));
    }
    void* alloc_raw(uint64_t bytes) {
        if (bytes > capabilities().max_buffer_bytes) return nullptr;
        auto* b = new DxBlock;
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = UINT(bytes);
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        HRESULT hr = dev_->CreateBuffer(&d, nullptr, &b->buf);
        if (hr == E_OUTOFMEMORY) { delete b; return nullptr; }
        check(hr, "CreateBuffer");
        D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = DXGI_FORMAT_R32_TYPELESS; sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        sv.BufferEx.NumElements = UINT(bytes / 4); sv.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        check(dev_->CreateShaderResourceView(b->buf, &sv, &b->srv), "raw SRV");
        D3D11_UNORDERED_ACCESS_VIEW_DESC uv{};
        uv.Format = DXGI_FORMAT_R32_TYPELESS; uv.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        uv.Buffer.NumElements = UINT(bytes / 4); uv.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
        check(dev_->CreateUnorderedAccessView(b->buf, &uv, &b->uav), "raw UAV");
        return b;
    }
    DxBlock* block(BufferHandle h, uint64_t bytes) {
        const Entry& e = entry(h);
        if (bytes > e.bytes) throw std::runtime_error("access of " + std::to_string(bytes) + " bytes beyond buffer '" + e.tag + "'");
        return static_cast<DxBlock*>(e.block.raw);
    }
    // Staging pool: persistent CPU-visible buffers reused across transfers; a buffer is reused
    // only after its event query reports the GPU copy finished.
    size_t staging(uint64_t bytes, bool read) {
        for (size_t i = 0; i < staging_.size(); ++i) {
            Staging& s = staging_[i];
            if (s.read != read || s.size < bytes || s.size > bytes * 4 + (1 << 20)) continue;
            if (s.busy && !read) {  // upload staging: reusable once the copy has executed
                if (ctx_->GetData(s.done.get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) s.busy = false;
            }
            if (!s.busy) return i;
        }
        if (staging_.size() >= 64) throw std::runtime_error("too many staging buffers in flight");
        staging_.emplace_back();
        Staging& s = staging_.back();
        s.size = MemoryPool::round_size(bytes);
        s.read = read;
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = UINT(s.size); d.Usage = D3D11_USAGE_STAGING; d.CPUAccessFlags = read ? D3D11_CPU_ACCESS_READ : D3D11_CPU_ACCESS_WRITE;
        check(dev_->CreateBuffer(&d, nullptr, s.buf.put()), "staging buffer");
        D3D11_QUERY_DESC q{D3D11_QUERY_EVENT, 0};
        check(dev_->CreateQuery(&q, s.done.put()), "staging query");
        stagingBytes_ += s.size;
        return staging_.size() - 1;
    }
    std::vector<uint8_t> bytecode(const std::string& source, const std::vector<std::pair<std::string, std::string>>& macros) {
        std::string key = source + "|cs_5_0|O3|" + hlsl_kernel_version();
        for (auto& [k, v] : macros) key += "|" + k + "=" + v;
        const std::filesystem::path file = std::filesystem::path(cacheDir_) / (hex64(fnv1a64(key)) + ".cso");
        std::error_code ec;
        if (purge_) std::filesystem::remove(file, ec);
        if (std::filesystem::is_regular_file(file, ec)) {
            std::ifstream in(file, std::ios::binary);
            std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), {});
            if (b.size() > 20 && std::memcmp(b.data(), "DXBC", 4) == 0) { ++cacheHits_; return b; }
        }
        if (!compile_) throw KernelUnavailable("HLSL compiler (d3dcompiler_47.dll) not available and no cached bytecode for " + source);
        std::vector<D3D_SHADER_MACRO> dm;
        for (auto& [k, v] : macros) dm.push_back({k.c_str(), v.c_str()});
        dm.push_back({nullptr, nullptr});
        const std::string& text = hlsl_source(source);
        EmbeddedInclude inc;
        Com<ID3DBlob> code, errs;
        HRESULT hr = compile_(text.data(), text.size(), source.c_str(), dm.data(), &inc, "main", "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.put(), errs.put());
        if (FAILED(hr)) {
            std::string msg = errs ? std::string(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize()) : hr_hex(hr);
            throw KernelUnavailable("HLSL compile failed (" + source + "): " + msg);
        }
        ++compiles_;
        std::vector<uint8_t> b(static_cast<uint8_t*>(code->GetBufferPointer()), static_cast<uint8_t*>(code->GetBufferPointer()) + code->GetBufferSize());
        std::filesystem::create_directories(cacheDir_, ec);
        const auto tmp = file.string() + ".tmp";
        { std::ofstream out(tmp, std::ios::binary | std::ios::trunc); out.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size())); }
        std::filesystem::rename(tmp, file, ec);
        return b;
    }
    ID3D11ComputeShader* shader(const KernelConfig& cfg) {
        const std::string key = cfg.canonical();
        auto it = shaders_.find(key);
        if (it != shaders_.end()) return it->second.get();
        const std::string why = check_config(cfg, capabilities());
        if (!why.empty()) throw KernelUnavailable(key + ": " + why);
        auto code = bytecode(kernel_source_name(cfg), kernel_macros(cfg));
        Com<ID3D11ComputeShader> cs;
        HRESULT hr = dev_->CreateComputeShader(code.data(), code.size(), nullptr, cs.put());
        if (hr == E_INVALIDARG) {  // corrupt or stale cached bytecode: drop it and compile again
            purge_ = true;
            code = bytecode(kernel_source_name(cfg), kernel_macros(cfg));
            purge_ = false;
            hr = dev_->CreateComputeShader(code.data(), code.size(), nullptr, cs.put());
        }
        if (is_removed(hr)) check(hr, "CreateComputeShader");
        if (FAILED(hr)) throw KernelUnavailable(key + ": CreateComputeShader failed " + hr_hex(hr));
        return (shaders_[key] = cs).get();
    }
    ID3D11ComputeShader* biasAct() {
        if (!biasAct_) {
            auto code = bytecode("fermi_bias_act.hlsl", {});
            check(dev_->CreateComputeShader(code.data(), code.size(), nullptr, biasAct_.put()), "CreateComputeShader bias");
        }
        return biasAct_.get();
    }
    void set_params(const GemmShape& s, uint32_t rowBase, Activation act, bool bias) {
        D3D11_MAPPED_SUBRESOURCE m{};
        check(ctx_->Map(params_.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m), "Map constants");
        Params p{s.m, s.n, s.k, rowBase, UINT(act), bias ? 1u : 0u, (s.k % 4 == 0) ? 1u : 0u, (s.n % 4 == 0) ? 1u : 0u};
        std::memcpy(m.pData, &p, sizeof p);
        ctx_->Unmap(params_.get(), 0);
        ID3D11Buffer* cb = params_.get();
        ctx_->CSSetConstantBuffers(0, 1, &cb);
    }
    // Hazard handling: clear every CS binding before binding a new set, and after the
    // dispatch, so an output is never simultaneously bound as an SRV elsewhere.
    void bind(DxBlock* a, DxBlock* b, DxBlock* bias, DxBlock* c) {
        unbind();
        ID3D11ShaderResourceView* srv[3] = {a->srv, b->srv, bias ? bias->srv : nullptr};
        ctx_->CSSetShaderResources(0, 3, srv);
        ID3D11UnorderedAccessView* uav = c->uav;
        ctx_->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
    }
    void unbind() {
        ID3D11ShaderResourceView* nsrv[3] = {};
        ID3D11UnorderedAccessView* nuav = nullptr;
        ctx_->CSSetShaderResources(0, 3, nsrv);
        ctx_->CSSetUnorderedAccessViews(0, 1, &nuav, nullptr);
    }
    void drain() {
        ctx_->End(qSync_.get());
        ctx_->Flush();
        BOOL done = FALSE;
        wait(qSync_.get(), &done, sizeof done, true);
    }
    void wait(ID3D11Asynchronous* q, void* out, UINT size, bool spin = false) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            HRESULT hr = ctx_->GetData(q, out, size, 0);
            if (hr == S_OK) return;
            check(hr, "GetData");
            if (spin) continue;  // tight poll for timing; no yield latency
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
                check_removed("query wait");
                throw DeviceLost("GPU query did not complete within 60 s");
            }
            std::this_thread::yield();
        }
    }

    AdapterInfo info_;
    BackendRequest req_;
    std::string cacheDir_, compilerName_;
    PFN_Compile compile_ = nullptr;
    Com<ID3D11Device> dev_;
    Com<ID3D11DeviceContext> ctx_;
    Com<IDXGIAdapter3> adapter3_;
    D3D_FEATURE_LEVEL level_{};
    Com<ID3D11Query> qDisjoint_, qStart_, qEnd_, qSync_;
    Com<ID3D11Buffer> params_;
    Com<ID3D11ComputeShader> biasAct_;
    std::map<std::string, Com<ID3D11ComputeShader>> shaders_;
    std::deque<Staging> staging_;
    std::map<uint64_t, size_t> tickets_;
    uint64_t ticket_ = 0, stagingBytes_ = 0, compiles_ = 0, cacheHits_ = 0;
    bool purge_ = false;
};

}  // namespace

std::vector<AdapterInfo> dx11_enumerate(std::string* error) {
    std::vector<AdapterInfo> out;
    for (auto& r : dx_list(error)) out.push_back(r.info);
    return out;
}
std::unique_ptr<ComputeBackend> dx11_create(const AdapterInfo& a, const BackendRequest& r) {
    return std::make_unique<Dx11Backend>(a, r);
}

}  // namespace bc
#endif  // BC_HAVE_DX11
