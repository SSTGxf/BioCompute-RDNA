#include "memory.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>

namespace bc {

MemoryPool::MemoryPool(Alloc alloc, Free free, uint64_t budget) : alloc_(std::move(alloc)), free_(std::move(free)) {
    s_.budget = budget;
}
MemoryPool::~MemoryPool() { trim(); }

uint64_t MemoryPool::round_size(uint64_t bytes) {
    const uint64_t g = 64ull << 10;
    if (bytes == 0) bytes = 1;
    return (bytes + g - 1) / g * g;
}

void MemoryPool::evict_until(uint64_t needed_total) {
    // Largest cached blocks first: fewest frees to make room.
    std::sort(cache_.begin(), cache_.end(), [](const RawBlock& x, const RawBlock& y) { return x.size > y.size; });
    while (!cache_.empty() && s_.in_use + s_.cached + needed_total > s_.budget) {
        RawBlock b = cache_.front();
        cache_.erase(cache_.begin());
        s_.cached -= b.size;
        free_(b.raw);
        ++s_.raw_frees;
        ++s_.evictions;
    }
}

RawBlock MemoryPool::acquire(uint64_t bytes, const std::string& tag) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t size = round_size(bytes);
    ++s_.requests;
    // Reuse the smallest cached block that fits without wasting more than 25%.
    size_t best = cache_.size();
    for (size_t i = 0; i < cache_.size(); ++i)
        if (cache_[i].size >= size && cache_[i].size <= size + size / 4 && (best == cache_.size() || cache_[i].size < cache_[best].size))
            best = i;
    RawBlock block;
    if (best != cache_.size()) {
        block = cache_[best];
        cache_.erase(cache_.begin() + long(best));
        s_.cached -= block.size;
        ++s_.reuses;
    } else {
        if (s_.in_use + size > s_.budget) {
            ++s_.failures;
            throw OutOfBudget("allocation of " + std::to_string(size) + " bytes (" + tag + ") exceeds budget: in use " +
                              std::to_string(s_.in_use) + " of " + std::to_string(s_.budget));
        }
        evict_until(size);
        block.raw = alloc_(size);
        if (!block.raw) {
            // Device refused (driver overhead, other applications). Free every cached block, retry once.
            evict_until(s_.budget + 1);
            block.raw = alloc_(size);
        }
        if (!block.raw) {
            ++s_.failures;
            throw OutOfBudget("device refused allocation of " + std::to_string(size) + " bytes (" + tag + ") after releasing cache");
        }
        block.size = size;
        ++s_.raw_allocations;
    }
    s_.in_use += block.size;
    s_.by_tag[tag] += block.size;
    s_.peak_in_use = std::max(s_.peak_in_use, s_.in_use);
    s_.peak_total = std::max(s_.peak_total, s_.in_use + s_.cached);
    return block;
}

void MemoryPool::release(const RawBlock& block, const std::string& tag) {
    std::lock_guard<std::mutex> lock(mu_);
    s_.in_use -= block.size;
    auto it = s_.by_tag.find(tag);
    if (it != s_.by_tag.end()) {
        it->second -= std::min(it->second, block.size);
        if (!it->second) s_.by_tag.erase(it);
    }
    if (s_.in_use + s_.cached + block.size <= s_.budget) {
        cache_.push_back(block);
        s_.cached += block.size;
    } else {
        free_(block.raw);
        ++s_.raw_frees;
    }
}

void MemoryPool::trim() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& b : cache_) { free_(b.raw); ++s_.raw_frees; }
    cache_.clear();
    s_.cached = 0;
}

void MemoryPool::set_budget(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    s_.budget = bytes;
    evict_until(0);
}

void MemoryPool::forget_all() {
    std::lock_guard<std::mutex> lock(mu_);
    cache_.clear();
    s_.cached = 0;
    s_.in_use = 0;
    s_.by_tag.clear();
}

MemoryStats MemoryPool::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return s_;
}

GemmChunkPlan plan_gemm_chunks(const GemmShape& s, uint64_t budget, bool bias, uint32_t align, uint64_t maxRes) {
    auto r = [](uint64_t x) { return MemoryPool::round_size(x); };
    auto need = [&](uint64_t rows, uint64_t cols) {
        const uint64_t a = r(rows * s.k * 4), b = r(uint64_t(s.k) * cols * 4), c = r(rows * cols * 4);
        if (a > maxRes || b > maxRes || c > maxRes) return ~uint64_t(0);  // one buffer above the API limit
        return uint64_t(a + b + c + (bias ? r(cols * 4) : 0));
    };
    GemmChunkPlan p;
    p.rows = s.m;
    p.cols = s.n;
    p.device_bytes = need(s.m, s.n);
    if (p.device_bytes <= budget) { p.fits_without_chunking = true; return p; }
    // Keep B resident if possible and shrink the row panel; otherwise also split columns.
    for (uint32_t cols = s.n; cols >= 1;) {
        for (uint64_t rows = s.m; rows >= 1;) {
            if (need(rows, cols) <= budget) {
                p.rows = uint32_t(rows);
                p.cols = cols;
                p.device_bytes = need(rows, cols);
                return p;
            }
            uint64_t next = rows / 2;
            if (next >= align) next = next / align * align;
            if (next == rows || next == 0) break;
            rows = next;
        }
        if (cols == 1) break;
        uint32_t next = cols / 2;
        if (next >= 64) next = next / 64 * 64;
        cols = std::max(1u, next);
    }
    throw OutOfBudget("GEMM " + std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k) +
                      " cannot be chunked into the memory budget (K alone is too large)");
}

ChunkedGemmReport chunked_gemm(ComputeBackend& be, const KernelConfig& cfg, const float* a, const float* b,
                               const float* bias, float* c, const GemmShape& s, Activation act, uint64_t budget,
                               const DispatchPolicy& p) {
    ChunkedGemmReport rep;
    auto t0 = std::chrono::steady_clock::now();
    rep.plan = plan_gemm_chunks(s, budget, bias != nullptr, 64, be.capabilities().max_buffer_bytes);
    const uint32_t R = rep.plan.rows, Cc = rep.plan.cols;
    struct Guard {
        ComputeBackend& be;
        std::vector<BufferHandle> hs;
        ~Guard() { for (auto h : hs) if (h) be.release(h); }
    } g{be, {}};
    std::vector<float> panelB, panelC, panelBias;
    for (uint32_t c0 = 0; c0 < s.n; c0 += Cc) {
        const uint32_t cw = std::min(Cc, s.n - c0);
        const float* bsrc = b;
        if (cw != s.n) {
            panelB.resize(size_t(s.k) * cw);
            for (uint32_t k = 0; k < s.k; ++k) std::memcpy(&panelB[size_t(k) * cw], b + size_t(k) * s.n + c0, cw * 4);
            bsrc = panelB.data();
        }
        BufferHandle hb = be.create_buffer(uint64_t(s.k) * cw * 4, "chunk.B");
        g.hs.push_back(hb);
        be.upload(hb, bsrc, uint64_t(s.k) * cw * 4);
        BufferHandle hbias{};
        if (bias) {
            hbias = be.create_buffer(uint64_t(cw) * 4, "chunk.bias");
            g.hs.push_back(hbias);
            be.upload(hbias, bias + c0, uint64_t(cw) * 4);
        }
        for (uint32_t r0 = 0; r0 < s.m; r0 += R) {
            const uint32_t rh = std::min(R, s.m - r0);
            BufferHandle ha = be.create_buffer(uint64_t(rh) * s.k * 4, "chunk.A");
            BufferHandle hc = be.create_buffer(uint64_t(rh) * cw * 4, "chunk.C");
            g.hs.push_back(ha);
            g.hs.push_back(hc);
            be.upload(ha, a + size_t(r0) * s.k, uint64_t(rh) * s.k * 4);
            GemmArgs args;
            args.a = ha; args.b = hb; args.c = hc; args.bias = hbias;
            args.has_bias = bias != nullptr;
            args.act = act;
            args.shape = {rh, cw, s.k};
            be.gemm(args, cfg, p);
            panelC.resize(size_t(rh) * cw);
            be.download(hc, panelC.data(), uint64_t(rh) * cw * 4);
            for (uint32_t r = 0; r < rh; ++r) std::memcpy(c + size_t(r0 + r) * s.n + c0, &panelC[size_t(r) * cw], cw * 4);
            be.release(ha);
            be.release(hc);
            g.hs.resize(g.hs.size() - 2);
            ++rep.panel_steps;
        }
        for (auto h : g.hs) be.release(h);
        g.hs.clear();
    }
    rep.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

uint32_t HostOffload::stash(BufferHandle& h, const std::string& tag) {
    Entry e;
    e.tag = tag;
    e.bytes.resize(be_.buffer_size(h));
    be_.download(h, e.bytes.data(), e.bytes.size());
    be_.release(h);
    h = BufferHandle{};
    uint32_t t = next_++;
    entries_.emplace(t, std::move(e));
    return t;
}

BufferHandle HostOffload::restore(uint32_t token) {
    auto it = entries_.find(token);
    if (it == entries_.end()) throw std::runtime_error("unknown offload token");
    BufferHandle h = be_.create_buffer(it->second.bytes.size(), it->second.tag);
    be_.upload(h, it->second.bytes.data(), it->second.bytes.size());
    entries_.erase(it);
    return h;
}

uint64_t HostOffload::host_bytes() const {
    uint64_t t = 0;
    for (auto& [k, e] : entries_) t += e.bytes.size();
    return t;
}

}  // namespace bc
