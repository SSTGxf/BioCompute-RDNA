// Genesis Phase II Div I: kernel registry + memory planning for BioCompute.
// Header-only, no Vulkan. Wired into apex_v2 Runtime (opt-in genesis=1);
// default execution paths are unchanged when genesis=0.
// Historical records (candidate57) can never be selected for execution.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace genesis {

// ---- SHA-256 (small, self-contained; matches Phase 1 Python wl1: signature) ----
inline std::string sha256Hex(const std::string& in) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::vector<unsigned char> m(in.begin(), in.end());
    uint64_t bits = uint64_t(m.size()) * 8;
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    for (int i = 7; i >= 0; --i) m.push_back(static_cast<unsigned char>(bits >> (i * 8)));
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(m[off+4*i])<<24)|(uint32_t(m[off+4*i+1])<<16)|(uint32_t(m[off+4*i+2])<<8)|m[off+4*i+3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch = (e&f)^(~e&g);
            uint32_t t1 = hh+S1+ch+K[i]+w[i];
            uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t mj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0+mj;
            hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    const char* hex = "0123456789abcdef";
    std::string out;
    for (uint32_t x : h) for (int i = 28; i >= 0; i -= 4) out += hex[(x >> i) & 15];
    return out;
}

struct Workload {
    uint32_t batch, context, width, layers, heads, vocab;
    std::string dtype = "fp32", deviceClass = "rdna1";
    void validate() const {
        if (!batch || !context || !width || !layers || !heads || !vocab)
            throw std::runtime_error("genesis workload: positive shape required");
        if (width % heads) throw std::runtime_error("genesis workload: width must divide by heads");
        if (dtype != "fp32" && dtype != "fp16" && dtype != "bf16")
            throw std::runtime_error("genesis workload: unsupported dtype");
    }
    // Canonical JSON identical to Phase 1 workload_signature.py (sorted keys).
    std::string canonical() const {
        validate();
        std::ostringstream s;
        s << "{\"batch\":" << batch << ",\"context\":" << context
          << ",\"device_class\":\"" << deviceClass << "\",\"dtype\":\"" << dtype
          << "\",\"heads\":" << heads << ",\"layers\":" << layers
          << ",\"vocab\":" << vocab << ",\"width\":" << width << "}";
        return s.str();
    }
    std::string signature() const { return "wl1:" + sha256Hex(canonical()); }
    uint64_t tokensPerStep() const { return uint64_t(batch) * context; }
};

// ---- Kernel registry ----
enum class Classification { Candidate, Historical, Qualified, Rejected };
inline const char* classificationName(Classification c) {
    switch (c) {
        case Classification::Candidate: return "candidate";
        case Classification::Historical: return "historical";
        case Classification::Qualified: return "qualified";
        case Classification::Rejected: return "rejected";
    }
    return "unknown";
}
struct KernelRecord {
    std::string id;                 // e.g. candidate57, profile:1024x640x640:fp16
    std::string workloadSignature;  // wl1:... or historical:unspecified
    std::string precision;          // fp32|fp16
    uint32_t m = 0, n = 0, k = 0, flags = 0, slot = 0;
    double tokPerS = 0, mfuPercent = 0;
    uint32_t enduranceSteps = 0, enduranceRequired = 1000;
    bool correctnessPassed = false;
    Classification classification = Classification::Candidate;
    std::string notes;
    // Gate reasons; empty means selectable for execution.
    std::vector<std::string> gate(double minTokPerS = 0) const {
        std::vector<std::string> r;
        if (classification == Classification::Historical) r.push_back("historical_only_not_deployed");
        if (classification == Classification::Rejected) r.push_back("rejected");
        if (classification == Classification::Candidate) r.push_back("candidate_not_qualified");
        if (!correctnessPassed) r.push_back("correctness_not_passed");
        if (enduranceSteps < enduranceRequired)
            r.push_back("endurance_incomplete_" + std::to_string(enduranceSteps) + "/" +
                        std::to_string(enduranceRequired));
        if (minTokPerS > 0 && tokPerS < minTokPerS) r.push_back("below_tok_per_s_gate");
        return r;
    }
    bool selectable(double minTokPerS = 0) const { return gate(minTokPerS).empty(); }
};
inline KernelRecord candidate57() {
    KernelRecord r;
    r.id = "candidate57"; r.workloadSignature = "historical:unspecified";
    r.precision = "fp32"; r.tokPerS = 12997.1; r.mfuPercent = 44.836;
    r.enduranceSteps = 838; r.enduranceRequired = 1000;
    r.correctnessPassed = false; r.classification = Classification::Historical;
    r.notes = "Historical only; 838/1000 endurance incomplete; not deployed.";
    return r;
}
class KernelRegistry {
    std::map<std::string, KernelRecord> byId_;
public:
    KernelRegistry() { byId_.emplace("candidate57", candidate57()); }
    // Historical records cannot be silently reclassified qualified under the same id.
    void upsert(const KernelRecord& rec) {
        if (rec.id.empty()) throw std::runtime_error("genesis registry: empty kernel id");
        auto it = byId_.find(rec.id);
        if (it != byId_.end() && it->second.classification == Classification::Historical &&
            rec.classification == Classification::Qualified)
            throw std::runtime_error("genesis registry: historical record cannot be promoted "
                                     "without a new qualification run/id");
        byId_[rec.id] = rec;
    }
    const KernelRecord* get(const std::string& id) const {
        auto it = byId_.find(id); return it == byId_.end() ? nullptr : &it->second;
    }
    // Execution selection: only qualified+correct+endurance-complete records pass.
    // Profile candidates under live validation use registerCandidate + markValidated,
    // which is a separate path and never promotes a historical record.
    const KernelRecord& selectForExecution(const std::string& id) const {
        const KernelRecord* r = get(id);
        if (!r) throw std::runtime_error("genesis registry: unknown kernel " + id);
        auto reasons = r->gate();
        if (!reasons.empty()) {
            std::string msg = "genesis registry: kernel " + id + " not selectable:";
            for (auto& x : reasons) msg += " " + x;
            throw std::runtime_error(msg);
        }
        return *r;
    }
    void registerCandidate(const KernelRecord& rec) {
        KernelRecord r = rec; r.classification = Classification::Candidate; upsert(r);
    }
    void markValidated(const std::string& id, bool ok) {
        auto it = byId_.find(id);
        if (it == byId_.end()) throw std::runtime_error("genesis registry: unknown kernel " + id);
        if (it->second.classification == Classification::Historical)
            throw std::runtime_error("genesis registry: historical record cannot be validated in-place");
        it->second.correctnessPassed = ok;
        if (!ok) it->second.classification = Classification::Rejected;
    }
    size_t size() const { return byId_.size(); }
    std::string summary() const {
        std::ostringstream s;
        s << "genesis_kernel_registry=" << byId_.size();
        for (auto& kv : byId_)
            s << " genesis_kernel=" << kv.first << ":" << classificationName(kv.second.classification);
        return s.str();
    }
};

// ---- Memory planning (lifetime arena, port of Phase 1 ArenaPlanner) ----
inline uint64_t alignUp(uint64_t n, uint64_t a) {
    if (!a || (a & (a - 1))) throw std::runtime_error("genesis arena: alignment must be power of two");
    return (n + a - 1) / a * a;
}
struct Allocation {
    std::string name; uint64_t sizeBytes; int64_t firstUse, lastUse; uint64_t alignment = 256;
};
struct Placement { std::string name; uint64_t offset, sizeBytes, alignedSize; };
struct ArenaPlan {
    std::vector<Placement> placements;
    uint64_t peakBytes = 0, livePeakBytes = 0, fragmentationBytes = 0;
    uint64_t budgetBytes = 0; bool fits = true; int64_t headroomBytes = 0;
};
inline ArenaPlan planArena(std::vector<Allocation> allocs, uint64_t budgetBytes) {
    for (auto& a : allocs) {
        if (!a.sizeBytes) throw std::runtime_error("genesis arena: " + a.name + " size>0 required");
        if (a.lastUse < a.firstUse) throw std::runtime_error("genesis arena: " + a.name + " bad lifetime");
        alignUp(1, a.alignment);
    }
    std::sort(allocs.begin(), allocs.end(), [](const Allocation& a, const Allocation& b) {
        if (a.firstUse != b.firstUse) return a.firstUse < b.firstUse;
        if (a.sizeBytes != b.sizeBytes) return a.sizeBytes > b.sizeBytes;
        return a.name < b.name;
    });
    for (size_t i = 1; i < allocs.size(); ++i)
        if (allocs[i].name == allocs[i-1].name)
            throw std::runtime_error("genesis arena: duplicate allocation " + allocs[i].name);
    struct Free { uint64_t offset, size; int64_t availableAfter; };
    std::vector<Free> freeBlocks;
    ArenaPlan plan; uint64_t high = 0;
    for (auto& a : allocs) {
        uint64_t need = alignUp(a.sizeBytes, a.alignment);
        int best = -1;
        for (size_t i = 0; i < freeBlocks.size(); ++i) {
            auto& f = freeBlocks[i];
            if (f.availableAfter < a.firstUse && f.size >= need && f.offset % a.alignment == 0 &&
                (best < 0 || f.size < freeBlocks[size_t(best)].size)) best = int(i);
        }
        uint64_t off;
        if (best >= 0) {
            Free f = freeBlocks[size_t(best)];
            freeBlocks.erase(freeBlocks.begin() + best);
            off = f.offset;
            if (f.size > need) freeBlocks.push_back({off + need, f.size - need, a.lastUse});
        } else { off = alignUp(high, a.alignment); high = off + need; }
        plan.placements.push_back({a.name, off, a.sizeBytes, need});
        freeBlocks.push_back({off, need, a.lastUse});
    }
    plan.peakBytes = high;
    for (auto& a : allocs) {
        uint64_t live = 0;
        for (auto& b : allocs)
            if (b.firstUse <= a.firstUse && a.firstUse <= b.lastUse)
                live += alignUp(b.sizeBytes, b.alignment);
        plan.livePeakBytes = std::max(plan.livePeakBytes, live);
    }
    plan.fragmentationBytes = plan.peakBytes - plan.livePeakBytes;
    plan.budgetBytes = budgetBytes;
    plan.fits = !budgetBytes || plan.peakBytes <= budgetBytes;
    plan.headroomBytes = int64_t(budgetBytes) - int64_t(plan.peakBytes);
    return plan;
}

// Pre-flight estimate for the apex_v2 transformer shape. This is a planning
// bound, not a measurement: params*(w+next+grad+adam2) + per-layer retained
// activations + logits/scores/scratch. Recompute/aliasing reduce the real
// footprint; the estimate deliberately does not assume them.
struct MemoryEstimate {
    uint64_t params = 0, paramStateBytes = 0, activationBytes = 0;
    uint64_t logitsBytes = 0, scratchBytes = 0, totalBytes = 0;
};
inline MemoryEstimate estimateTransformer(const Workload& w, bool mixed, bool accumulation) {
    w.validate();
    uint64_t B = w.batch, T = w.context, D = w.width, L = w.layers, V = w.vocab;
    uint64_t R = B * T, H = 4 * D, P = B * w.heads * T * T;
    MemoryEstimate e;
    e.params = D * (V + T) + L * (12 * D * D + 13 * D) + 2 * D;
    // w + next + grad + Adam state(2) = 5 fp32 copies; +2 accumulation buffers.
    e.paramStateBytes = e.params * 4 * (accumulation ? 7 : 5);
    // Retained per layer: 11 x R*D + 2 x R*H + 2 x P (fp32), see Runtime::init.
    e.activationBytes = L * (11 * R * D + 2 * R * H + 2 * P) * 4;
    e.logitsBytes = (R * V + R * D + R * H) * 4;
    uint64_t largest = std::max({V * D, H * D, R * V, R * H, P});
    e.scratchBytes = largest * 4 * (mixed ? 3 : 2);
    e.totalBytes = e.paramStateBytes + e.activationBytes + e.logitsBytes + e.scratchBytes;
    return e;
}
inline std::vector<Allocation> transformerAllocations(const Workload& w, bool mixed) {
    auto e = estimateTransformer(w, mixed, false);
    // Lifetimes: params live whole step (0..3), activations fwd..bwd (1..2),
    // logits/scratch transient (1..1 / 2..2) so the planner can reuse them.
    return {
        {"param_state", e.paramStateBytes, 0, 3},
        {"activations", e.activationBytes, 1, 2},
        {"logits", e.logitsBytes, 1, 1},
        {"scratch_fwd", e.scratchBytes, 1, 1},
        {"scratch_bwd", e.scratchBytes, 2, 2},
    };
}

// ---- Checkpoint manifest validation (shard safety, no file loading) ----
struct Shard { std::string name, sha256; uint64_t sizeBytes = 0; };
inline std::vector<std::string> validateManifest(int formatVersion, int64_t step,
                                                 const std::string& workloadSignature,
                                                 const std::vector<Shard>& shards,
                                                 uint64_t declaredTotal = 0) {
    std::vector<std::string> errors;
    if (formatVersion != 1) errors.push_back("unsupported_format_version");
    if (step < 0) errors.push_back("bad_step");
    if (workloadSignature.empty()) errors.push_back("missing_workload_signature");
    if (shards.empty()) errors.push_back("no_shards");
    std::map<std::string, bool> seen; uint64_t total = 0;
    for (auto& s : shards) {
        if (s.name.empty() || seen[s.name]) errors.push_back("duplicate_or_empty_shard:" + s.name);
        seen[s.name] = true;
        if (s.name.find("..") != std::string::npos || (!s.name.empty() && (s.name[0] == '/' || s.name[0] == '\\')) ||
            (s.name.size() > 1 && s.name[1] == ':'))
            errors.push_back("unsafe_shard_path:" + s.name);
        bool shaOk = s.sha256.size() == 64 &&
            s.sha256.find_first_not_of("0123456789abcdef") == std::string::npos;
        if (!shaOk) errors.push_back("bad_sha256:" + s.name);
        if (!s.sizeBytes) errors.push_back("bad_size:" + s.name); else total += s.sizeBytes;
    }
    if (declaredTotal && declaredTotal != total) errors.push_back("total_bytes_mismatch");
    return errors;
}

}  // namespace genesis
