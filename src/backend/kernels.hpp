// Fermi Kernel Engine V1: kernel catalogue (F0-F9), configuration constraints, HLSL macro
// generation, CPU reference, numerical validation, statistics, tuning cache and F9 selection.
#pragma once
#include "backend.hpp"
#include <utility>

namespace bc {

// F0..F8 in order. F9 is not a shader: it is the automatic per-shape selection (KernelSelector).
const std::vector<KernelConfig>& builtin_kernels();
bool find_builtin(const std::string& id, KernelConfig& out);
// Parses "F0".."F8", "tl_M8_N32_K16" or "rb_BM64_BN64_BK16_TM4_TN4_V1_U1_D1_P1".
bool parse_kernel(const std::string& id, KernelConfig& out);
std::string kernel_description(const KernelConfig& c);

// Empty string when the configuration can be compiled for this device; otherwise the reason.
std::string check_config(const KernelConfig& c, const Capabilities& caps);
std::vector<std::pair<std::string, std::string>> kernel_macros(const KernelConfig& c);
const char* kernel_source_name(const KernelConfig& c);  // fermi_gemm_ref/tiled/rb
void kernel_groups(const KernelConfig& c, uint32_t n, uint32_t rows, uint32_t& gx, uint32_t& gy);
uint32_t kernel_row_block(const KernelConfig& c);  // rows of C per group

// Embedded HLSL sources (generated at build time from shaders/dx11).
const std::string& hlsl_source(const std::string& name);  // "fermi_common.hlsli", "fermi_gemm_rb.hlsl", ...
std::string hlsl_kernel_version();                        // FNV-1a of every embedded source

// Catalyst search space (Phase 5). quick | standard | exhaustive.
std::vector<KernelConfig> tuning_space(const std::string& level, const Capabilities& caps);

// ---- numerics -----------------------------------------------------------------------------
struct HostMatrices {
    std::vector<float> a, b, bias;
    GemmShape shape;
    uint64_t seed = 0;
};
HostMatrices make_inputs(const GemmShape& s, uint64_t seed, bool bias);

struct ValidationResult {
    bool passed = false;
    bool sampled = false;          // large shapes: random sample + every boundary row/column
    uint64_t checked = 0, violations = 0;
    double max_abs_err = 0, max_rel_err = 0, worst_tolerance_ratio = 0;
    bool nonfinite = false;
    std::string detail;
};
// CPU reference in double precision. Tolerance per element: 8*sqrt(K)*eps32*sum|a*b| + 1e-6,
// a rounding bound that still catches a single wrong or missing product term.
ValidationResult validate_gemm(const HostMatrices& in, const std::vector<float>& c, Activation act,
                               uint64_t full_limit = 1ull << 20);
void cpu_gemm(const float* a, const float* b, const float* bias, float* c, const GemmShape& s, Activation act,
              unsigned threads = 0);

// ---- statistics ---------------------------------------------------------------------------
struct Summary {
    size_t n = 0;
    double min = 0, max = 0, mean = 0, median = 0, p10 = 0, p90 = 0, p95 = 0, mad = 0;
};
Summary summarize(std::vector<double> v);

// ---- tuning cache (shared with tools/catalyst_dx11.py; tab-separated, one winner per key) --
struct CacheEntry {
    std::string backend, vendor, device, driver, kernel_version;
    GemmShape shape;
    Activation act = Activation::None;
    std::string config;
    double gflops = 0, max_rel_err = 0, rel_mad = 0;
    uint32_t samples = 0;
    std::string timestamp, source;  // source: "catalyst" | "native-tune"
};
class TuningCache {
public:
    bool load(const std::string& path, std::string* error = nullptr);
    bool save(const std::string& path, std::string* error = nullptr) const;
    // Exact identity match: backend, vendor, device, driver and kernel version.
    const CacheEntry* lookup(const AdapterInfo& a, const std::string& kernel_version, const GemmShape& s,
                             Activation act, bool nearest) const;
    void put(const CacheEntry& e);  // replaces an entry with the same key
    const std::vector<CacheEntry>& entries() const { return entries_; }
    static std::string key(const CacheEntry& e);
private:
    std::vector<CacheEntry> entries_;
};
CacheEntry make_cache_entry(const AdapterInfo& a, const std::string& kernel_version, const GemmShape& s, Activation act);

// F9: picks a validated kernel per shape, from the cache when it matches this exact adapter,
// driver and kernel version, otherwise from a shape heuristic over validated built-ins.
class KernelSelector {
public:
    KernelSelector(const AdapterInfo& a, std::string kernel_version) : adapter_(a), version_(std::move(kernel_version)) {}
    void set_cache(const TuningCache* c) { cache_ = c; }
    void mark_validated(const std::string& canonical, bool ok) { validated_[canonical] = ok; }
    bool is_validated(const std::string& canonical) const;
    KernelConfig select(const GemmShape& s, Activation act, std::string* reason) const;
private:
    AdapterInfo adapter_;
    std::string version_;
    const TuningCache* cache_ = nullptr;
    std::map<std::string, bool> validated_;
};

}  // namespace bc
