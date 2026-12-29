#include "kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace bc {

namespace {
struct EmbeddedSource { const char* name; const char* text; };
#include "bc_hlsl_sources.inc"  // generated: static const EmbeddedSource kHlslSources[] = {...};

KernelConfig tiled(const char* id, uint32_t m, uint32_t n, uint32_t k) {
    KernelConfig c;
    c.id = id; c.family = 1; c.bm = m; c.bn = n; c.bk = k; c.tm = c.tn = 1; c.pad = 1;
    return c;
}
KernelConfig rb(const char* id, uint32_t bm, uint32_t bn, uint32_t bk, uint32_t tm, uint32_t tn, bool vec, bool unroll, bool dbuf, uint32_t pad = 1) {
    KernelConfig c;
    c.id = id; c.family = 2; c.bm = bm; c.bn = bn; c.bk = bk; c.tm = tm; c.tn = tn;
    c.vec = vec; c.unroll = unroll; c.dbuf = dbuf; c.pad = pad;
    return c;
}
uint32_t ceil_div(uint64_t a, uint64_t b) { return uint32_t((a + b - 1) / b); }
}  // namespace

const char* to_string(Activation a) {
    switch (a) { case Activation::Relu: return "relu"; case Activation::Gelu: return "gelu"; default: return "none"; }
}

std::string KernelConfig::canonical() const {
    char buf[128];
    if (family == 0) return "F0";
    if (family == 1) { std::snprintf(buf, sizeof buf, "tl_M%u_N%u_K%u", bm, bn, bk); return buf; }
    std::snprintf(buf, sizeof buf, "rb_BM%u_BN%u_BK%u_TM%u_TN%u_V%d_U%d_D%d_P%u", bm, bn, bk, tm, tn, int(vec), int(unroll), int(dbuf), pad);
    return buf;
}
uint32_t KernelConfig::threads() const {
    if (family == 0) return 256;
    if (family == 1) return bm * bn;
    return (bm / std::max(1u, tm)) * (bn / std::max(1u, tn));
}
uint32_t KernelConfig::shared_bytes() const {
    if (family == 0) return 0;
    if (family == 1) return (bm * (bk + 1) + bk * bn) * 4;
    return (dbuf ? 2 : 1) * bk * ((bm + pad) + (bn + pad)) * 4;
}

const std::vector<KernelConfig>& builtin_kernels() {
    static const std::vector<KernelConfig> k = [] {
        std::vector<KernelConfig> v;
        KernelConfig f0; f0.id = "F0"; f0.family = 0; f0.bm = f0.bn = 16; f0.bk = 1; f0.tm = f0.tn = 1;
        v.push_back(f0);
        v.push_back(tiled("F1", 8, 8, 8));
        v.push_back(tiled("F2", 16, 16, 16));
        v.push_back(tiled("F3", 8, 32, 16));                            // 32 columns x 8 rows
        v.push_back(rb("F4", 64, 64, 16, 4, 4, false, false, false));   // register blocking
        v.push_back(rb("F5", 64, 64, 16, 4, 4, true, false, false));    // + float4 global loads
        v.push_back(rb("F6", 64, 64, 16, 4, 4, true, true, false));     // + unrolled accumulation
        v.push_back(rb("F7", 64, 64, 16, 4, 4, true, true, true));      // + double-buffered tiles
        v.push_back(rb("F8", 64, 64, 16, 4, 4, true, true, true));      // F7 with fused bias+activation
        return v;
    }();
    return k;
}

bool find_builtin(const std::string& id, KernelConfig& out) {
    for (auto& k : builtin_kernels()) if (k.id == id) { out = k; return true; }
    return false;
}

bool parse_kernel(const std::string& id, KernelConfig& out) {
    if (find_builtin(id, out)) return true;
    unsigned a, b, c, d, e, v, u, db, p;
    if (std::sscanf(id.c_str(), "tl_M%u_N%u_K%u", &a, &b, &c) == 3) {
        out = tiled("", a, b, c);
        out.id = out.canonical();
        return true;
    }
    if (std::sscanf(id.c_str(), "rb_BM%u_BN%u_BK%u_TM%u_TN%u_V%u_U%u_D%u_P%u", &a, &b, &c, &d, &e, &v, &u, &db, &p) == 9) {
        out = rb("", a, b, c, d, e, v != 0, u != 0, db != 0, p);
        out.id = out.canonical();
        return true;
    }
    return false;
}

std::string kernel_description(const KernelConfig& c) {
    static const std::map<std::string, std::string> d = {
        {"F0", "reference: one thread per output, global loads"},
        {"F1", "8x8 shared-memory tiling"},
        {"F2", "16x16 shared-memory tiling"},
        {"F3", "32x8 rectangular tiling (32 columns per warp row)"},
        {"F4", "register-blocked 64x64 tile, 4x4 outputs per thread"},
        {"F5", "F4 + vectorized float4 global loads"},
        {"F6", "F5 + fully unrolled accumulation"},
        {"F7", "F6 + double-buffered shared tiles with register prefetch"},
        {"F8", "F7 with fused bias and activation epilogue"}};
    auto it = d.find(c.id);
    if (it != d.end()) return it->second;
    return "generated candidate " + c.canonical();
}

std::string check_config(const KernelConfig& c, const Capabilities& caps) {
    const uint32_t maxThreads = caps.max_threads_per_group ? caps.max_threads_per_group : 1024;
    const uint32_t maxShared = caps.max_shared_bytes ? caps.max_shared_bytes : 32768;
    if (c.family == 0) return 256 <= maxThreads ? "" : "device allows fewer than 256 threads per group";
    if (c.family == 1) {
        if (!c.bm || !c.bn || !c.bk) return "zero tile dimension";
        if (c.threads() > maxThreads) return "threads per group exceed device limit";
        if (c.bn > 1024 || c.bm > 1024) return "numthreads dimension above 1024";
        if (c.shared_bytes() > maxShared) return "shared memory exceeds device limit";
        return "";
    }
    if (!c.bm || !c.bn || !c.bk || !c.tm || !c.tn) return "zero dimension";
    if (c.bm % c.tm || c.bn % c.tn) return "tile not divisible by register block";
    if (c.bk % 4) return "BK must be a multiple of 4";
    if (c.tm * c.tn > 64) return "register block above 64 accumulators (GF110 allows 63 registers per thread)";
    if (c.pad > 8) return "PAD above 8";
    const uint32_t nt = c.threads();
    if (nt < 32 || nt > maxThreads) return "threads per group outside 32.." + std::to_string(maxThreads);
    const uint64_t qa = c.vec ? uint64_t(c.bm) * c.bk / 4 : uint64_t(c.bm) * c.bk;
    const uint64_t qb = c.vec ? uint64_t(c.bk) * c.bn / 4 : uint64_t(c.bk) * c.bn;
    if (qa < nt || qa % nt || qb < nt || qb % nt) return "tile loads do not divide evenly across threads";
    if (c.vec && (c.bn % 4)) return "vector loads need BN % 4 == 0";
    if (c.shared_bytes() > maxShared) return "shared memory " + std::to_string(c.shared_bytes()) + " exceeds " + std::to_string(maxShared);
    return "";
}

std::vector<std::pair<std::string, std::string>> kernel_macros(const KernelConfig& c) {
    auto s = [](uint32_t v) { return std::to_string(v); };
    if (c.family == 0) return {};
    if (c.family == 1) return {{"TILE_M", s(c.bm)}, {"TILE_N", s(c.bn)}, {"TILE_K", s(c.bk)}};
    return {{"BM", s(c.bm)}, {"BN", s(c.bn)}, {"BK", s(c.bk)}, {"TM", s(c.tm)}, {"TN", s(c.tn)},
            {"VEC", c.vec ? "1" : "0"}, {"UNROLL", c.unroll ? "1" : "0"}, {"DBUF", c.dbuf ? "1" : "0"}, {"PAD", s(c.pad)}};
}

const char* kernel_source_name(const KernelConfig& c) {
    return c.family == 0 ? "fermi_gemm_ref.hlsl" : c.family == 1 ? "fermi_gemm_tiled.hlsl" : "fermi_gemm_rb.hlsl";
}

uint32_t kernel_row_block(const KernelConfig& c) { return c.family == 0 ? 16 : c.bm; }

void kernel_groups(const KernelConfig& c, uint32_t n, uint32_t rows, uint32_t& gx, uint32_t& gy) {
    const uint32_t bn = c.family == 0 ? 16 : c.bn;
    gx = ceil_div(n, bn);
    gy = ceil_div(rows, kernel_row_block(c));
}

const std::string& hlsl_source(const std::string& name) {
    static std::map<std::string, std::string> m = [] {
        std::map<std::string, std::string> r;
        for (auto& s : kHlslSources) r[s.name] = s.text;
        return r;
    }();
    auto it = m.find(name);
    if (it == m.end()) throw std::runtime_error("no embedded HLSL source " + name);
    return it->second;
}

std::string hlsl_kernel_version() {
    uint64_t h = 1469598103934665603ull;
    for (auto& s : kHlslSources) { h = fnv1a64(s.name, h); h = fnv1a64(s.text, h); }
    return "fermi-v1-" + hex64(h).substr(0, 12);
}

std::vector<KernelConfig> tuning_space(const std::string& level, const Capabilities& caps) {
    std::vector<KernelConfig> out;
    std::set<std::string> seen;
    auto add = [&](const KernelConfig& c) {
        if (check_config(c, caps).empty() && seen.insert(c.canonical()).second) out.push_back(c);
    };
    for (auto& k : builtin_kernels()) if (k.family) add(k);
    if (level == "quick") {
        // Small, diverse set: the main tile/register-block shapes at three K depths, with and
        // without vector loads, double-buffered and unrolled (invalid combinations drop out).
        for (auto [bm, bn, tm, tn] : std::vector<std::array<uint32_t, 4>>{{64, 64, 4, 4}, {128, 64, 8, 4}, {64, 128, 4, 8}, {128, 128, 8, 8},
                                                                          {32, 64, 2, 4}, {64, 32, 4, 2}, {32, 32, 2, 2}, {128, 32, 8, 2}})
            for (uint32_t bk : {8u, 16u, 32u})
                for (int vec = 0; vec < 2; ++vec)
                    add(rb("", bm, bn, bk, tm, tn, vec, true, true));
    } else {
        const bool all = level == "exhaustive";
        const std::vector<uint32_t> tiles = {16, 32, 64, 128}, depths = {8, 16, 32}, blocks = {1, 2, 4, 8};
        const std::vector<uint32_t> pads = all ? std::vector<uint32_t>{0, 1, 4} : std::vector<uint32_t>{1};
        for (uint32_t bm : tiles) for (uint32_t bn : tiles) for (uint32_t bk : depths)
            for (uint32_t tm : blocks) for (uint32_t tn : blocks) {
                const uint32_t acc = tm * tn;
                if (!all && (acc < 4 || acc > 32)) continue;  // GF110: 63 registers per thread
                const uint32_t nt = (bm / tm) * (bn / tn);
                if (!all && (nt < 64 || nt > 256)) continue;
                for (int vec = 0; vec < 2; ++vec) for (int dbuf = 0; dbuf < 2; ++dbuf)
                    for (int unroll = (all ? 0 : 1); unroll < 2; ++unroll)
                        for (uint32_t pad : pads)
                            add(rb("", bm, bn, bk, tm, tn, vec, unroll, dbuf, pad));
            }
    }
    for (auto& c : out) if (c.id.empty()) c.id = c.canonical();
    return out;
}

// ---- numerics -----------------------------------------------------------------------------

HostMatrices make_inputs(const GemmShape& s, uint64_t seed, bool bias) {
    HostMatrices h;
    h.shape = s;
    h.seed = seed;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    h.a.resize(size_t(s.m) * s.k);
    h.b.resize(size_t(s.k) * s.n);
    for (auto& x : h.a) x = d(rng);
    for (auto& x : h.b) x = d(rng);
    if (bias) { h.bias.resize(s.n); for (auto& x : h.bias) x = d(rng); }
    return h;
}

static double act_d(double v, Activation act) {
    if (act == Activation::Relu) return v > 0 ? v : 0;
    if (act == Activation::Gelu) return 0.5 * v * (1.0 + std::tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
    return v;
}

static unsigned worker_count(unsigned req) {
    unsigned t = req ? req : std::thread::hardware_concurrency();
    return std::max(1u, std::min(t, 64u));
}

template <class F>
static void parallel_rows(const std::vector<uint32_t>& rows, unsigned threads, F f) {
    std::vector<std::thread> pool;
    const unsigned n = std::min<unsigned>(worker_count(threads), unsigned(std::max<size_t>(rows.size(), 1)));
    for (unsigned t = 0; t < n; ++t)
        pool.emplace_back([&, t] { for (size_t i = t; i < rows.size(); i += n) f(rows[i]); });
    for (auto& th : pool) th.join();
}

void cpu_gemm(const float* a, const float* b, const float* bias, float* c, const GemmShape& s, Activation act, unsigned threads) {
    std::vector<uint32_t> rows(s.m);
    for (uint32_t i = 0; i < s.m; ++i) rows[i] = i;
    parallel_rows(rows, threads, [&](uint32_t r) {
        float* out = c + size_t(r) * s.n;
        std::fill(out, out + s.n, 0.f);
        for (uint32_t k = 0; k < s.k; ++k) {
            const float av = a[size_t(r) * s.k + k];
            const float* br = b + size_t(k) * s.n;
            for (uint32_t j = 0; j < s.n; ++j) out[j] += av * br[j];
        }
        for (uint32_t j = 0; j < s.n; ++j) out[j] = float(act_d(double(out[j]) + (bias ? bias[j] : 0.f), act));
    });
}

ValidationResult validate_gemm(const HostMatrices& in, const std::vector<float>& c, Activation act, uint64_t full_limit) {
    const GemmShape s = in.shape;
    ValidationResult r;
    if (c.size() < size_t(s.m) * s.n) { r.detail = "output too small"; return r; }
    std::vector<uint32_t> rows;
    if (uint64_t(s.m) * s.n * s.k <= full_limit * 2048ull) {
        for (uint32_t i = 0; i < s.m; ++i) rows.push_back(i);
    } else {
        r.sampled = true;
        std::set<uint32_t> pick;
        for (uint32_t i : {0u, 1u, s.m / 2, s.m - 2, s.m - 1}) if (i < s.m) pick.insert(i);
        for (uint32_t blk : {8u, 16u, 32u, 64u, 128u})  // tile boundaries of every kernel family
            for (uint32_t i = blk; i < s.m && pick.size() < 48; i += std::max(blk, s.m / 8)) { pick.insert(i - 1); pick.insert(i); }
        std::mt19937_64 rng(in.seed ^ 0x9e3779b97f4a7c15ull);
        while (pick.size() < std::min<size_t>(s.m, 96)) pick.insert(uint32_t(rng() % s.m));
        rows.assign(pick.begin(), pick.end());
    }
    const double eps = 1.1920929e-7;
    const double tscale = 8.0 * std::sqrt(double(std::max(1u, s.k))) * eps;
    struct Acc { uint64_t checked = 0, viol = 0; double maxAbs = 0, maxRel = 0, worst = 0; bool nonfinite = false; std::string first; };
    std::vector<Acc> per(rows.size());
    std::vector<size_t> index(s.m, 0);
    for (size_t i = 0; i < rows.size(); ++i) index[rows[i]] = i;
    parallel_rows(rows, 0, [&](uint32_t row) {
        Acc& acc = per[index[row]];
        std::vector<double> sum(s.n, 0.0), mag(s.n, 0.0);
        for (uint32_t k = 0; k < s.k; ++k) {
            const double av = in.a[size_t(row) * s.k + k];
            const float* br = &in.b[size_t(k) * s.n];
            for (uint32_t j = 0; j < s.n; ++j) { const double p = av * br[j]; sum[j] += p; mag[j] += std::fabs(p); }
        }
        for (uint32_t j = 0; j < s.n; ++j) {
            double pre = sum[j], m = mag[j];
            if (!in.bias.empty()) { pre += in.bias[j]; m += std::fabs(in.bias[j]); }
            const double ref = act_d(pre, act);
            const double got = c[size_t(row) * s.n + j];
            double tol = tscale * m + 1e-6;
            if (act == Activation::Gelu) tol = tol * 1.2 + 2e-6 * std::fabs(ref) + 1e-6;
            ++acc.checked;
            if (!std::isfinite(got)) {
                if (!acc.viol) { std::ostringstream o; o << "non-finite C[" << row << "][" << j << "]=" << got << " ref=" << ref; acc.first = o.str(); }
                acc.nonfinite = true; ++acc.viol; continue;
            }
            const double e = std::fabs(got - ref);
            acc.maxAbs = std::max(acc.maxAbs, e);
            acc.maxRel = std::max(acc.maxRel, e / std::max(std::fabs(ref), 1e-3));
            acc.worst = std::max(acc.worst, e / tol);
            if (e > tol) {
                if (!acc.viol) { std::ostringstream o; o << "C[" << row << "][" << j << "]=" << got << " ref=" << ref << " tol=" << tol; acc.first = o.str(); }
                ++acc.viol;
            }
        }
    });
    for (auto& a : per) {
        r.checked += a.checked; r.violations += a.viol;
        r.max_abs_err = std::max(r.max_abs_err, a.maxAbs);
        r.max_rel_err = std::max(r.max_rel_err, a.maxRel);
        r.worst_tolerance_ratio = std::max(r.worst_tolerance_ratio, a.worst);
        r.nonfinite = r.nonfinite || a.nonfinite;
        if (r.detail.empty() && !a.first.empty()) r.detail = a.first;
    }
    r.passed = r.violations == 0 && r.checked > 0;
    return r;
}

Summary summarize(std::vector<double> v) {
    Summary s;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
    s.n = v.size();
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    auto pct = [&](double p) {
        const double pos = p * double(v.size() - 1);
        const size_t lo = size_t(pos);
        const size_t hi = std::min(lo + 1, v.size() - 1);
        return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
    };
    s.min = v.front(); s.max = v.back();
    double t = 0; for (double x : v) t += x; s.mean = t / double(v.size());
    s.median = pct(0.5); s.p10 = pct(0.1); s.p90 = pct(0.9); s.p95 = pct(0.95);
    std::vector<double> dev;
    for (double x : v) dev.push_back(std::fabs(x - s.median));
    std::sort(dev.begin(), dev.end());
    s.mad = dev[dev.size() / 2];
    return s;
}

// ---- tuning cache -------------------------------------------------------------------------

static const char* kCacheHeader = "# biocompute-kernel-cache v1\tbackend\tvendor\tdevice\tdriver\tkernel_version\tm\tn\tk\tact\tconfig\tgflops\tmax_rel_err\trel_mad\tsamples\ttimestamp\tsource";

std::string TuningCache::key(const CacheEntry& e) {
    std::ostringstream o;
    o << e.backend << '|' << e.vendor << '|' << e.device << '|' << e.driver << '|' << e.kernel_version << '|'
      << e.shape.m << 'x' << e.shape.n << 'x' << e.shape.k << '|' << to_string(e.act);
    return o.str();
}

bool TuningCache::load(const std::string& path, std::string* error) {
    std::ifstream f(path);
    if (!f) { if (error) *error = "cannot open " + path; return false; }
    entries_.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> t;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, '\t')) t.push_back(cell);
        if (t.size() < 16) continue;
        try {
            CacheEntry e;
            e.backend = t[0]; e.vendor = t[1]; e.device = t[2]; e.driver = t[3]; e.kernel_version = t[4];
            e.shape = {uint32_t(std::stoul(t[5])), uint32_t(std::stoul(t[6])), uint32_t(std::stoul(t[7]))};
            e.act = t[8] == "relu" ? Activation::Relu : t[8] == "gelu" ? Activation::Gelu : Activation::None;
            e.config = t[9]; e.gflops = std::stod(t[10]); e.max_rel_err = std::stod(t[11]); e.rel_mad = std::stod(t[12]);
            e.samples = uint32_t(std::stoul(t[13])); e.timestamp = t[14]; e.source = t[15];
            KernelConfig probe;
            if (!parse_kernel(e.config, probe)) continue;  // unknown config: ignore rather than trust
            put(e);
        } catch (...) { continue; }
    }
    return true;
}

bool TuningCache::save(const std::string& path, std::string* error) const {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) { if (error) *error = "cannot write " + tmp; return false; }
        f << kCacheHeader << "\n";
        for (auto& e : entries_)
            f << e.backend << '\t' << e.vendor << '\t' << e.device << '\t' << e.driver << '\t' << e.kernel_version << '\t'
              << e.shape.m << '\t' << e.shape.n << '\t' << e.shape.k << '\t' << to_string(e.act) << '\t' << e.config << '\t'
              << e.gflops << '\t' << e.max_rel_err << '\t' << e.rel_mad << '\t' << e.samples << '\t' << e.timestamp << '\t' << e.source << "\n";
        if (!f) { if (error) *error = "write failed " + tmp; return false; }
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { if (error) *error = "rename failed " + path; return false; }
    return true;
}

void TuningCache::put(const CacheEntry& e) {
    const std::string k = key(e);
    for (auto& x : entries_) if (key(x) == k) { x = e; return; }
    entries_.push_back(e);
}

static std::string hex4(uint32_t v) { char b[16]; std::snprintf(b, sizeof b, "%04x", v); return b; }

CacheEntry make_cache_entry(const AdapterInfo& a, const std::string& kv, const GemmShape& s, Activation act) {
    CacheEntry e;
    e.backend = to_string(a.backend); e.vendor = hex4(a.vendor_id); e.device = hex4(a.device_id);
    e.driver = a.driver_version.empty() ? "unavailable" : a.driver_version;
    e.kernel_version = kv; e.shape = s; e.act = act;
    std::time_t now = std::time(nullptr);
    char ts[32]; std::strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    e.timestamp = ts;
    return e;
}

const CacheEntry* TuningCache::lookup(const AdapterInfo& a, const std::string& kv, const GemmShape& s, Activation act, bool nearest) const {
    const CacheEntry id = make_cache_entry(a, kv, s, act);
    const CacheEntry* best = nullptr;
    double bestDist = 1e30;
    for (auto& e : entries_) {
        if (e.backend != id.backend || e.vendor != id.vendor || e.device != id.device || e.driver != id.driver ||
            e.kernel_version != kv || e.act != act)
            continue;
        if (e.shape.m == s.m && e.shape.n == s.n && e.shape.k == s.k) return &e;
        if (!nearest) continue;
        auto ld = [](uint32_t x, uint32_t y) { return std::fabs(std::log2(double(std::max(1u, x)) / double(std::max(1u, y)))); };
        const double dm = ld(e.shape.m, s.m), dn = ld(e.shape.n, s.n), dk = ld(e.shape.k, s.k);
        if (dm > 1.0 || dn > 1.0 || dk > 1.0) continue;  // only within 2x in every dimension
        if (dm + dn + dk < bestDist) { bestDist = dm + dn + dk; best = &e; }
    }
    return best;
}

bool KernelSelector::is_validated(const std::string& c) const {
    auto it = validated_.find(c);
    return it != validated_.end() && it->second;
}

KernelConfig KernelSelector::select(const GemmShape& s, Activation act, std::string* reason) const {
    if (cache_) {
        if (const CacheEntry* e = cache_->lookup(adapter_, version_, s, act, true)) {
            KernelConfig c;
            if (parse_kernel(e->config, c)) {
                const bool exact = e->shape.m == s.m && e->shape.n == s.n && e->shape.k == s.k;
                if (reason) *reason = std::string(exact ? "tuning cache (exact shape" : "tuning cache (nearest shape ") +
                                      (exact ? "" : std::to_string(e->shape.m) + "x" + std::to_string(e->shape.n) + "x" + std::to_string(e->shape.k)) +
                                      ", " + e->source + ", " + std::to_string(e->gflops) + " GFLOP/s)";
                return c;
            }
        }
    }
    // Heuristic over validated built-ins. Small problems cannot fill 64x64 tiles on 16 SMs.
    const bool small = uint64_t(s.m) * s.n < 128ull * 128ull || s.m < 32 || s.n < 32;
    const std::vector<std::string> order = small ? std::vector<std::string>{"F2", "F3", "F1", "F7", "F6", "F5", "F4", "F0"}
                                                 : std::vector<std::string>{act != Activation::None ? "F8" : "F7", "F7", "F6", "F5", "F4", "F3", "F2", "F1", "F0"};
    for (auto& id : order) {
        KernelConfig c;
        find_builtin(id, c);
        if (is_validated(c.id) || is_validated(c.canonical())) {
            if (reason) *reason = "heuristic (" + std::string(small ? "small" : "large") + " shape, no cache entry for this adapter/driver/kernel version)";
            return c;
        }
    }
    throw KernelUnavailable("F9: no validated kernel available for this device");
}

}  // namespace bc
