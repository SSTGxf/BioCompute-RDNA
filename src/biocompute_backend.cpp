// biocompute_backend: unified multi-backend compute tool (BioCompute DX11 "Project Fermi" v0.1).
//
//   list        adapters of every backend, capabilities and selection ranking
//   validate    CPU-reference numerical validation of F0-F8 (+ F9 selection) on many shapes
//   gemm        one GEMM with one kernel, timed
//   bench       benchmark suite (quick | standard | fermi): GPU and end-to-end time, GFLOP/s,
//               percent of peak, transfers, numerical error, peak memory, winning kernel
//   tune        native correctness-gated kernel search writing the tuning cache (Catalyst format)
//   candidate   evaluate one kernel configuration on one shape (used by tools/catalyst_dx11.py)
//   stress      sustained run with periodic validation and device-loss recovery
//   memtest     memory engine tests: budget, reuse, failure recovery, offload, chunked GEMM
//
// Results are printed as "BCJSON {...}" lines (machine readable) and written as JSON/CSV/
// Markdown with --out. Software adapters are only used with --allow-software and every result
// carries validation_class = physical-hardware | software | cpu-reference.
#include "backend/json.hpp"
#include "backend/kernels.hpp"
#include "backend/memory.hpp"
#include "backend/ops.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <thread>

using namespace bc;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string cmd;
    BackendRequest req;
    std::string kernels = "all", shapes, suite = "quick", out, tuningCache, level = "quick", kernel = "F7";
    std::string peakSource;
    double peak = 0, minGain = 0.03, maxRelMad = 0.08, minutes = 30, validateEvery = 60;
    uint32_t warmup = 3, repeats = 10;
    double maxCaseSeconds = 20;
    bool json = false, summaryOnly = false, bias = false, unfused = false, requireHardware = false, fusedCompare = true;
    Activation act = Activation::None;
    DispatchPolicy policy;
    uint64_t seed = 1234;
};

[[noreturn]] void usage(const std::string& msg = "") {
    if (!msg.empty()) std::cerr << "error: " << msg << "\n\n";
    std::cerr <<
        "usage: biocompute_backend <list|validate|gemm|bench|tune|candidate|space|compile|stress|memtest> [options]\n"
        "  --backend auto|dx11|vulkan|cpu   --adapter auto|<index>|<name>|vendor:10de|device:1081|warp\n"
        "  --allow-software                 permit WARP/lavapipe (CI only; never hardware evidence)\n"
        "  --require-hardware               fail unless the selected adapter is a physical GPU\n"
        "  --budget-mib N (default 1024)    --cache-dir DIR  --spirv-dir DIR  --tuning-cache FILE\n"
        "  --kernels all|F0,F7,...          --shapes MxNxK,... --suite quick|standard|fermi\n"
        "  --kernel ID|auto                 --shape MxNxK  --act none|relu|gelu  --bias  --unfused\n"
        "  --warmup N --repeats N --max-case-seconds S  --max-gflop-per-dispatch G\n"
        "  --peak-gflops X [--peak-source TEXT]  --out DIR  --json\n"
        "  --summary-only                   compact stdout (Trinity jobs keep 24 KB of stdout)\n"
        "  space: --level quick|standard|exhaustive   (Catalyst search space for this device)\n"
        "  tune: --level quick|standard|exhaustive --min-gain 0.03 --max-rel-mad 0.08\n"
        "  stress: --minutes 30 --validate-every 60\n";
    std::exit(2);
}

bool parse_shape(const std::string& s, GemmShape& g) {
    unsigned m, n, k;
    if (std::sscanf(s.c_str(), "%ux%ux%u", &m, &n, &k) != 3 || !m || !n || !k) return false;
    g = {m, n, k};
    return true;
}
std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, d)) if (!t.empty()) v.push_back(t);
    return v;
}
std::string shape_str(const GemmShape& s) { return std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k); }

Options parse(int argc, char** argv) {
    if (argc < 2) usage();
    Options o;
    o.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value for " + a); return argv[++i]; };
        if (a == "--backend") o.req.backend = next();
        else if (a == "--adapter") o.req.adapter = next();
        else if (a == "--allow-software") o.req.allow_software = true;
        else if (a == "--require-hardware") o.requireHardware = true;
        else if (a == "--budget-mib") o.req.budget_bytes = std::stoull(next()) << 20;
        else if (a == "--cache-dir") o.req.cache_dir = next();
        else if (a == "--spirv-dir") o.req.spirv_dir = next();
        else if (a == "--tuning-cache") o.tuningCache = next();
        else if (a == "--kernels") o.kernels = next();
        else if (a == "--kernel") o.kernel = next();
        else if (a == "--shapes" || a == "--shape") o.shapes = next();
        else if (a == "--suite") o.suite = next();
        else if (a == "--level") o.level = next();
        else if (a == "--act") { std::string v = next(); o.act = v == "relu" ? Activation::Relu : v == "gelu" ? Activation::Gelu : Activation::None; }
        else if (a == "--bias") o.bias = true;
        else if (a == "--unfused") o.unfused = true;
        else if (a == "--no-fused-compare") o.fusedCompare = false;
        else if (a == "--warmup") o.warmup = uint32_t(std::stoul(next()));
        else if (a == "--repeats") o.repeats = std::max(1u, uint32_t(std::stoul(next())));
        else if (a == "--max-case-seconds") o.maxCaseSeconds = std::stod(next());
        else if (a == "--max-gflop-per-dispatch") o.policy.max_gflop_per_dispatch = std::stod(next());
        else if (a == "--peak-gflops") o.peak = std::stod(next());
        else if (a == "--peak-source") o.peakSource = next();
        else if (a == "--min-gain") o.minGain = std::stod(next());
        else if (a == "--max-rel-mad") o.maxRelMad = std::stod(next());
        else if (a == "--minutes") o.minutes = std::stod(next());
        else if (a == "--validate-every") o.validateEvery = std::stod(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--out") o.out = next();
        else if (a == "--json") o.json = true;
        else if (a == "--summary-only") o.summaryOnly = true;
        else usage("unknown option " + a);
    }
    return o;
}

std::string now_iso() {
    std::time_t t = std::time(nullptr);
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return b;
}
std::string hex4(uint32_t v) { char b[12]; std::snprintf(b, sizeof b, "0x%04x", v); return b; }

std::string validation_class(const AdapterInfo& a) {
    if (a.backend == BackendKind::Cpu) return "cpu-reference";
    return a.software ? "software" : "physical-hardware";
}

// Nominal FP32 peak where it is known; always labelled with its source.
double nominal_peak(const AdapterInfo& a, std::string& source) {
    if (a.vendor_id == 0x10de && a.device_id == 0x1086) {  // GTX 570 (GF110), reference 732/1464 MHz
        source = "nominal reference GTX 570: 480 cores x 2 FLOP x 1464 MHz shader clock (factory-overclocked cards are higher; pass --peak-gflops)";
        return 480 * 2 * 1.464;
    }
    if (a.vendor_id == 0x10de && a.device_id == 0x1080) {  // GTX 580
        source = "nominal reference GTX 580: 512 x 2 x 1544 MHz";
        return 512 * 2 * 1.544;
    }
    if (a.vendor_id == 0x1002 && a.device_id == 0x731f) {
        source = "nominal RX 5700 XT boost: 2560 x 2 x 1905 MHz";
        return 2560 * 2 * 1.905;
    }
    source = "unknown (pass --peak-gflops)";
    return 0;
}

void write_adapter(Json& j, const AdapterInfo& a) {
    j.begin_object()
        .kv("backend", to_string(a.backend)).kv("index", a.index).kv("name", a.name)
        .kv("vendor_id", hex4(a.vendor_id)).kv("device_id", hex4(a.device_id)).kv("subsys_id", hex4(a.subsys_id))
        .kv("revision", a.revision).kv("driver_version", a.driver_version).kv("luid", a.luid)
        .kv("dedicated_vram_bytes", a.dedicated_vram).kv("shared_memory_bytes", a.shared_memory)
        .kv("software", a.software).kv("integrated", a.integrated).kv("api", a.api)
        .end_object();
}
void write_caps(Json& j, const Capabilities& c) {
    j.begin_object()
        .kv("max_threads_per_group", c.max_threads_per_group).kv("max_shared_bytes", c.max_shared_bytes)
        .kv("max_buffer_bytes", c.max_buffer_bytes).kv("gpu_timestamps", c.gpu_timestamps)
        .kv("async_readback", c.async_readback).kv("runtime_kernel_compile", c.runtime_kernel_compile)
        .kv("shader_target", c.shader_target).end_object();
}
void write_memory(Json& j, const MemoryStats& m) {
    j.begin_object().kv("budget_bytes", m.budget).kv("in_use_bytes", m.in_use).kv("cached_bytes", m.cached)
        .kv("peak_in_use_bytes", m.peak_in_use).kv("peak_total_bytes", m.peak_total).kv("requests", m.requests)
        .kv("reuses", m.reuses).kv("raw_allocations", m.raw_allocations).kv("raw_frees", m.raw_frees)
        .kv("failures", m.failures).kv("evictions", m.evictions);
    if (m.os_budget) j.kv("os_budget_bytes", m.os_budget).kv("os_process_usage_bytes", m.os_usage);
    else j.key("os_budget_bytes").null();
    j.key("by_tag").begin_object();
    for (auto& [k, v] : m.by_tag) j.kv(k, v);
    j.end_object().end_object();
}

void emit(const std::string& line) {
    std::cout << "BCJSON " << line << std::endl;
}

std::unique_ptr<ComputeBackend> open_backend(const Options& o, std::string& log) {
    auto be = create_backend(o.req, &log);
    std::cerr << log;
    if (o.requireHardware && be->adapter().software)
        throw std::runtime_error("--require-hardware: selected adapter '" + be->adapter().name + "' is software");
    return be;
}

std::vector<KernelConfig> kernel_list(const std::string& spec) {
    std::vector<KernelConfig> v;
    if (spec == "all") return builtin_kernels();
    for (auto& id : split(spec, ',')) {
        KernelConfig k;
        if (!parse_kernel(id, k)) usage("unknown kernel " + id);
        v.push_back(k);
    }
    return v;
}

std::vector<GemmShape> suite_shapes(const std::string& suite) {
    std::vector<std::string> s;
    if (suite == "smoke") s = {"64x64x64", "33x65x31", "128x96x80"};
    else if (suite == "quick") s = {"128x128x128", "256x256x256", "512x512x512", "1024x1024x1024", "333x777x555", "1000x1000x1000"};
    else if (suite == "standard" || suite == "fermi")
        s = {"128x128x128", "256x256x256", "512x512x512", "768x768x768", "1024x1024x1024", "1536x1536x1536", "2048x2048x2048",
             "3072x3072x3072", "4096x4096x4096",
             // rectangular
             "2048x512x1024", "512x2048x1024", "4096x256x1024", "256x4096x1024", "1024x1024x4096", "4096x1024x256",
             // irregular / non-aligned
             "1000x1000x1000", "1023x1025x1027", "2047x2049x2051", "3000x2000x1000", "127x4093x509", "4095x129x3071",
             // BioLLM Sinclair projections (context 128 x batch 8 tokens)
             "1024x640x640", "1024x1920x640", "1024x2560x640", "1024x640x2560"};
    else usage("unknown suite " + suite);
    std::vector<GemmShape> out;
    for (auto& x : s) { GemmShape g; parse_shape(x, g); out.push_back(g); }
    return out;
}

std::vector<GemmShape> shapes_or(const Options& o, const std::vector<std::string>& dflt) {
    std::vector<GemmShape> out;
    for (auto& x : o.shapes.empty() ? dflt : split(o.shapes, ',')) {
        GemmShape g;
        if (!parse_shape(x, g)) usage("bad shape " + x);
        out.push_back(g);
    }
    return out;
}

// ---- one measured case ------------------------------------------------------------------

struct CaseResult {
    GemmShape shape;
    std::string kernel, config, status = "ok", note, workload = "gemm";
    ValidationResult val;
    Summary gpu, wall, e2e;
    double upload_ms = NAN, download_ms = NAN, gflops = NAN, gflops_p90 = NAN, pct_peak = NAN, transfer_overhead_ms = NAN;
    uint64_t peak_mem = 0;
    uint32_t repeats = 0, disjoint_discarded = 0, dispatches = 0, host_event_samples = 0;
    double raw_timestamp_ms_median = NAN;
    std::string timing_source = "gpu-timestamp";
};

struct Buffers {
    ComputeBackend& be;
    BufferHandle a, b, bias, c;
    explicit Buffers(ComputeBackend& e) : be(e) {}
    ~Buffers() { for (auto h : {a, b, bias, c}) if (h) try { be.release(h); } catch (...) {} }
};

CaseResult run_case(ComputeBackend& be, const KernelConfig& cfg, const HostMatrices& in, Activation act, bool fused,
                    const Options& o, double peak, bool measure_e2e) {
    CaseResult r;
    const GemmShape s = in.shape;
    r.shape = s;
    r.kernel = cfg.id;
    r.config = cfg.canonical();
    const bool bias = !in.bias.empty();
    if (bias || act != Activation::None) r.workload = std::string("gemm+") + (bias ? "bias+" : "") + to_string(act) + (fused ? " (fused)" : " (separate pass)");
    try {
        be.prepare_kernel(cfg);
    } catch (const KernelUnavailable& e) {
        r.status = "unavailable"; r.note = e.what(); return r;
    }
    Buffers buf(be);
    const uint64_t ab = uint64_t(s.m) * s.k * 4, bb = uint64_t(s.k) * s.n * 4, cb = uint64_t(s.m) * s.n * 4;
    try {
        buf.a = be.create_buffer(ab, "gemm.A");
        buf.b = be.create_buffer(bb, "gemm.B");
        buf.c = be.create_buffer(cb, "gemm.C");
        if (bias) buf.bias = be.create_buffer(uint64_t(s.n) * 4, "gemm.bias");
    } catch (const OutOfBudget& e) {
        r.status = "out-of-budget"; r.note = e.what(); return r;
    }
    auto t0 = Clock::now();
    be.upload(buf.a, in.a.data(), ab);
    be.upload(buf.b, in.b.data(), bb);
    if (bias) be.upload(buf.bias, in.bias.data(), uint64_t(s.n) * 4);
    be.synchronize();
    r.upload_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    GemmArgs g;
    g.a = buf.a; g.b = buf.b; g.c = buf.c; g.bias = buf.bias; g.has_bias = bias; g.act = act; g.shape = s; g.fused_epilogue = fused;
    // Poison C so a kernel that writes nothing cannot pass with a reused pool buffer's old result.
    {
        std::vector<float> poison(size_t(s.m) * s.n, std::numeric_limits<float>::quiet_NaN());
        be.upload(buf.c, poison.data(), cb);
    }
    // Correctness gate before any timing: a kernel that fails is not eligible for selection.
    DispatchTiming first = be.gemm(g, cfg, o.policy);
    r.dispatches = first.dispatches;
    std::vector<float> c(size_t(s.m) * s.n);
    t0 = Clock::now();
    be.download(buf.c, c.data(), cb);
    r.download_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    r.val = validate_gemm(in, c, act);
    if (!r.val.passed) { r.status = "invalid"; r.note = r.val.detail; return r; }
    // Repeats bounded by a per-case time budget so slow kernels on 4096^3 stay practical.
    double est = std::isfinite(first.gpu_ms) ? first.gpu_ms : 1.0;
    uint32_t reps = o.repeats;
    const double budgetMs = o.maxCaseSeconds * 1000.0;
    if (est * (o.warmup + o.repeats) > budgetMs) {
        const int64_t fit = int64_t(budgetMs / std::max(est, 1e-3)) - int64_t(o.warmup);
        reps = uint32_t(std::clamp<int64_t>(fit, 3, int64_t(o.repeats)));
    }
    const uint32_t warm = est * o.warmup > budgetMs / 2 ? 1 : o.warmup;
    for (uint32_t i = 0; i < warm; ++i) be.gemm(g, cfg, o.policy);
    std::vector<double> gpu, wall, rawTs;
    for (uint32_t i = 0; i < reps; ++i) {
        auto w0 = Clock::now();
        DispatchTiming t = be.gemm(g, cfg, o.policy);
        wall.push_back(std::chrono::duration<double, std::milli>(Clock::now() - w0).count());
        if (t.disjoint) { ++r.disjoint_discarded; continue; }
        if (std::string(t.source) == "host-event") ++r.host_event_samples;
        if (std::isfinite(t.raw_timestamp_ms)) rawTs.push_back(t.raw_timestamp_ms);
        gpu.push_back(t.gpu_ms);
    }
    if (!rawTs.empty()) r.raw_timestamp_ms_median = summarize(rawTs).median;
    if (r.host_event_samples) {
        r.timing_source = r.host_event_samples == gpu.size() ? "host-event" : "mixed";
        r.note = "GPU timestamps implausible on this driver for " + std::to_string(r.host_event_samples) + "/" + std::to_string(gpu.size()) +
                 " samples; time from host event-query sync (upper bound, includes submission latency)";
    }
    // Re-check the output of the last timed call: an intermittent race or a fault under sustained
    // load must not hide behind a correct first run.
    be.download(buf.c, c.data(), cb);
    ValidationResult again = validate_gemm(in, c, act);
    if (!again.passed) { r.status = "unstable"; r.note = "first run correct, last timed run wrong: " + again.detail; r.val = again; return r; }
    r.repeats = reps;
    r.gpu = summarize(gpu);
    r.wall = summarize(wall);
    const double flops = gemm_flops(s);
    const double ref = r.gpu.n ? r.gpu.median : r.wall.median;
    if (!r.gpu.n) r.note = "no valid GPU timestamps; GFLOP/s from host wall time";
    r.gflops = flops / (ref * 1e6);
    // Physical sanity: never report or cache more than the device can do.
    if (!std::isfinite(r.gflops) || r.gflops > 200000.0 || (peak > 0 && r.gflops > peak * 1.15)) {
        r.status = "timing-invalid";
        r.note = "measured " + std::to_string(r.gflops) + " GFLOP/s exceeds " + (peak > 0 ? "the stated peak" : "any plausible device") +
                 " (median " + std::to_string(ref) + " ms); timing rejected. " + r.note;
        return r;
    }
    r.gflops_p90 = r.gpu.n ? flops / (r.gpu.p10 * 1e6) : NAN;  // 90th percentile throughput = 10th percentile time
    if (peak > 0) r.pct_peak = 100.0 * r.gflops / peak;
    if (measure_e2e) {
        std::vector<double> e2e;
        const uint32_t n = std::max<uint32_t>(3, std::min<uint32_t>(reps, 5));
        for (uint32_t i = 0; i < n; ++i) {
            auto e0 = Clock::now();
            be.upload(buf.a, in.a.data(), ab);
            be.upload(buf.b, in.b.data(), bb);
            DispatchPolicy np = o.policy;
            np.timestamps = false;
            be.gemm(g, cfg, np);
            be.download(buf.c, c.data(), cb);
            e2e.push_back(std::chrono::duration<double, std::milli>(Clock::now() - e0).count());
        }
        r.e2e = summarize(e2e);
        r.transfer_overhead_ms = r.e2e.median - ref;
    }
    r.peak_mem = be.memory_stats().peak_in_use;
    return r;
}

void write_case(Json& j, const CaseResult& r) {
    j.begin_object().kv("m", r.shape.m).kv("n", r.shape.n).kv("k", r.shape.k).kv("kernel", r.kernel).kv("config", r.config)
        .kv("workload", r.workload).kv("status", r.status).kv("note", r.note)
        .kv("validation_passed", r.val.passed).kv("validation_sampled", r.val.sampled).kv("checked_elements", r.val.checked)
        .kv("max_abs_err", r.val.max_abs_err).kv("max_rel_err", r.val.max_rel_err).kv("worst_tolerance_ratio", r.val.worst_tolerance_ratio)
        .kv("repeats", r.repeats).kv("disjoint_discarded", r.disjoint_discarded).kv("dispatches_per_call", r.dispatches)
        .kv("gpu_ms_median", r.gpu.n ? r.gpu.median : NAN).kv("gpu_ms_p10", r.gpu.n ? r.gpu.p10 : NAN)
        .kv("gpu_ms_p90", r.gpu.n ? r.gpu.p90 : NAN).kv("gpu_ms_p95", r.gpu.n ? r.gpu.p95 : NAN)
        .kv("gpu_ms_min", r.gpu.n ? r.gpu.min : NAN).kv("gpu_ms_mad", r.gpu.n ? r.gpu.mad : NAN)
        .kv("wall_ms_median", r.wall.n ? r.wall.median : NAN)
        .kv("end_to_end_ms_median", r.e2e.n ? r.e2e.median : NAN).kv("end_to_end_ms_p90", r.e2e.n ? r.e2e.p90 : NAN)
        .kv("upload_ms", r.upload_ms).kv("download_ms", r.download_ms).kv("transfer_overhead_ms", r.transfer_overhead_ms)
        .kv("timing_source", r.timing_source).kv("host_event_samples", r.host_event_samples)
        .kv("raw_timestamp_ms_median", r.raw_timestamp_ms_median).kv("gflops", r.gflops).kv("gflops_p90", r.gflops_p90).kv("percent_of_peak", r.pct_peak).kv("peak_memory_bytes", r.peak_mem)
        .end_object();
}

void header(Json& j, ComputeBackend& be, const Options& o, const std::string& log, double peak, const std::string& peakSource) {
    j.kv("tool", "biocompute_backend").kv("version", "dx11-fermi-v0.1").kv("command", o.cmd).kv("timestamp", now_iso())
        .kv("validation_class", validation_class(be.adapter())).kv("kernel_version", be.kernel_version())
        .kv("selection_log", log).kv("peak_gflops", peak).kv("peak_source", peakSource);
    j.key("adapter"); write_adapter(j, be.adapter());
    j.key("capabilities"); write_caps(j, be.capabilities());
    j.key("methodology").begin_object().kv("warmup", o.warmup).kv("repeats_max", o.repeats).kv("max_case_seconds", o.maxCaseSeconds)
        .kv("max_gflop_per_dispatch", o.policy.max_gflop_per_dispatch).kv("gflops_definition", "2*M*N*K / median GPU time (epilogue FLOPs not counted)")
        .kv("timing", "GPU timestamp queries bracketing all dispatches of one call; disjoint samples discarded")
        .kv("end_to_end", "host wall time: upload A and B, GEMM, download C")
        .kv("validation", "double-precision CPU reference; full for M*N*K <= 2^31, else every column of >= 96 rows incl. tile boundaries")
        .kv("note", "isolated GEMM utilisation; not full-model training MFU").end_object();
}

void save_outputs(const Options& o, const std::string& name, const std::string& json, const std::vector<CaseResult>& rows, const std::string& md) {
    if (o.out.empty()) return;
    fs::create_directories(o.out);
    { std::ofstream f(fs::path(o.out) / (name + ".json")); f << json << "\n"; }
    if (!rows.empty()) {
        std::ofstream f(fs::path(o.out) / (name + ".csv"));
        f << "m,n,k,kernel,config,workload,status,gpu_ms_median,gpu_ms_p10,gpu_ms_p90,gpu_ms_p95,gflops,gflops_p90,percent_of_peak,"
             "end_to_end_ms_median,upload_ms,download_ms,transfer_overhead_ms,max_abs_err,max_rel_err,validation_sampled,repeats,"
             "disjoint_discarded,peak_memory_bytes,note\n";
        auto num = [](double v) { if (!std::isfinite(v)) return std::string(); char b[32]; std::snprintf(b, sizeof b, "%.6g", v); return std::string(b); };
        for (auto& r : rows) {
            std::string note = r.note;
            std::replace(note.begin(), note.end(), ',', ';');
            std::replace(note.begin(), note.end(), '\n', ' ');
            f << r.shape.m << ',' << r.shape.n << ',' << r.shape.k << ',' << r.kernel << ',' << r.config << ',' << r.workload << ',' << r.status << ','
              << num(r.gpu.n ? r.gpu.median : NAN) << ',' << num(r.gpu.n ? r.gpu.p10 : NAN) << ',' << num(r.gpu.n ? r.gpu.p90 : NAN) << ','
              << num(r.gpu.n ? r.gpu.p95 : NAN) << ',' << num(r.gflops) << ',' << num(r.gflops_p90) << ',' << num(r.pct_peak) << ','
              << num(r.e2e.n ? r.e2e.median : NAN) << ',' << num(r.upload_ms) << ',' << num(r.download_ms) << ',' << num(r.transfer_overhead_ms) << ','
              << num(r.val.max_abs_err) << ',' << num(r.val.max_rel_err) << ',' << (r.val.sampled ? 1 : 0) << ',' << r.repeats << ','
              << r.disjoint_discarded << ',' << r.peak_mem << ',' << note << "\n";
        }
    }
    if (!md.empty()) { std::ofstream f(fs::path(o.out) / (name + ".md")); f << md; }
}

// Compact rows for --summary-only: [m,n,k,kernel,status,gflops,gpu_ms_median,gpu_ms_p90,e2e_ms,max_rel_err]
std::string compact(const std::string& cmd, ComputeBackend& be, const std::vector<CaseResult>& rows, const std::string& extraKey,
                    const std::string& extraJson, int failures) {
    Json j;
    j.begin_object().kv("tool", "biocompute_backend").kv("command", cmd).kv("summary_only", true).kv("timestamp", now_iso())
        .kv("validation_class", validation_class(be.adapter())).kv("kernel_version", be.kernel_version())
        .kv("adapter", be.adapter().name).kv("vendor_id", hex4(be.adapter().vendor_id)).kv("device_id", hex4(be.adapter().device_id))
        .kv("driver_version", be.adapter().driver_version).kv("backend", to_string(be.adapter().backend))
        .kv("dedicated_vram_bytes", be.adapter().dedicated_vram).kv("failures", failures)
        .kv("columns", "m,n,k,kernel,status,gflops,gpu_ms_median,gpu_ms_p90,end_to_end_ms,max_rel_err");
    j.key("rows").begin_array();
    for (auto& r : rows) {
        j.begin_array().value(r.shape.m).value(r.shape.n).value(r.shape.k).value(r.kernel).value(r.status)
            .value(std::round(r.gflops * 100) / 100).value(r.gpu.n ? r.gpu.median : NAN).value(r.gpu.n ? r.gpu.p90 : NAN)
            .value(r.e2e.n ? r.e2e.median : NAN).value(r.val.max_rel_err).end_array();
    }
    j.end_array();
    j.key("memory_peak_in_use_bytes").value(be.memory_stats().peak_in_use);
    if (!extraKey.empty()) { j.key(extraKey).value(std::string("@@EXTRA@@")); }
    j.end_object();
    std::string out = j.str();
    if (!extraKey.empty()) { const std::string ph = "\"@@EXTRA@@\""; out.replace(out.find(ph), ph.size(), extraJson); }
    return out;
}

// ---- commands ----------------------------------------------------------------------------

int cmd_list(const Options& o) {
    std::vector<std::string> errors;
    auto all = enumerate_adapters(&errors);
    auto ranked = rank_adapters(all, o.req.allow_software);
    Json j;
    j.begin_object().kv("tool", "biocompute_backend").kv("command", "list").kv("timestamp", now_iso());
    j.key("adapters").begin_array();
    for (auto& a : all) write_adapter(j, a);
    j.end_array().key("auto_ranking").begin_array();
    for (auto& a : ranked) j.value(std::string(to_string(a.backend)) + ":" + std::to_string(a.index) + ":" + a.name);
    j.end_array().key("notes").begin_array();
    for (auto& e : errors) j.value(e);
    j.end_array().kv("kernel_version", hlsl_kernel_version());
    j.key("operator_support").begin_array();
    for (auto& op : operator_support())
        j.begin_object().kv("op", op.name).kv("status", op.status == OpStatus::Implemented ? "implemented" : "not implemented (planned)")
            .kv("note", op.note).end_object();
    j.end_array().end_object();
    if (o.json) { std::cout << j.str() << "\n"; return 0; }
    for (auto& a : all)
        std::printf("%-6s [%u] %-48s vendor=%04x device=%04x vram=%llu MiB driver=%s%s%s\n", to_string(a.backend), a.index, a.name.c_str(),
                    a.vendor_id, a.device_id, static_cast<unsigned long long>(a.dedicated_vram >> 20), a.driver_version.c_str(),
                    a.software ? " SOFTWARE" : "", a.integrated ? " integrated" : "");
    for (auto& e : errors) std::printf("note: %s\n", e.c_str());
    std::printf("operators:");
    for (auto& op : operator_support()) std::printf(" %s%s", op.name, op.status == OpStatus::Implemented ? "" : "(planned)");
    std::printf("\n");
    std::printf("auto selection order (hardware only%s):\n", o.req.allow_software ? " + software allowed" : "");
    for (auto& a : ranked) std::printf("  %s[%u] %s\n", to_string(a.backend), a.index, a.name.c_str());
    if (o.req.backend != "auto" || o.req.adapter != "auto") {
        std::string log;
        auto be = open_backend(o, log);
        Json c;
        c.begin_object(); c.key("adapter"); write_adapter(c, be->adapter()); c.key("capabilities"); write_caps(c, be->capabilities());
        c.key("memory"); write_memory(c, be->memory_stats()); c.end_object();
        emit(c.str());
    }
    return 0;
}

int cmd_validate(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    auto shapes = shapes_or(o, {"1x1x1", "15x17x19", "33x65x31", "64x64x64", "3x257x5", "127x129x131", "256x192x320", "513x257x129", "130x66x260"});
    auto ks = kernel_list(o.kernels);
    Json j;
    j.begin_object();
    header(j, *be, o, log, 0, "");
    j.key("results").begin_array();
    int failures = 0, cases = 0;
    std::vector<CaseResult> rows;
    KernelSelector sel(be->adapter(), be->kernel_version());
    std::map<std::string, bool> kernelOk;  // eligible for F9 only if valid on every shape
    Options quick = o;
    quick.warmup = 0; quick.repeats = 1;
    for (auto& s : shapes) {
        const bool epilogue = (cases % 2) == 1;  // alternate plain and bias+GELU workloads
        HostMatrices in = make_inputs(s, o.seed + s.m * 131 + s.n * 7 + s.k, epilogue);
        for (auto& k : ks) {
            const Activation act = epilogue ? Activation::Gelu : Activation::None;
            CaseResult r;
            try {
                r = run_case(*be, k, in, act, true, quick, 0, false);
            } catch (const DeviceLost& e) {
                r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "device-lost"; r.note = e.what();
                std::string why;
                const bool ok = be->recover(why);
                r.note += std::string(ok ? "; recovered: " : "; recovery FAILED: ") + why;
            }
            if (r.status != "unavailable") kernelOk[k.id] = kernelOk.count(k.id) ? kernelOk[k.id] && r.status == "ok" : r.status == "ok";
            if (r.status != "ok" && r.status != "unavailable") ++failures;
            write_case(j, r);
            if (!o.summaryOnly)
                std::printf("%-16s %-4s %-12s %s max_rel=%.2e%s\n", shape_str(s).c_str(), k.id.c_str(), r.status.c_str(),
                            r.workload.c_str(), r.val.max_rel_err, r.note.empty() ? "" : ("  " + r.note).c_str());
            rows.push_back(r);
        }
        ++cases;
    }
    // Row-chunked dispatch path (gRowBase) for every kernel: a tiny per-dispatch limit forces
    // dozens of chunks on a non-aligned shape.
    {
        Options chunked = quick;
        chunked.policy.max_gflop_per_dispatch = 0.0005;
        GemmShape s{257, 131, 67};
        HostMatrices in = make_inputs(s, o.seed + 4242, true);
        for (auto& k : ks) {
            CaseResult r;
            try { r = run_case(*be, k, in, Activation::Relu, true, chunked, 0, false); }
            catch (const std::exception& e) { r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "error"; r.note = e.what(); }
            r.workload += " [chunked dispatch]";
            if (r.status == "ok" && r.dispatches < 2 && be->adapter().backend != BackendKind::Cpu) { r.status = "invalid"; r.note = "chunking not exercised"; }
            if (r.status != "unavailable") kernelOk[k.id] = kernelOk.count(k.id) ? kernelOk[k.id] && r.status == "ok" : r.status == "ok";
            if (r.status != "ok" && r.status != "unavailable") ++failures;
            write_case(j, r);
            rows.push_back(r);
            if (!o.summaryOnly)
                std::printf("%-16s %-4s %-12s %s (%u dispatches)%s\n", shape_str(s).c_str(), k.id.c_str(), r.status.c_str(), r.workload.c_str(),
                            r.dispatches, r.note.empty() ? "" : ("  " + r.note).c_str());
        }
    }
    j.end_array();
    for (auto& [id, ok] : kernelOk) sel.mark_validated(id, ok);
    // F9: the automatic choice is itself validated on a fresh shape.
    try {
        GemmShape s{197, 263, 149};
        std::string why;
        KernelConfig pick = sel.select(s, Activation::Relu, &why);
        pick.id = "F9:" + pick.id;
        HostMatrices in = make_inputs(s, o.seed + 99, true);
        CaseResult r = run_case(*be, pick, in, Activation::Relu, true, quick, 0, false);
        r.note = "selected " + pick.canonical() + " by " + why;
        if (r.status != "ok") ++failures;
        j.key("f9"); write_case(j, r);
        rows.push_back(r);
        std::printf("%-16s %-4s %-12s %s\n", shape_str(s).c_str(), "F9", r.status.c_str(), r.note.c_str());
    } catch (const std::exception& e) {
        ++failures;
        j.kv("f9_error", e.what());
    }
    j.kv("failures", failures).kv("passed", failures == 0).end_object();
    emit(o.summaryOnly ? compact("validate", *be, rows, "", "", failures) : j.str());
    save_outputs(o, "validation", j.str(), rows, "");
    std::printf("%s: %d failing case(s) on %s (%s)\n", failures ? "FAILED" : "PASSED", failures, be->adapter().name.c_str(),
                validation_class(be->adapter()).c_str());
    return failures ? 1 : 0;
}

std::string md_table(const std::vector<CaseResult>& rows, const std::string& title, const AdapterInfo& a, const std::string& cls,
                     double peak, const std::string& peakSource) {
    std::ostringstream m;
    m << "# " << title << "\n\nAdapter: " << a.name << " (" << to_string(a.backend) << ", driver " << a.driver_version
      << ")  \nValidation class: **" << cls << "**  \nPeak used for %: " << (peak > 0 ? std::to_string(int(peak)) + " GFLOP/s, " + peakSource : "none")
      << "\n\nGFLOP/s = 2MNK / median GPU time. Isolated GEMM utilisation, not training MFU.\n\n"
      << "| Shape | Kernel | Workload | Status | GPU ms (median) | p90 ms | GFLOP/s | % peak | End-to-end ms | Max rel err |\n"
      << "|---|---|---|---|---:|---:|---:|---:|---:|---:|\n";
    char b[512];
    for (auto& r : rows) {
        std::snprintf(b, sizeof b, "| %s | %s | %s | %s | %.3f | %.3f | %.1f | %s | %.3f | %.1e |\n", shape_str(r.shape).c_str(), r.kernel.c_str(),
                      r.workload.c_str(), r.status.c_str(), r.gpu.n ? r.gpu.median : NAN, r.gpu.n ? r.gpu.p90 : NAN, r.gflops,
                      std::isfinite(r.pct_peak) ? (std::to_string(int(r.pct_peak * 10) / 10.0).substr(0, 5)).c_str() : "-",
                      r.e2e.n ? r.e2e.median : NAN, r.val.max_rel_err);
        m << b;
    }
    return m.str();
}

int cmd_bench(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    std::string peakSource = o.peakSource;
    double peak = o.peak;
    if (peak <= 0) peak = nominal_peak(be->adapter(), peakSource);
    else if (peakSource.empty()) peakSource = "user-specified";
    auto shapes = o.shapes.empty() ? suite_shapes(o.suite) : shapes_or(o, {});
    auto ks = kernel_list(o.kernels);
    TuningCache cache;
    if (!o.tuningCache.empty()) cache.load(o.tuningCache);
    Json j;
    j.begin_object();
    header(j, *be, o, log, peak, peakSource);
    j.kv("suite", o.suite).key("results").begin_array();
    std::vector<CaseResult> rows;
    Json winners;
    winners.begin_array();
    int invalid = 0, lost = 0;
    for (auto& s : shapes) {
        HostMatrices in = make_inputs(s, o.seed + s.m + s.n * 3 + s.k * 7, false);
        KernelSelector sel(be->adapter(), be->kernel_version());
        if (!o.tuningCache.empty()) sel.set_cache(&cache);
        CaseResult best;
        auto run = [&](const KernelConfig& k, const HostMatrices& hin, Activation act, bool fused) -> CaseResult {
            CaseResult r;
            try {
                r = run_case(*be, k, hin, act, fused, o, peak, true);
            } catch (const DeviceLost& e) {
                ++lost;
                r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "device-lost"; r.note = e.what();
                std::string why;
                r.note += be->recover(why) ? "; recovered: " + why : "; recovery failed: " + why;
            } catch (const std::exception& e) {
                r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "error"; r.note = e.what();
            }
            if (r.status == "invalid") ++invalid;
            write_case(j, r);
            rows.push_back(r);
            if (o.summaryOnly) return r;
            emit(Json().begin_object().kv("progress", "case").kv("shape", shape_str(s)).kv("kernel", r.kernel).kv("status", r.status)
                     .kv("gflops", r.gflops).kv("gpu_ms", r.gpu.n ? r.gpu.median : NAN).end_object().str());
            std::printf("%-16s %-5s %-10s %9.2f GFLOP/s  gpu %9.3f ms  e2e %9.3f ms  rel %.1e %s\n", shape_str(s).c_str(), r.kernel.c_str(),
                        r.status.c_str(), r.gflops, r.gpu.n ? r.gpu.median : NAN, r.e2e.n ? r.e2e.median : NAN, r.val.max_rel_err, r.workload.c_str());
            std::fflush(stdout);
            return r;
        };
        for (auto& k : ks) {
            if (k.id == "F8") continue;  // measured below on its own workload
            CaseResult r = run(k, in, Activation::None, true);
            if (r.status == "ok") {
                sel.mark_validated(k.id, true);
                if (!(best.gflops >= r.gflops)) best = r;
            }
        }
        // Fusion: F8 (bias+GELU fused) vs F7 followed by a separate bias+GELU pass.
        const bool wantF8 = std::any_of(ks.begin(), ks.end(), [](const KernelConfig& k) { return k.id == "F8"; });
        if (wantF8 && o.fusedCompare) {
            HostMatrices fin = make_inputs(s, o.seed + s.m * 5 + s.n + s.k, true);
            KernelConfig f8, f7;
            find_builtin("F8", f8);
            find_builtin("F7", f7);
            CaseResult fused = run(f8, fin, Activation::Gelu, true);
            if (fused.status == "ok") sel.mark_validated("F8", true);
            f7.id = "F7+pass";
            run(f7, fin, Activation::Gelu, false);
        }
        // F9: automatic per-shape selection, revalidated on this shape before timing.
        try {
            std::string why;
            KernelConfig pick = sel.select(s, Activation::None, &why);
            const std::string picked = pick.id;
            pick.id = "F9";
            CaseResult r = run(pick, in, Activation::None, true);
            winners.begin_object().kv("m", s.m).kv("n", s.n).kv("k", s.k).kv("f9_choice", picked).kv("f9_config", pick.canonical())
                .kv("f9_reason", why).kv("f9_gflops", r.gflops).kv("fastest_measured", best.kernel).kv("fastest_config", best.config)
                .kv("fastest_gflops", best.gflops).end_object();
        } catch (const std::exception& e) {
            winners.begin_object().kv("m", s.m).kv("n", s.n).kv("k", s.k).kv("error", e.what()).end_object();
        }
    }
    winners.end_array();
    j.end_array();
    j.key("winners");
    // embed the winners array text
    j.value(std::string("see winners_array"));
    j.kv("invalid_cases", invalid).kv("device_lost_events", lost);
    j.key("memory"); write_memory(j, be->memory_stats());
    j.end_object();
    std::string doc = j.str();
    // Replace the placeholder with the real array (Json writer has no raw insertion).
    const std::string ph = "\"see winners_array\"";
    doc.replace(doc.find(ph), ph.size(), winners.str());
    if (o.summaryOnly) emit(compact("bench", *be, rows, "winners", winners.str(), invalid + lost));
    else emit(Json().begin_object().kv("progress", "done").kv("invalid_cases", invalid).kv("device_lost_events", lost).end_object().str());
    const std::string cls = validation_class(be->adapter());
    save_outputs(o, "benchmark", doc, rows, md_table(rows, "BioCompute DX11 Fermi benchmark (" + o.suite + ")", be->adapter(), cls, peak, peakSource));
    if (!o.out.empty()) std::printf("results: %s\n", o.out.c_str());
    else if (o.json) std::cout << doc << "\n";
    return invalid || lost ? 1 : 0;
}

int cmd_candidate(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    KernelConfig k;
    if (!parse_kernel(o.kernel, k)) usage("unknown kernel " + o.kernel);
    auto shapes = shapes_or(o, {"1024x1024x1024"});
    Json j;
    j.begin_object();
    header(j, *be, o, log, o.peak, o.peakSource);
    j.key("results").begin_array();
    int bad = 0;
    for (auto& s : shapes) {
        HostMatrices in = make_inputs(s, o.seed + s.m + s.n * 3 + s.k * 7, o.bias);
        CaseResult r;
        try { r = run_case(*be, k, in, o.act, !o.unfused, o, o.peak, false); }
        catch (const DeviceLost& e) { r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "device-lost"; r.note = e.what(); }
        catch (const std::exception& e) { r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "error"; r.note = e.what(); }
        if (r.status != "ok") ++bad;
        write_case(j, r);
    }
    j.end_array().end_object();
    emit(j.str());
    save_outputs(o, "candidate", j.str(), {}, "");
    return bad ? 1 : 0;
}

int cmd_tune(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    auto shapes = shapes_or(o, {"1024x1024x1024", "1024x640x640", "1024x2560x640", "2048x2048x2048"});
    auto space = tuning_space(o.level, be->capabilities());
    std::string tunePeakSource = o.peakSource;
    const double tunePeak = o.peak > 0 ? o.peak : nominal_peak(be->adapter(), tunePeakSource);  // sanity cap only
    TuningCache cache;
    const std::string path = o.tuningCache.empty() ? (fs::path(be->adapter().backend == BackendKind::Cpu ? "." : default_cache_dir()) / "kernel-cache.tsv").string() : o.tuningCache;
    cache.load(path);
    std::printf("tuning %zu candidates x %zu shapes, cache %s\n", space.size(), shapes.size(), path.c_str());
    Json j, w;
    w.begin_array();
    j.begin_object();
    header(j, *be, o, log, o.peak, o.peakSource);
    j.kv("level", o.level).kv("candidates", uint64_t(space.size())).key("shapes").begin_array();
    Options measure = o;
    measure.maxCaseSeconds = std::min(o.maxCaseSeconds, 8.0);
    for (auto& s : shapes) {
        HostMatrices in = make_inputs(s, o.seed + s.m + s.n * 3 + s.k * 7, o.bias);
        // Baseline: the best validated built-in (F2..F7) on this shape.
        double baseline = 0;
        std::string baselineId;
        CaseResult winner, baselineResult;
        uint32_t rejectedInvalid = 0, rejectedUnstable = 0, rejectedSlow = 0, unavailable = 0, lostEvents = 0;
        j.begin_object().kv("m", s.m).kv("n", s.n).kv("k", s.k).key("candidates").begin_array();
        for (auto& k : space) {
            CaseResult r;
            try { r = run_case(*be, k, in, o.act, true, measure, tunePeak, false); }
            catch (const DeviceLost& e) {
                ++lostEvents; r.shape = s; r.kernel = k.id; r.config = k.canonical(); r.status = "device-lost"; r.note = e.what();
                std::string why; be->recover(why);
            }
            if (k.id.size() != 2 || k.id[0] != 'F') be->release_kernel(k);  // keep built-ins, drop candidates
            std::string verdict;
            const double relMad = r.gpu.n ? r.gpu.mad / std::max(r.gpu.median, 1e-9) : 1.0;
            if (r.status == "unavailable") { verdict = "unavailable"; ++unavailable; }
            else if (r.status != "ok") { verdict = "rejected: " + r.status; ++(r.status == "invalid" ? rejectedInvalid : rejectedUnstable); }
            else if (relMad > o.maxRelMad) { verdict = "rejected: unstable timing (relative MAD " + std::to_string(relMad) + ")"; ++rejectedUnstable; }
            else {
                verdict = "valid";
                const bool builtin = k.id.size() == 2 && k.id[0] == 'F';
                if (builtin && r.gflops > baseline) { baseline = r.gflops; baselineId = k.id; baselineResult = r; }
                if (!(winner.gflops >= r.gflops)) winner = r;
            }
            j.begin_object().kv("config", k.canonical()).kv("id", k.id).kv("verdict", verdict).kv("gflops", r.gflops)
                .kv("relative_mad", relMad).kv("max_rel_err", r.val.max_rel_err).end_object();
            if (!o.summaryOnly) {
                std::printf("%-16s %-46s %-10s %8.2f GFLOP/s %s\n", shape_str(s).c_str(), k.canonical().c_str(), r.status.c_str(), r.gflops, verdict.c_str());
                std::fflush(stdout);
            }
        }
        j.end_array();
        bool promoted = false;
        if (winner.status == "ok" && winner.gflops >= baseline * (1.0 + o.minGain)) promoted = true;
        if (winner.status == "ok" && !promoted && baseline > 0) ++rejectedSlow;
        // The cache always records the best eligible kernel: a promoted candidate, else the best built-in.
        if (!promoted) winner = baselineResult;
        if (winner.status == "ok") {
            CacheEntry e = make_cache_entry(be->adapter(), be->kernel_version(), s, o.act);
            e.config = winner.config; e.gflops = winner.gflops; e.max_rel_err = winner.val.max_rel_err;
            e.rel_mad = winner.gpu.n ? winner.gpu.mad / winner.gpu.median : 0; e.samples = winner.repeats; e.source = "native-tune";
            cache.put(e);
        }
        j.kv("baseline_builtin", baselineId).kv("baseline_gflops", baseline).kv("winner", winner.config).kv("winner_gflops", winner.gflops)
            .kv("promoted_over_builtin", promoted).kv("rejected_invalid", rejectedInvalid).kv("rejected_unstable", rejectedUnstable)
            .kv("rejected_not_faster", rejectedSlow).kv("unavailable", unavailable).kv("device_lost_events", lostEvents).end_object();
        w.begin_object().kv("shape", shape_str(s)).kv("baseline", baselineId).kv("baseline_gflops", baseline).kv("winner", winner.config)
            .kv("winner_gflops", winner.gflops).kv("promoted", promoted).kv("rejected_invalid", rejectedInvalid)
            .kv("rejected_unstable", rejectedUnstable).kv("device_lost_events", lostEvents).end_object();
        std::printf("%s: winner %s %.2f GFLOP/s (best built-in %s %.2f)%s\n", shape_str(s).c_str(), winner.config.c_str(), winner.gflops,
                    baselineId.c_str(), baseline, promoted ? " promoted" : "");
    }
    w.end_array();
    j.end_array();
    std::string err;
    const bool saved = cache.save(path, &err);
    j.kv("cache_file", path).kv("cache_saved", saved).kv("cache_error", err).end_object();
    emit(o.summaryOnly ? compact("tune", *be, {}, "winners", w.str(), saved ? 0 : 1) : j.str());
    save_outputs(o, "tuning", j.str(), {}, "");
    return saved ? 0 : 1;
}

std::string gpu_telemetry() {
#ifdef _WIN32
    FILE* p = _popen("nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader 2>NUL", "r");
#else
    FILE* p = popen("nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader 2>/dev/null", "r");
#endif
    if (!p) return "unavailable";
    char buf[512];
    std::string s;
    while (std::fgets(buf, sizeof buf, p)) s += buf;
#ifdef _WIN32
    _pclose(p);
#else
    pclose(p);
#endif
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s.empty() ? "unavailable" : s;
}

int cmd_stress(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    auto shapes = shapes_or(o, {"2048x2048x2048"});
    const GemmShape s = shapes.front();
    TuningCache cache;
    if (!o.tuningCache.empty()) cache.load(o.tuningCache);
    KernelConfig k;
    std::string why = "explicit";
    if (o.kernel == "auto") {
        KernelSelector sel(be->adapter(), be->kernel_version());
        if (!o.tuningCache.empty()) sel.set_cache(&cache);
        for (auto& b : builtin_kernels()) sel.mark_validated(b.id, true);  // revalidated below before the run
        k = sel.select(s, o.act, &why);
    } else if (!parse_kernel(o.kernel, k)) usage("unknown kernel " + o.kernel);
    HostMatrices in = make_inputs(s, o.seed, o.bias);
    Json j;
    j.begin_object();
    header(j, *be, o, log, o.peak, o.peakSource);
    j.kv("kernel", k.canonical()).kv("selection", why).kv("shape", shape_str(s)).kv("minutes_requested", o.minutes).key("minutes").begin_array();
    Buffers buf(*be);
    auto alloc = [&]() {
        buf.a = be->create_buffer(uint64_t(s.m) * s.k * 4, "stress.A");
        buf.b = be->create_buffer(uint64_t(s.k) * s.n * 4, "stress.B");
        buf.c = be->create_buffer(uint64_t(s.m) * s.n * 4, "stress.C");
        if (o.bias) buf.bias = be->create_buffer(uint64_t(s.n) * 4, "stress.bias");
        be->upload(buf.a, in.a.data(), uint64_t(s.m) * s.k * 4);
        be->upload(buf.b, in.b.data(), uint64_t(s.k) * s.n * 4);
        if (o.bias) be->upload(buf.bias, in.bias.data(), uint64_t(s.n) * 4);
    };
    alloc();
    GemmArgs g;
    auto args = [&]() { g.a = buf.a; g.b = buf.b; g.c = buf.c; g.bias = buf.bias; g.has_bias = o.bias; g.act = o.act; g.shape = s; };
    args();
    std::vector<float> c(size_t(s.m) * s.n);
    auto validate_now = [&]() {
        be->download(buf.c, c.data(), c.size() * 4);
        return validate_gemm(in, c, o.act);
    };
    {
        std::vector<float> poison(c.size(), std::numeric_limits<float>::quiet_NaN());
        be->upload(buf.c, poison.data(), poison.size() * 4);
    }
    be->gemm(g, k, o.policy);
    ValidationResult v0 = validate_now();
    int validationFailures = v0.passed ? 0 : 1, lost = 0, recovered = 0;
    uint64_t calls = 0;
    const auto start = Clock::now();
    auto lastValidate = start;
    std::vector<double> minuteMedian;
    std::vector<double> window;
    auto minuteStart = start;
    const double flops = gemm_flops(s);
    while (v0.passed && std::chrono::duration<double>(Clock::now() - start).count() < o.minutes * 60.0) {
        try {
            DispatchTiming t = be->gemm(g, k, o.policy);
            ++calls;
            if (std::isfinite(t.gpu_ms) && !t.disjoint) window.push_back(flops / (t.gpu_ms * 1e6));
        } catch (const DeviceLost& e) {
            ++lost;
            std::string reason;
            const bool ok = be->recover(reason);
            j.begin_object().kv("event", "device-lost").kv("detail", std::string(e.what()) + "; " + reason).kv("recovered", ok).end_object();
            if (!ok) break;
            ++recovered;
            buf.a = buf.b = buf.c = buf.bias = BufferHandle{};
            alloc();
            args();
            continue;
        }
        const auto now = Clock::now();
        if (std::chrono::duration<double>(now - lastValidate).count() >= o.validateEvery) {
            ValidationResult v = validate_now();
            if (!v.passed) ++validationFailures;
            lastValidate = now;
        }
        if (std::chrono::duration<double>(now - minuteStart).count() >= 60.0) {
            Summary sm = summarize(window);
            minuteMedian.push_back(sm.median);
            const std::string tel = gpu_telemetry();
            j.begin_object().kv("minute", uint64_t(minuteMedian.size())).kv("gflops_median", sm.median).kv("gflops_min", sm.min)
                .kv("calls", uint64_t(sm.n)).kv("telemetry_nvidia_smi", tel).end_object();
            emit(Json().begin_object().kv("progress", "stress").kv("minute", uint64_t(minuteMedian.size())).kv("gflops", sm.median)
                     .kv("telemetry", tel).end_object().str());
            std::printf("minute %zu: %.2f GFLOP/s median (%zu calls) telemetry: %s\n", minuteMedian.size(), sm.median, sm.n, tel.c_str());
            std::fflush(stdout);
            window.clear();
            minuteStart = now;
        }
    }
    ValidationResult vEnd = validate_now();
    if (!vEnd.passed) ++validationFailures;
    j.end_array();
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    double drift = NAN;
    if (minuteMedian.size() >= 2 && minuteMedian.front() > 0) drift = 100.0 * (minuteMedian.back() - minuteMedian.front()) / minuteMedian.front();
    const bool completed = elapsed >= o.minutes * 60.0 * 0.99;
    const bool pass = completed && validationFailures == 0 && lost == 0;
    j.kv("elapsed_seconds", elapsed).kv("calls", calls).kv("validation_failures", validationFailures).kv("device_lost_events", lost)
        .kv("recoveries", recovered).kv("throughput_drift_percent_first_to_last_minute", drift).kv("completed", completed).kv("passed", pass)
        .kv("final_max_rel_err", vEnd.max_rel_err);
    j.key("memory"); write_memory(j, be->memory_stats());
    j.end_object();
    emit(j.str());
    save_outputs(o, "stress", j.str(), {}, "");
    std::printf("%s: %.0f s, %llu calls, %d validation failure(s), %d device loss(es), drift %.1f%%\n", pass ? "PASSED" : "FAILED", elapsed,
                static_cast<unsigned long long>(calls), validationFailures, lost, drift);
    return pass ? 0 : 1;
}

int cmd_memtest(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    Json j;
    j.begin_object();
    header(j, *be, o, log, 0, "");
    j.key("tests").begin_array();
    int failed = 0;
    auto record = [&](const std::string& name, bool ok, const std::string& detail) {
        if (!ok) ++failed;
        j.begin_object().kv("test", name).kv("passed", ok).kv("detail", detail).end_object();
        std::printf("%-34s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    };
    const uint64_t original = be->memory_stats().budget;
    // 1. Budget ceiling: 8 MiB budget admits exactly four 2 MiB buffers.
    be->trim_memory();
    be->set_memory_budget(8ull << 20);
    std::vector<BufferHandle> hs;
    bool threw = false;
    try { for (int i = 0; i < 6; ++i) hs.push_back(be->create_buffer(2ull << 20, "memtest")); } catch (const OutOfBudget&) { threw = true; }
    record("budget_ceiling", threw && hs.size() == 4, "allocated " + std::to_string(hs.size()) + " x 2 MiB under 8 MiB, OutOfBudget=" + (threw ? "yes" : "no"));
    // 2. Reuse: releasing and reacquiring the same size must not allocate from the device.
    auto before = be->memory_stats();
    be->release(hs.back()); hs.pop_back();
    hs.push_back(be->create_buffer(2ull << 20, "memtest"));
    auto after = be->memory_stats();
    record("pool_reuse", after.reuses == before.reuses + 1 && after.raw_allocations == before.raw_allocations,
           "reuses " + std::to_string(before.reuses) + "->" + std::to_string(after.reuses));
    // 3. Recovery after failure: free everything, the next allocation succeeds.
    for (auto h : hs) be->release(h);
    hs.clear();
    be->trim_memory();
    bool ok = true;
    try { hs.push_back(be->create_buffer(6ull << 20, "memtest")); } catch (const std::exception&) { ok = false; }
    record("failure_recovery", ok, "6 MiB allocation after release and trim");
    for (auto h : hs) be->release(h);
    hs.clear();
    auto stats = be->memory_stats();
    record("peak_reporting", stats.peak_in_use >= (8ull << 20) && stats.failures >= 1,
           "peak_in_use=" + std::to_string(stats.peak_in_use) + " failures=" + std::to_string(stats.failures));
    be->set_memory_budget(original);
    // 4. Host offload round trip.
    {
        std::vector<uint32_t> pat(300000), back(300000);
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = uint32_t(i * 2654435761u);
        BufferHandle h = be->create_buffer(pat.size() * 4, "offload");
        be->upload(h, pat.data(), pat.size() * 4);
        HostOffload off(*be);
        const uint64_t inUse = be->memory_stats().in_use;
        uint32_t tok = off.stash(h, "offload");
        const bool released = be->memory_stats().in_use < inUse && !h;
        BufferHandle r = off.restore(tok);
        be->download(r, back.data(), back.size() * 4);
        be->release(r);
        record("host_offload", released && back == pat, "1.2 MB stashed to host, device buffer released and restored bit-exact");
    }
    // 5. Asynchronous readback.
    {
        std::vector<float> x(4096), y(4096, 0.f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(i) * 0.5f;
        BufferHandle h = be->create_buffer(x.size() * 4, "async");
        be->upload(h, x.data(), x.size() * 4);
        uint64_t t = be->download_async(h, x.size() * 4);
        auto t0 = Clock::now();
        while (!be->readback_ready(t) && Clock::now() - t0 < std::chrono::seconds(10)) std::this_thread::yield();
        be->readback_take(t, y.data(), y.size() * 4);
        be->release(h);
        record("async_readback", x == y, "staging copy collected without a blocking download call");
    }
    // 6. Chunked GEMM through a deliberately small budget (forces row and column panels).
    try {
        GemmShape s{300, 520, 200};
        HostMatrices in = make_inputs(s, 77, true);
        std::vector<float> c(size_t(s.m) * s.n);
        KernelConfig f2;
        find_builtin("F2", f2);
        ChunkedGemmReport rep = chunked_gemm(*be, f2, in.a.data(), in.b.data(), in.bias.data(), c.data(), s, Activation::Relu, 1ull << 20, o.policy);
        ValidationResult v = validate_gemm(in, c, Activation::Relu);
        record("chunked_gemm_offload", v.passed && rep.panel_steps > 1,
               std::to_string(rep.panel_steps) + " panels of " + std::to_string(rep.plan.rows) + "x" + std::to_string(rep.plan.cols) +
                   " under 1 MiB, max_rel=" + std::to_string(v.max_rel_err));
    } catch (const std::exception& e) { record("chunked_gemm_offload", false, e.what()); }
    // 7. TDR-safe dispatch chunking: tiny per-dispatch limit must split and stay correct.
    try {
        GemmShape s{257, 129, 300};
        HostMatrices in = make_inputs(s, 78, false);
        KernelConfig f7;
        find_builtin("F7", f7);
        Options small = o;
        small.policy.max_gflop_per_dispatch = 0.002;
        small.warmup = 0; small.repeats = 1;
        CaseResult r = run_case(*be, f7, in, Activation::None, true, small, 0, false);
        if (be->adapter().backend == BackendKind::Cpu)
            record("dispatch_chunking", r.status == "ok", "not applicable to the CPU backend (no watchdog); result " + r.status);
        else
            record("dispatch_chunking", r.status == "ok" && r.dispatches > 1, std::to_string(r.dispatches) + " dispatches, status " + r.status);
    } catch (const std::exception& e) { record("dispatch_chunking", false, e.what()); }
    j.end_array().kv("failures", failed);
    j.key("memory"); write_memory(j, be->memory_stats());
    j.end_object();
    emit(j.str());
    save_outputs(o, "memtest", j.str(), {}, "");
    return failed ? 1 : 0;
}

int cmd_space(const Options& o) {
    Capabilities caps;
    caps.max_threads_per_group = 1024;
    caps.max_shared_bytes = 32768;
    std::string device = "default cs_5_0 limits";
    if (o.req.backend != "auto" || o.req.adapter != "auto") {
        std::string log;
        auto be = open_backend(o, log);
        caps = be->capabilities();
        device = be->adapter().name;
    }
    Json j;
    j.begin_object().kv("level", o.level).kv("device", device).kv("kernel_version", hlsl_kernel_version()).key("configs").begin_array();
    for (auto& c : tuning_space(o.level, caps))
        j.begin_object().kv("id", c.id).kv("config", c.canonical()).kv("threads", c.threads()).kv("shared_bytes", c.shared_bytes())
            .kv("description", kernel_description(c)).end_object();
    j.end_array().end_object();
    std::cout << j.str() << "\n";
    return 0;
}

// Compiles (and creates) every configuration of a search level without running it: catches HLSL
// compiler regressions across the whole space on CI without a GPU.
int cmd_compile(const Options& o) {
    std::string log;
    auto be = open_backend(o, log);
    auto space = tuning_space(o.level, be->capabilities());
    space.insert(space.begin(), builtin_kernels().front());  // F0 is not part of the search space
    int failed = 0;
    Json j;
    j.begin_object().kv("command", "compile").kv("level", o.level).kv("adapter", be->adapter().name).kv("kernel_version", be->kernel_version())
        .key("failures").begin_array();
    const auto t0 = Clock::now();
    for (auto& k : space) {
        try { be->prepare_kernel(k); be->release_kernel(k); }
        catch (const std::exception& e) { ++failed; j.begin_object().kv("config", k.canonical()).kv("error", e.what()).end_object(); std::printf("FAIL %s: %s\n", k.canonical().c_str(), e.what()); }
    }
    j.end_array().kv("compiled", uint64_t(space.size() - failed)).kv("total", uint64_t(space.size()))
        .kv("seconds", std::chrono::duration<double>(Clock::now() - t0).count()).end_object();
    emit(j.str());
    std::printf("%s: %zu/%zu configurations compiled for %s\n", failed ? "FAILED" : "PASSED", space.size() - failed, space.size(), be->adapter().name.c_str());
    return failed ? 1 : 0;
}

int cmd_gemm(const Options& o) {
    Options c = o;
    if (c.shapes.empty()) c.shapes = "1024x1024x1024";
    return cmd_candidate(c);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o = parse(argc, argv);
        if (o.cmd == "list") return cmd_list(o);
        if (o.cmd == "validate") return cmd_validate(o);
        if (o.cmd == "bench") return cmd_bench(o);
        if (o.cmd == "tune") return cmd_tune(o);
        if (o.cmd == "candidate") return cmd_candidate(o);
        if (o.cmd == "gemm") return cmd_gemm(o);
        if (o.cmd == "space") return cmd_space(o);
        if (o.cmd == "compile") return cmd_compile(o);
        if (o.cmd == "stress") return cmd_stress(o);
        if (o.cmd == "memtest") return cmd_memtest(o);
        usage("unknown command " + o.cmd);
    } catch (const std::exception& e) {
        std::cerr << "biocompute_backend: " << e.what() << "\n";
        return 3;
    }
}
