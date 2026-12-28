// Unit tests for the backend-independent runtime: memory pool, chunk planner, kernel catalogue
// and constraints, validation sensitivity, statistics, tuning cache and selection rules.
#include "backend/kernels.hpp"
#include "backend/memory.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>

using namespace bc;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static void pool_tests() {
    int live = 0;
    MemoryPool p([&](uint64_t n) -> void* { ++live; return new char[n]; }, [&](void* x) { --live; delete[] static_cast<char*>(x); }, 4ull << 20);
    RawBlock a = p.acquire(1ull << 20, "a"), b = p.acquire(1ull << 20, "b");
    CHECK(p.stats().in_use == (2ull << 20));
    bool threw = false;
    try { p.acquire(3ull << 20, "c"); } catch (const OutOfBudget&) { threw = true; }
    CHECK(threw);
    p.release(a, "a");
    RawBlock c = p.acquire(1ull << 20, "c");
    CHECK(c.raw == a.raw);
    CHECK(p.stats().reuses == 1);
    p.release(b, "b");
    p.release(c, "c");
    CHECK(p.stats().in_use == 0 && p.stats().cached == (2ull << 20));
    RawBlock big = p.acquire(4ull << 20, "big");  // must evict both cached blocks
    CHECK(p.stats().evictions == 2);
    p.release(big, "big");
    p.trim();
    CHECK(live == 0);
    CHECK(p.stats().peak_in_use == (4ull << 20));
    // Device refusing: allocator returns null once, pool frees cache and retries.
    int refusals = 1;
    MemoryPool q([&](uint64_t n) -> void* { if (refusals-- > 0) return nullptr; return new char[n]; }, [](void* x) { delete[] static_cast<char*>(x); }, 8ull << 20);
    RawBlock r = q.acquire(1 << 16, "r");
    CHECK(r.raw != nullptr);
    q.release(r, "r");
}

static void plan_tests() {
    GemmShape s{4096, 4096, 4096};
    auto p = plan_gemm_chunks(s, 1024ull << 20, false);
    CHECK(p.fits_without_chunking);
    auto q = plan_gemm_chunks(s, 100ull << 20, true);
    CHECK(!q.fits_without_chunking && q.device_bytes <= (100ull << 20));
    auto r = plan_gemm_chunks({8192, 65536, 1024}, 64ull << 20, false);
    CHECK(r.cols < 65536 && r.device_bytes <= (64ull << 20));
}

static void kernel_tests() {
    Capabilities caps;
    caps.max_threads_per_group = 1024;
    caps.max_shared_bytes = 32768;
    CHECK(builtin_kernels().size() == 9);
    for (auto& k : builtin_kernels()) CHECK(check_config(k, caps).empty());
    KernelConfig k;
    CHECK(parse_kernel("rb_BM128_BN64_BK16_TM8_TN4_V1_U1_D1_P1", k) && k.threads() == 256 && k.canonical() == "rb_BM128_BN64_BK16_TM8_TN4_V1_U1_D1_P1");
    CHECK(parse_kernel("tl_M8_N32_K16", k) && k.family == 1);
    CHECK(!parse_kernel("rb_bogus", k));
    KernelConfig bad = k;
    parse_kernel("rb_BM128_BN128_BK32_TM8_TN8_V1_U1_D1_P1", bad);
    CHECK(!check_config(bad, caps).empty());  // 2*32*(129+129)*4 = 66 KB shared
    CHECK(tuning_space("quick", caps).size() >= 10);
    CHECK(tuning_space("standard", caps).size() > tuning_space("quick", caps).size());
    for (auto& c : tuning_space("standard", caps)) CHECK(check_config(c, caps).empty());
    CHECK(hlsl_source("fermi_gemm_rb.hlsl").find("GroupMemoryBarrierWithGroupSync") != std::string::npos);
    CHECK(hlsl_kernel_version().rfind("fermi-v1-", 0) == 0);
}

static void validation_tests() {
    GemmShape s{37, 41, 53};
    HostMatrices in = make_inputs(s, 5, true);
    std::vector<float> c(size_t(s.m) * s.n);
    cpu_gemm(in.a.data(), in.b.data(), in.bias.data(), c.data(), s, Activation::Gelu);
    CHECK(validate_gemm(in, c, Activation::Gelu).passed);
    // A single missing product term must be detected.
    std::vector<float> wrong = c;
    wrong[5 * s.n + 7] -= in.a[5 * s.k + 3] * in.b[3 * s.n + 7];
    std::vector<float> plain(c.size());
    cpu_gemm(in.a.data(), in.b.data(), in.bias.data(), plain.data(), s, Activation::None);
    std::vector<float> wrongPlain = plain;
    wrongPlain[5 * s.n + 7] -= in.a[5 * s.k + 3] * in.b[3 * s.n + 7];
    CHECK(!validate_gemm(in, wrongPlain, Activation::None).passed);
    std::vector<float> nan = plain;
    nan[0] = std::nanf("");
    auto v = validate_gemm(in, nan, Activation::None);
    CHECK(!v.passed && v.nonfinite);
    // Sampled validation on a large shape still checks boundaries.
    GemmShape big{2048, 64, 2048};
    HostMatrices bi = make_inputs(big, 9, false);
    std::vector<float> bc(size_t(big.m) * big.n);
    cpu_gemm(bi.a.data(), bi.b.data(), nullptr, bc.data(), big, Activation::None);
    auto bv = validate_gemm(bi, bc, Activation::None, 1 << 16);
    CHECK(bv.passed && bv.sampled);
    bc[size_t(big.m - 1) * big.n + big.n - 1] += 1.0f;
    CHECK(!validate_gemm(bi, bc, Activation::None, 1 << 16).passed);
}

static void stats_cache_selector_tests() {
    Summary s = summarize({5, 1, 3, 2, 4, NAN});
    CHECK(s.n == 5 && s.median == 3 && s.min == 1 && s.max == 5 && s.mad == 1);
    AdapterInfo a;
    a.backend = BackendKind::Dx11; a.vendor_id = 0x10de; a.device_id = 0x1086; a.driver_version = "23.21.13.8813 (NVIDIA 388.13)";
    TuningCache cache;
    CacheEntry e = make_cache_entry(a, "fermi-v1-x", {1024, 1024, 1024}, Activation::None);
    e.config = "rb_BM64_BN64_BK8_TM4_TN4_V1_U1_D1_P1"; e.gflops = 400; e.source = "catalyst";
    cache.put(e);
    const auto path = (std::filesystem::temp_directory_path() / "bc-cache-test.tsv").string();
    CHECK(cache.save(path));
    TuningCache back;
    CHECK(back.load(path) && back.entries().size() == 1);
    CHECK(back.lookup(a, "fermi-v1-x", {1024, 1024, 1024}, Activation::None, false) != nullptr);
    CHECK(back.lookup(a, "fermi-v1-x", {1500, 900, 1024}, Activation::None, true) != nullptr);   // nearest within 2x
    CHECK(back.lookup(a, "fermi-v1-x", {4096, 1024, 1024}, Activation::None, true) == nullptr);  // too far
    CHECK(back.lookup(a, "fermi-v1-OTHER", {1024, 1024, 1024}, Activation::None, true) == nullptr);  // kernel version change
    AdapterInfo other = a;
    other.driver_version = "different";
    CHECK(back.lookup(other, "fermi-v1-x", {1024, 1024, 1024}, Activation::None, true) == nullptr);  // driver change
    KernelSelector sel(a, "fermi-v1-x");
    bool threw = false;
    try { sel.select({512, 512, 512}, Activation::None, nullptr); } catch (const KernelUnavailable&) { threw = true; }
    CHECK(threw);  // nothing validated: F9 refuses to guess
    sel.mark_validated("F2", true);
    sel.mark_validated("F7", false);
    std::string why;
    CHECK(sel.select({512, 512, 512}, Activation::None, &why).id == "F2");  // F7 failed validation: never chosen
    sel.set_cache(&back);
    CHECK(sel.select({1024, 1024, 1024}, Activation::None, &why).canonical() == e.config && why.find("cache") != std::string::npos);
    std::filesystem::remove(path);
}

int main() {
    pool_tests();
    plan_tests();
    kernel_tests();
    validation_tests();
    stats_cache_selector_tests();
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("backend core: all tests passed\n");
    return 0;
}
