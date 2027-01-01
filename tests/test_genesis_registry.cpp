// Genesis Phase II Div I offline synthetic tests. No GPU, no Vulkan device.
#include "../src/genesis_registry.hpp"
#include <cassert>
#include <iostream>
int main() {
    using namespace genesis;
    // SHA-256 known vector + Phase 1 Python wl1 signature for baseline shape.
    assert(sha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    Workload base{8, 128, 640, 10, 10, 8000};
    std::cout << "baseline_signature=" << base.signature() << "\n";
    assert(base.tokensPerStep() == 1024);
    bool threw = false;
    try { Workload bad{8,128,641,10,10,8000}; (void)bad.signature(); }
    catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    // candidate57 historical: preserved, never selectable, never promotable.
    KernelRegistry reg;
    const KernelRecord* c57 = reg.get("candidate57");
    assert(c57 && c57->tokPerS == 12997.1 && c57->mfuPercent == 44.836);
    assert(c57->enduranceSteps == 838 && !c57->selectable());
    threw = false;
    try { (void)reg.selectForExecution("candidate57"); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    KernelRecord promoted = *c57; promoted.classification = Classification::Qualified;
    promoted.correctnessPassed = true; promoted.enduranceSteps = 1000;
    threw = false;
    try { reg.upsert(promoted); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
    // A fresh qualified record with a new id is selectable.
    KernelRecord q; q.id = "candidate58"; q.workloadSignature = base.signature();
    q.precision = "fp32"; q.tokPerS = 13000; q.mfuPercent = 45;
    q.enduranceSteps = 1000; q.correctnessPassed = true;
    q.classification = Classification::Qualified;
    reg.upsert(q);
    assert(reg.selectForExecution("candidate58").id == "candidate58");
    // Candidate profile path: register, validate, reject on failure.
    KernelRecord cand; cand.id = "profile:1024x640x640:fp16"; cand.precision = "fp16";
    cand.m = 1024; cand.n = 640; cand.k = 640;
    reg.registerCandidate(cand);
    assert(!reg.get(cand.id)->selectable());
    reg.markValidated(cand.id, false);
    assert(reg.get(cand.id)->classification == Classification::Rejected);
    // Arena: lifetime reuse keeps peak below sum; budget fit reported honestly.
    auto plan = planArena({{"a", 1000, 0, 0}, {"b", 1000, 1, 1}, {"c", 500, 0, 1}}, 4096);
    assert(plan.fits && plan.peakBytes < 2500 + 512);
    assert(plan.livePeakBytes >= 1500);
    auto tight = planArena({{"a", 1000, 0, 1}}, 512);
    assert(!tight.fits && tight.headroomBytes < 0);
    // Transformer estimate: baseline shape, monotonic in batch, plan fits 8 GiB.
    auto est = estimateTransformer(base, false, false);
    std::cout << "baseline_estimate_bytes=" << est.totalBytes << " params=" << est.params << "\n";
    assert(est.params > 50000000 && est.totalBytes > est.paramStateBytes);
    Workload bigger{16, 128, 640, 10, 10, 8000};
    assert(estimateTransformer(bigger, false, false).totalBytes > est.totalBytes);
    auto tplan = planArena(transformerAllocations(base, false), uint64_t(8) << 30);
    std::cout << "baseline_plan_peak=" << tplan.peakBytes << " live=" << tplan.livePeakBytes << "\n";
    assert(tplan.fits && tplan.peakBytes <= est.totalBytes);
    // Manifest validation.
    std::string sha(64, 'a');
    assert(validateManifest(1, 10, base.signature(), {{"w.bin", sha, 100}}, 100).empty());
    assert(!validateManifest(1, 10, base.signature(), {{"../w.bin", sha, 100}}).empty());
    assert(!validateManifest(2, -1, "", {}).empty());
    std::cout << "genesis_registry_test PASS\n";
    return 0;
}
