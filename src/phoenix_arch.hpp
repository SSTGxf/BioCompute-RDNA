// Apex Tech V4.2 "Project Phoenix" architecture dispatcher.
//
// One place that turns Vulkan-reported identity and capabilities into an execution profile.
// Identity (vendor and PCI device ID, with the device name only as a fallback) selects the
// architecture family; capabilities decide what may actually run. A profile never enables a
// feature the device does not report: overrides change policies (tile preferences, budgets),
// not capability gates.
//
// Nominal datasheet figures in the table are used only for MFU and roofline ESTIMATES and are
// labelled as such wherever they are printed. They are not measurements.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>

namespace phoenix {

enum class Arch : uint32_t { Generic = 0, N10 = 1, N21 = 2, N22 = 3, RDNA2Other = 4, RDNA3 = 5, RDNA4 = 6 };

struct Caps {
    bool fp16 = false, memoryBudget = false, subgroupControl = false, controlBinding = false, pciBusInfo = false;
    uint32_t subgroupMin = 0, subgroupMax = 0, sharedBytes = 0, maxInvocations = 0;
    uint64_t localHeap = 0;
};

struct Profile {
    Arch arch = Arch::Generic;
    const char* key = "generic";       // override name and log key
    const char* family = "generic";    // marketing family, informational
    const char* gfx = "unknown";       // LLVM target, for offline analysis cross-reference
    // Nominal figures (0 = unknown). Estimates only.
    uint32_t cus = 0, infinityCacheMiB = 0;
    double fp32Tflops = 0, fp16Tflops = 0, memoryGBs = 0;
    // Policies.
    uint32_t tileGoal = 40;            // output tiles that keep every CU busy (about 1 per CU)
    uint32_t budgetMiB = 0;            // default allocation budget, 0 = derive from heap
    bool packedPreferSmallTiles = false;  // packed-FP16 accumulation: prefer 64x64 class tiles
    bool infinityCache = false;        // locality-oriented traversal hints only, never residency claims
    const char* detection = "default"; // how the profile was chosen
};

inline const char* archName(Arch a) {
    switch (a) {
    case Arch::N10: return "n10"; case Arch::N21: return "n21"; case Arch::N22: return "n22";
    case Arch::RDNA2Other: return "rdna2"; case Arch::RDNA3: return "rdna3"; case Arch::RDNA4: return "rdna4";
    default: return "generic";
    }
}

// PCI device IDs from the public amdgpu/Mesa tables. Ranges cover the whole chip family.
inline Arch classifyId(uint32_t vendor, uint32_t device) {
    if (vendor != 0x1002) return Arch::Generic;
    if (device >= 0x7310 && device <= 0x731F) return Arch::N10;       // Navi 10: RX 5600/5700 (XT)
    if (device >= 0x73A0 && device <= 0x73BF) return Arch::N21;       // Navi 21: RX 6800-6950 XT
    if (device >= 0x73C0 && device <= 0x73DF) return Arch::N22;       // Navi 22: RX 6700-6750 XT
    if (device >= 0x73E0 && device <= 0x743F) return Arch::RDNA2Other; // Navi 23/24
    if (device >= 0x7440 && device <= 0x74FF) return Arch::RDNA3;      // Navi 31/32/33
    if (device >= 0x7550 && device <= 0x75FF) return Arch::RDNA4;      // Navi 48/44
    return Arch::Generic;
}

inline Arch classifyName(uint32_t vendor, const std::string& name) {
    if (vendor != 0x1002) return Arch::Generic;
    auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
    if (has("RX 5700") || has("RX 5600")) return Arch::N10;
    if (has("RX 6800") || has("RX 6900") || has("RX 6950")) return Arch::N21;
    if (has("RX 6700") || has("RX 6750")) return Arch::N22;
    if (has("RX 66") || has("RX 65") || has("RX 64")) return Arch::RDNA2Other;
    if (has("RX 7")) return Arch::RDNA3;
    if (has("RX 90")) return Arch::RDNA4;
    return Arch::Generic;
}

inline bool parseArch(const std::string& s, Arch& out) {
    for (Arch a : {Arch::Generic, Arch::N10, Arch::N21, Arch::N22, Arch::RDNA2Other, Arch::RDNA3, Arch::RDNA4})
        if (s == archName(a)) { out = a; return true; }
    return false;
}

inline Profile profileFor(Arch a, const std::string& name) {
    Profile p;
    p.arch = a; p.key = archName(a);
    auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
    switch (a) {
    case Arch::N10:
        p.family = "RDNA 1 Navi 10"; p.gfx = "gfx1010"; p.cus = 40; p.fp32Tflops = 9.75; p.fp16Tflops = 19.5; p.memoryGBs = 448;
        p.tileGoal = 40; p.budgetMiB = 7168; p.packedPreferSmallTiles = true;
        if (has("RX 5700 XT")) break;
        if (has("RX 5700")) { p.cus = 36; p.fp32Tflops = 7.95; p.fp16Tflops = 15.9; }
        else { p.cus = 0; p.fp32Tflops = p.fp16Tflops = p.memoryGBs = 0; }
        break;
    case Arch::N21:
        p.family = "RDNA 2 Navi 21"; p.gfx = "gfx1030"; p.infinityCacheMiB = 128; p.infinityCache = true;
        p.tileGoal = 80; p.budgetMiB = 14336; p.packedPreferSmallTiles = true;
        if (has("6950 XT")) { p.cus = 80; p.fp32Tflops = 23.65; p.fp16Tflops = 47.31; p.memoryGBs = 576; }
        else if (has("6900 XT")) { p.cus = 80; p.fp32Tflops = 23.04; p.fp16Tflops = 46.08; p.memoryGBs = 512; }
        else if (has("6800 XT")) { p.cus = 72; p.fp32Tflops = 20.74; p.fp16Tflops = 41.47; p.memoryGBs = 512; p.tileGoal = 72; }
        else if (has("6800")) { p.cus = 60; p.fp32Tflops = 16.17; p.fp16Tflops = 32.33; p.memoryGBs = 512; p.tileGoal = 60; }
        break;
    case Arch::N22:
        p.family = "RDNA 2 Navi 22"; p.gfx = "gfx1031"; p.infinityCacheMiB = 96; p.infinityCache = true;
        p.tileGoal = 40; p.budgetMiB = 11264; p.packedPreferSmallTiles = true;
        if (has("6700 XT")) { p.cus = 40; p.fp32Tflops = 13.21; p.fp16Tflops = 26.43; p.memoryGBs = 384; }
        else if (has("6750 XT")) { p.cus = 40; p.fp32Tflops = 13.31; p.fp16Tflops = 26.62; p.memoryGBs = 432; }
        break;
    case Arch::RDNA2Other: p.family = "RDNA 2"; p.packedPreferSmallTiles = true; p.infinityCache = true; break;
    case Arch::RDNA3: p.family = "RDNA 3"; break;
    case Arch::RDNA4: p.family = "RDNA 4"; p.gfx = "gfx1201"; break;
    default: break;
    }
    return p;
}

// Detected profile. `requested` is "auto" or an archName(); an explicit override replaces the
// policy profile but the capability set (Caps) is unaffected and still gates every feature.
inline Profile detect(uint32_t vendor, uint32_t device, const std::string& name, const std::string& requested, std::string& note) {
    Arch byId = classifyId(vendor, device), byName = classifyName(vendor, name), chosen = byId;
    const char* how = "pci_device_id";
    if (byId == Arch::Generic && byName != Arch::Generic) { chosen = byName; how = "device_name"; }
    if (byId == Arch::Generic && byName == Arch::Generic) how = vendor == 0x1002 ? "unknown_amd_device" : "non_amd_device";
    note.clear();
    if (!requested.empty() && requested != "auto") {
        Arch forced;
        if (!parseArch(requested, forced)) { note = "unknown_override"; }
        else {
            if (forced != chosen) note = std::string("override_differs_from_detected:") + archName(chosen);
            chosen = forced; how = "user_override";
        }
    }
    Profile p = profileFor(chosen, name);
    p.detection = how;
    return p;
}

// Peak used for MFU estimates; returns 0 when unknown so callers print "unavailable".
inline double peakTflops(const Profile& p, bool half) { return half ? p.fp16Tflops : p.fp32Tflops; }

// Training FLOPs per token, two documented conventions:
//  * flops6N: 6 * parameters (forward 2N + backward 4N). This is the convention behind the
//    V4.1 "estimated active MFU" figure (54.42M parameters at 12,829 tok/s on a 9.75 TFLOPS
//    RX 5700 XT gives 42.96%), so V4.2 reports stay comparable.
//  * flopsWithAttention: adds the causal-agnostic attention products QK^T and PV,
//    2 * 2 * layers * context * width forward, x3 for forward+backward = 12 * L * T * D.
inline double flops6N(double params) { return 6.0 * params; }
inline double flopsWithAttention(double params, uint32_t layers, uint32_t context, uint32_t width) {
    return 6.0 * params + 12.0 * layers * double(context) * width;
}

}  // namespace phoenix
