// Backend discovery and selection (automatic or manual backend, explicit adapter).
#include "backend.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace bc {

const char* to_string(BackendKind k) {
    switch (k) { case BackendKind::Vulkan: return "vulkan"; case BackendKind::Dx11: return "dx11"; default: return "cpu"; }
}
bool parse_backend(const std::string& s, BackendKind& out) {
    std::string l = s;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (l == "cpu") { out = BackendKind::Cpu; return true; }
    if (l == "vulkan" || l == "vk") { out = BackendKind::Vulkan; return true; }
    if (l == "dx11" || l == "d3d11" || l == "directx11") { out = BackendKind::Dx11; return true; }
    return false;
}

uint64_t fnv1a64(const std::string& s, uint64_t h) {
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
std::string hex64(uint64_t v) { char b[24]; std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v)); return b; }

std::string default_cache_dir() {
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
    return std::string(base ? base : ".") + "\\BioCompute\\dx11-cache";
#else
    const char* x = std::getenv("XDG_CACHE_HOME");
    const char* h = std::getenv("HOME");
    return x ? std::string(x) + "/biocompute" : std::string(h ? h : ".") + "/.cache/biocompute";
#endif
}

std::vector<AdapterInfo> enumerate_adapters(std::vector<std::string>* errors) {
    std::vector<AdapterInfo> all;
#ifdef BC_HAVE_DX11
    { std::string e; auto v = dx11_enumerate(&e); all.insert(all.end(), v.begin(), v.end()); if (!e.empty() && errors) errors->push_back("dx11: " + e); }
#else
    if (errors) errors->push_back("dx11: not compiled into this build (Windows only)");
#endif
#ifdef BC_HAVE_VULKAN
    { std::string e; auto v = vulkan_enumerate(&e); all.insert(all.end(), v.begin(), v.end()); if (!e.empty() && errors) errors->push_back("vulkan: " + e); }
#else
    if (errors) errors->push_back("vulkan: not compiled into this build");
#endif
    auto c = cpu_enumerate();
    all.insert(all.end(), c.begin(), c.end());
    return all;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

bool adapter_matches(const AdapterInfo& a, const std::string& sel) {
    if (sel.empty() || sel == "auto") return true;
    if (std::all_of(sel.begin(), sel.end(), [](unsigned char c) { return std::isdigit(c); })) return a.index == std::stoul(sel);
    const std::string l = lower(sel);
    if (l == "warp") return a.software && a.backend == BackendKind::Dx11;
    if (l.rfind("vendor:", 0) == 0) return a.vendor_id == std::stoul(l.substr(7), nullptr, 16);
    if (l.rfind("device:", 0) == 0) return a.device_id == std::stoul(l.substr(7), nullptr, 16);
    if (l.rfind("luid:", 0) == 0) return lower(a.luid) == l.substr(5);
    return lower(a.name).find(l) != std::string::npos;
}

std::vector<AdapterInfo> rank_adapters(std::vector<AdapterInfo> all, bool allow_software) {
    all.erase(std::remove_if(all.begin(), all.end(), [&](const AdapterInfo& a) {
        return a.backend == BackendKind::Cpu || (a.software && !allow_software);
    }), all.end());
    std::stable_sort(all.begin(), all.end(), [](const AdapterInfo& x, const AdapterInfo& y) {
        if (x.software != y.software) return !x.software;
        if (x.integrated != y.integrated) return !x.integrated;
        if (x.dedicated_vram != y.dedicated_vram) return x.dedicated_vram > y.dedicated_vram;
        return x.backend == BackendKind::Vulkan && y.backend != BackendKind::Vulkan;
    });
    return all;
}

static std::string describe(const AdapterInfo& a) {
    std::ostringstream o;
    o << to_string(a.backend) << "[" << a.index << "] " << a.name << (a.software ? " (software)" : "");
    return o.str();
}

std::unique_ptr<ComputeBackend> create_backend(const BackendRequest& req, std::string* log) {
    std::vector<std::string> errors;
    std::vector<AdapterInfo> all = enumerate_adapters(&errors);
    std::ostringstream lg;
    for (auto& e : errors) lg << "note: " << e << "\n";
    BackendKind want{};
    const bool anyBackend = req.backend.empty() || req.backend == "auto";
    if (!anyBackend && !parse_backend(req.backend, want)) throw std::runtime_error("unknown backend '" + req.backend + "' (auto|cpu|vulkan|dx11)");

    std::vector<AdapterInfo> cand;
    for (auto& a : all)
        if ((anyBackend ? a.backend != BackendKind::Cpu : a.backend == want) && adapter_matches(a, req.adapter)) cand.push_back(a);

    // Software adapters are only ever used when explicitly allowed; a match that is software-only
    // is reported, never silently substituted.
    std::vector<AdapterInfo> ranked = (anyBackend || want != BackendKind::Cpu) ? rank_adapters(cand, req.allow_software) : cand;
    if (ranked.empty()) {
        std::ostringstream m;
        m << "no " << (anyBackend ? "GPU" : to_string(want)) << " adapter matches '" << req.adapter << "'";
        bool soft = std::any_of(cand.begin(), cand.end(), [](const AdapterInfo& a) { return a.software; });
        if (soft && !req.allow_software) m << " (only software adapters matched; refusing software fallback without --allow-software)";
        m << ". Adapters found:";
        for (auto& a : all) m << "\n  " << describe(a);
        for (auto& e : errors) m << "\n  " << e;
        throw std::runtime_error(m.str());
    }
    const AdapterInfo& pick = ranked.front();
    lg << "selected " << describe(pick) << " (backend=" << req.backend << ", adapter=" << req.adapter << ")\n";
    if (log) *log = lg.str();
    switch (pick.backend) {
#ifdef BC_HAVE_DX11
    case BackendKind::Dx11: return dx11_create(pick, req);
#endif
#ifdef BC_HAVE_VULKAN
    case BackendKind::Vulkan: return vulkan_create(pick, req);
#endif
    case BackendKind::Cpu: return cpu_create(pick, req);
    default: throw std::runtime_error("backend not compiled in");
    }
}

}  // namespace bc
