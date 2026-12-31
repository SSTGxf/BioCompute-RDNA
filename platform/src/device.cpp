#include "internal.hpp"

#include <cstdlib>
#include <sstream>

namespace bc {

const char* device_kind_name(DeviceKind kind) {
    return kind == DeviceKind::CPU ? "cpu" : "vulkan";
}

Device Device::parse(const std::string& text) {
    std::string kind = text, idx;
    auto colon = text.find(':');
    if (colon != std::string::npos) {
        kind = text.substr(0, colon);
        idx = text.substr(colon + 1);
    }
    int index = 0;
    if (!idx.empty()) {
        size_t used = 0;
        try {
            index = std::stoi(idx, &used);
        } catch (...) {
            used = 0;
        }
        BC_CHECK(used == idx.size() && index >= 0, InvalidArgument, "invalid device index in '" + text + "'");
    }
    if (kind == "cpu") return Device(DeviceKind::CPU, index);
    if (kind == "gpu" || kind == "vulkan" || kind == "vk") return Device(DeviceKind::Vulkan, index);
    fail(ErrorCode::InvalidArgument, "unknown device '" + text + "' (expected cpu, cpu:N, gpu:N or vulkan:N)");
}

std::string Device::str() const {
    return std::string(kind == DeviceKind::CPU ? "cpu" : "gpu") + ":" + std::to_string(index);
}

Device cpu() { return Device(DeviceKind::CPU, 0); }

std::string Capabilities::to_json() const {
    std::ostringstream o;
    o << "{\"name\":\"" << json_escape(name) << "\",\"api\":\"" << json_escape(api)
      << "\",\"driver\":\"" << json_escape(driver) << "\",\"profile\":\"" << json_escape(profile)
      << "\",\"vendor_id\":" << vendor_id << ",\"device_id\":" << device_id
      << ",\"memory_bytes\":" << memory_bytes << ",\"max_allocation_bytes\":" << max_allocation_bytes
      << ",\"subgroup_size\":" << subgroup_size << ",\"compute_units\":" << compute_units
      << ",\"software\":" << (software ? "true" : "false")
      << ",\"unified_memory\":" << (unified_memory ? "true" : "false")
      << ",\"timestamps\":" << (timestamps ? "true" : "false")
      << ",\"fp16_storage\":" << (fp16_storage ? "true" : "false")
      << ",\"fp16_compute\":" << (fp16_compute ? "true" : "false")
      << ",\"fp64_compute\":" << (fp64_compute ? "true" : "false")
      << ",\"int8_compute\":" << (int8_compute ? "true" : "false") << "}";
    return o.str();
}

std::string BackendStats::to_json() const {
    std::ostringstream o;
    o << "{\"allocations\":" << allocations << ",\"cache_hits\":" << cache_hits
      << ",\"bytes_in_use\":" << bytes_in_use << ",\"peak_bytes\":" << peak_bytes
      << ",\"bytes_cached\":" << bytes_cached << ",\"uploads\":" << uploads << ",\"downloads\":" << downloads
      << ",\"upload_bytes\":" << upload_bytes << ",\"download_bytes\":" << download_bytes
      << ",\"submissions\":" << submissions << ",\"dispatches\":" << dispatches
      << ",\"fallbacks\":" << fallbacks << ",\"gpu_ms\":" << gpu_ms << ",\"ops\":{";
    bool first = true;
    for (const auto& [name, s] : ops) {
        o << (first ? "" : ",") << "\"" << json_escape(name) << "\":{\"calls\":" << s.calls
          << ",\"host_ms\":" << s.host_ms << "}";
        first = false;
    }
    o << "}}";
    return o.str();
}

void Backend::register_kernel(const std::string& name, const std::vector<uint32_t>&) {
    fail(ErrorCode::Unsupported, "backend " + device().str() + " cannot compile raw kernel '" + name + "'");
}
bool Backend::has_kernel(const std::string&) const { return false; }
void Backend::dispatch(const std::string& name, const std::vector<const Buffer*>&, const void*, size_t,
                       uint32_t, uint32_t, uint32_t) {
    fail(ErrorCode::Unsupported, "backend " + device().str() + " cannot dispatch raw kernel '" + name + "'");
}

BackendStats Backend::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

void Backend::reset_stats() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    auto in_use = stats_.bytes_in_use, cached = stats_.bytes_cached;
    stats_ = BackendStats();
    stats_.bytes_in_use = in_use;
    stats_.peak_bytes = in_use;
    stats_.bytes_cached = cached;
}

void Backend::mark_lost(const std::string& reason) {
    lost_ = true;
    lost_reason_ = reason;
}

void Backend::ensure_healthy() const {
    if (lost_)
        fail(ErrorCode::DeviceLost, "device " + device().str() + " is lost (" + lost_reason_ +
                                        "); call reset_device() and recreate its tensors");
}

void Backend::record_op(const std::string& op, double ms) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    auto& s = stats_.ops[op];
    ++s.calls;
    s.host_ms += ms;
}

void Backend::record_fallback() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    ++stats_.fallbacks;
}

// ---- registry ----------------------------------------------------------------
namespace {
std::mutex registry_mutex;
std::map<Device, std::shared_ptr<Backend>>& backends() {
    static std::map<Device, std::shared_ptr<Backend>> map;
    return map;
}
Device& default_device_ref() {
    static Device d = [] {
        const char* env = std::getenv("BIOCOMPUTE_DEFAULT_DEVICE");
        return env ? Device::parse(env) : cpu();
    }();
    return d;
}
}  // namespace

std::vector<Device> enumerate_devices() {
    std::vector<Device> out{cpu()};
    std::string reason;
    for (const auto& s : detail::vulkan_enumerate(&reason)) out.emplace_back(DeviceKind::Vulkan, s.index);
    return out;
}

std::shared_ptr<Backend> get_backend(const Device& device) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto& map = backends();
    auto it = map.find(device);
    if (it != map.end()) return it->second;
    std::shared_ptr<Backend> b;
    if (device.kind == DeviceKind::CPU) {
        BC_CHECK(device.index < kMaxLogicalCpuDevices, InvalidArgument,
                 "logical CPU device index must be < " + std::to_string(kMaxLogicalCpuDevices));
        b = detail::create_cpu_backend(device.index);
    } else {
        b = detail::create_vulkan_backend(device.index);
    }
    map[device] = b;
    return b;
}

void reset_device(const Device& device) {
    std::shared_ptr<Backend> old;
    {
        std::lock_guard<std::mutex> lock(registry_mutex);
        auto it = backends().find(device);
        if (it == backends().end()) return;
        old = it->second;
        backends().erase(it);
    }
    if (old && old->healthy()) {
        try { old->synchronize(); } catch (...) {}
    }
}

bool vulkan_available(std::string* reason) {
    std::string r;
    bool ok = !detail::vulkan_enumerate(&r).empty();
    if (reason) *reason = ok ? "" : r;
    return ok;
}

std::string devices_json() {
    std::ostringstream o;
    o << "{\"biocompute\":\"" << kVersion << "\",\"abi\":" << kAbiVersion << ",\"devices\":[";
    o << "{\"device\":\"cpu:0\",\"kind\":\"cpu\",\"capabilities\":"
      << get_backend(cpu())->capabilities().to_json() << "}";
    std::string reason;
    for (const auto& s : detail::vulkan_enumerate(&reason)) {
        o << ",{\"device\":\"gpu:" << s.index << "\",\"kind\":\"vulkan\",\"capabilities\":" << s.caps.to_json() << "}";
    }
    o << "],\"vulkan_status\":\"" << json_escape(reason.empty() ? "available" : reason) << "\"}";
    return o.str();
}

void set_default_device(const Device& device) { default_device_ref() = device; }
Device default_device() { return default_device_ref(); }

}  // namespace bc
