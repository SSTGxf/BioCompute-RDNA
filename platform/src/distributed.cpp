#include "biocompute/distributed.hpp"

#include "internal.hpp"

#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>

namespace bc {
namespace dist {

std::vector<DeviceInfo> enumerate() {
    std::vector<DeviceInfo> out;
    std::string reason;
    out.push_back({cpu(), get_backend(cpu())->capabilities()});
    for (const auto& s : detail::vulkan_enumerate(&reason)) out.push_back({Device(DeviceKind::Vulkan, s.index), s.caps});
    return out;
}

std::string TransferModel::to_json() const {
    std::ostringstream o;
    o << "{\"h2d_gbps\":" << h2d_gbps << ",\"d2h_gbps\":" << d2h_gbps << ",\"latency_ms\":" << latency_ms
      << ",\"measured\":" << (measured ? "true" : "false") << "}";
    return o.str();
}

TransferModel probe_transfer(const Device& device, size_t bytes, int repeats) {
    TransferModel m;
    if (device.kind == DeviceKind::CPU) {
        m.h2d_gbps = m.d2h_gbps = 0;  // no transfer needed
        m.latency_ms = 0;
        m.measured = true;
        return m;
    }
    BC_CHECK(bytes >= 4 && repeats >= 1, InvalidArgument, "probe_transfer needs bytes >= 4 and repeats >= 1");
    std::vector<float> host(bytes / 4, 1.0f);
    auto backend = get_backend(device);
    Tensor t = empty({int64_t(host.size())}, TensorOptions(device));
    using Clock = std::chrono::steady_clock;
    double up = 1e30, down = 1e30, small = 1e30;
    std::vector<float> back(host.size());
    float one = 0;
    Tensor tiny = empty({1}, TensorOptions(device));
    for (int r = 0; r < repeats; ++r) {
        backend->synchronize();
        auto t0 = Clock::now();
        t.copy_from_host(host.data(), host.size() * 4);
        backend->synchronize();
        auto t1 = Clock::now();
        backend->read(*t.storage()->buffer, 0, back.data(), back.size() * 4);
        auto t2 = Clock::now();
        tiny.copy_from_host(&one, 4);
        backend->read(*tiny.storage()->buffer, 0, &one, 4);
        auto t3 = Clock::now();
        up = std::min(up, std::chrono::duration<double>(t1 - t0).count());
        down = std::min(down, std::chrono::duration<double>(t2 - t1).count());
        small = std::min(small, std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    m.h2d_gbps = double(bytes) / up / 1e9;
    m.d2h_gbps = double(bytes) / down / 1e9;
    m.latency_ms = small / 2;
    m.measured = true;
    return m;
}

double estimate_transfer_ms(size_t bytes, const Device& from, const Device& to, const TransferModel& m) {
    if (from == to) return 0;
    double gb = double(bytes) / 1e9;
    double ms = 0;
    if (from.kind != DeviceKind::CPU) ms += m.latency_ms + gb / std::max(m.d2h_gbps, 1e-9) * 1000;
    if (to.kind != DeviceKind::CPU) ms += m.latency_ms + gb / std::max(m.h2d_gbps, 1e-9) * 1000;
    return ms;
}

std::vector<int64_t> partition(int64_t total, const std::vector<double>& weights) {
    BC_CHECK(!weights.empty() && total >= 0, InvalidArgument, "partition needs weights and a non-negative total");
    double sum = 0;
    for (double w : weights) {
        BC_CHECK(w >= 0 && std::isfinite(w), InvalidArgument, "partition weights must be finite and >= 0");
        sum += w;
    }
    BC_CHECK(sum > 0, InvalidArgument, "partition weights must not all be zero");
    std::vector<int64_t> out(weights.size());
    std::vector<std::pair<double, size_t>> rem;
    int64_t used = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        double exact = double(total) * weights[i] / sum;
        out[i] = int64_t(std::floor(exact));
        used += out[i];
        rem.emplace_back(exact - double(out[i]), i);
    }
    std::stable_sort(rem.begin(), rem.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int64_t k = 0; k < total - used; ++k) ++out[rem[size_t(k) % rem.size()].second];
    return out;
}

Placement place_all(const nn::Module& model, const Device& device) {
    Placement p;
    for (const auto& [n, t] : model.named_parameters()) p[n] = device;
    return p;
}

void apply_placement(nn::Module& model, const Placement& plan) {
    for (const auto& [n, t] : model.named_parameters()) {
        auto it = plan.find(n);
        if (it == plan.end() || t.device() == it->second) continue;
        Tensor moved = detail::transfer(t.detach(), it->second);
        auto impl = t.impl();
        impl->storage = moved.storage();
        impl->strides = moved.strides();
        impl->offset = moved.offset();
        if (impl->meta) impl->meta->grad = nullptr;
    }
}

DataParallel::DataParallel(std::vector<std::shared_ptr<nn::Module>> replicas, std::vector<double> weights)
    : replicas_(std::move(replicas)), weights_(std::move(weights)) {
    BC_CHECK(!replicas_.empty(), InvalidArgument, "DataParallel needs at least one replica");
    if (weights_.empty()) weights_.assign(replicas_.size(), 1.0);
    BC_CHECK(weights_.size() == replicas_.size(), InvalidArgument, "one weight per replica required");
    size_t n = replicas_[0]->parameters().size();
    for (auto& r : replicas_)
        BC_CHECK(r->parameters().size() == n, InvalidArgument, "DataParallel replicas must share an architecture");
    broadcast_parameters();
}

void DataParallel::broadcast_parameters() {
    NoGradGuard ng;
    auto primary = replicas_[0]->parameters();
    for (size_t r = 1; r < replicas_.size(); ++r) {
        auto params = replicas_[r]->parameters();
        for (size_t i = 0; i < params.size(); ++i) copy_(params[i], primary[i]);
    }
}

double DataParallel::forward_backward(int64_t batch, const std::function<Tensor(size_t, int64_t, int64_t)>& loss_fn) {
    last_ = partition(batch, weights_);
    double total = 0;
    int64_t begin = 0;
    for (size_t r = 0; r < replicas_.size(); ++r) {
        int64_t n = last_[r];
        if (n == 0) continue;
        Tensor loss = loss_fn(r, begin, begin + n);
        // Weight each replica's mean loss by its share so the reduced gradient
        // equals the gradient of the full-batch mean.
        Tensor weighted = mul_scalar(loss, double(n) / double(batch));
        weighted.backward();
        total += loss.item() * double(n) / double(batch);
        begin += n;
    }
    reduce_gradients();
    return total;
}

void DataParallel::reduce_gradients() {
    NoGradGuard ng;
    auto primary = replicas_[0]->parameters();
    for (size_t r = 1; r < replicas_.size(); ++r) {
        auto params = replicas_[r]->parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            Tensor g = params[i].grad();
            if (!g.defined()) continue;
            Tensor moved = g.device() == primary[i].device() ? g : detail::transfer(g, primary[i].device());
            Tensor pg = primary[i].grad();
            primary[i].set_grad(pg.defined() ? add(pg, moved) : moved.clone());
            params[i].zero_grad();
        }
    }
}

}  // namespace dist
}  // namespace bc
