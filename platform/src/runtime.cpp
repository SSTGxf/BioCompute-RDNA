// Dispatcher, operation registry, autograd engine and graph tracing.
#include "internal.hpp"
#include "biocompute/graph.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace bc {

// ---- registry ------------------------------------------------------------------
namespace detail {
OpRegistry& raw_registry() {
    static OpRegistry r;
    return r;
}
Device& kernel_device() {
    thread_local Device d = cpu();
    return d;
}
}  // namespace detail

OpRegistry& registry() {
    detail::ensure_ops_registered();
    return detail::raw_registry();
}

void OpRegistry::define(OpSchema schema) {
    BC_CHECK(!schema.name.empty(), InvalidArgument, "operation needs a name");
    auto it = ops_.find(schema.name);
    if (it != ops_.end()) {
        // Preserve kernels registered before the schema was redefined.
        auto kernels = it->second.kernels;
        for (auto& [k, fn] : kernels)
            if (!schema.kernels.count(k)) schema.kernels[k] = fn;
    }
    ops_[schema.name] = std::move(schema);
}

void OpRegistry::set_kernel(const std::string& op, DeviceKind kind, KernelFn fn) {
    auto it = ops_.find(op);
    BC_CHECK(it != ops_.end(), InvalidArgument, "cannot register kernel for unknown op '" + op + "'");
    it->second.kernels[kind] = std::move(fn);
}

void OpRegistry::set_backward(const std::string& op, BackwardFn fn) {
    auto it = ops_.find(op);
    BC_CHECK(it != ops_.end(), InvalidArgument, "cannot register backward for unknown op '" + op + "'");
    it->second.backward = std::move(fn);
}

const OpSchema& OpRegistry::find(const std::string& op) const {
    auto it = ops_.find(op);
    BC_CHECK(it != ops_.end(), InvalidArgument, "unknown operation '" + op + "'");
    return it->second;
}

bool OpRegistry::contains(const std::string& op) const { return ops_.count(op) != 0; }

std::vector<std::string> OpRegistry::names() const {
    std::vector<std::string> out;
    for (const auto& [k, v] : ops_) out.push_back(k);
    return out;
}

std::string OpRegistry::to_json() const {
    std::ostringstream o;
    o << "[";
    bool first = true;
    for (const auto& [name, s] : ops_) {
        o << (first ? "" : ",") << "{\"name\":\"" << json_escape(name) << "\",\"inputs\":" << s.num_inputs
          << ",\"outputs\":" << s.num_outputs << ",\"differentiable\":" << (s.backward || s.composite ? "true" : "false")
          << ",\"composite\":" << (s.composite ? "true" : "false") << ",\"mutating\":"
          << (s.mutated_inputs.empty() ? "false" : "true") << ",\"kernels\":[";
        bool f2 = true;
        if (s.generic) { o << "\"generic\""; f2 = false; }
        for (const auto& [k, fn] : s.kernels) {
            o << (f2 ? "" : ",") << "\"" << device_kind_name(k) << "\"";
            f2 = false;
        }
        o << "],\"doc\":\"" << json_escape(s.doc) << "\"}";
        first = false;
    }
    o << "]";
    return o.str();
}

// ---- providers & policy --------------------------------------------------------
namespace {
std::mutex provider_mutex;
std::map<DeviceKind, std::vector<std::shared_ptr<AccelerationProvider>>>& providers() {
    static std::map<DeviceKind, std::vector<std::shared_ptr<AccelerationProvider>>> p;
    return p;
}
FallbackPolicy& policy_ref() {
    static FallbackPolicy p = [] {
        const char* env = std::getenv("BIOCOMPUTE_FALLBACK");
        if (!env) return FallbackPolicy::Allow;
        std::string v = env;
        if (v == "error") return FallbackPolicy::Error;
        if (v == "warn") return FallbackPolicy::Warn;
        return FallbackPolicy::Allow;
    }();
    return p;
}
thread_local bool grad_mode = true;
}  // namespace

void register_provider(DeviceKind kind, std::shared_ptr<AccelerationProvider> provider) {
    BC_CHECK(provider != nullptr, InvalidArgument, "null acceleration provider");
    std::lock_guard<std::mutex> lock(provider_mutex);
    providers()[kind].push_back(std::move(provider));
}
void clear_providers() {
    std::lock_guard<std::mutex> lock(provider_mutex);
    providers().clear();
}
std::vector<std::string> provider_names() {
    std::lock_guard<std::mutex> lock(provider_mutex);
    std::vector<std::string> out;
    for (auto& [k, list] : providers())
        for (auto& p : list) out.push_back(std::string(device_kind_name(k)) + ":" + p->name() + "@" + p->version());
    return out;
}

void set_fallback_policy(FallbackPolicy p) { policy_ref() = p; }
FallbackPolicy fallback_policy() { return policy_ref(); }

bool grad_enabled() { return grad_mode; }
void set_grad_enabled(bool e) { grad_mode = e; }
NoGradGuard::NoGradGuard() : previous_(grad_mode) { grad_mode = false; }
NoGradGuard::~NoGradGuard() { grad_mode = previous_; }

namespace detail {
int& dispatch_depth() {
    thread_local int depth = 0;
    return depth;
}

// Raw transfer outside of autograd and the dispatcher's tracing.
Tensor transfer(const Tensor& t, const Device& target) {
    if (!t.defined() || t.device() == target) return t;
    size_t es = dtype_size(t.dtype());
    std::vector<uint8_t> host(t.nbytes());
    if (t.is_contiguous()) {
        if (!host.empty()) t.backend().read(*t.storage()->buffer, size_t(t.offset()) * es, host.data(), host.size());
    } else {
        std::vector<uint8_t> all(t.storage()->bytes);
        t.backend().read(*t.storage()->buffer, 0, all.data(), all.size());
        StridedIndexer ix(t.shape(), {&t});
        int64_t n = t.numel();
        for (int64_t i = 0; i < n; ++i) {
            int64_t off;
            ix.offsets_at(i, &off);
            std::memcpy(host.data() + size_t(i) * es, all.data() + size_t(off) * es, es);
        }
    }
    Tensor out = empty(t.shape(), TensorOptions(target).with_dtype(t.dtype()));
    if (!host.empty()) out.copy_from_host(host.data(), host.size());
    return out;
}
}  // namespace detail

// ---- dispatcher -----------------------------------------------------------------
namespace {

struct DepthGuard {
    DepthGuard() { ++detail::dispatch_depth(); }
    ~DepthGuard() { --detail::dispatch_depth(); }
};

std::set<std::string>& warned_ops() {
    static std::set<std::string> s;
    return s;
}

std::vector<Tensor> run_kernel(const OpSchema& s, std::vector<Tensor> inputs, const Attrs& attrs, Backend& backend);

std::vector<Tensor> fallback_to_cpu(const OpSchema& s, const std::vector<Tensor>& inputs, const Attrs& attrs,
                                    Backend& backend, const std::string& reason) {
    Device dev = backend.device();
    BC_CHECK(dev.kind != DeviceKind::CPU, Unsupported,
             "operation '" + s.name + "' has no usable CPU kernel" + (reason.empty() ? "" : ": " + reason));
    auto policy = fallback_policy();
    if (policy == FallbackPolicy::Error)
        fail(ErrorCode::Unsupported, "operation '" + s.name + "' is not supported on " + dev.str() +
                                         (reason.empty() ? "" : " (" + reason + ")") + " and CPU fallback is disabled");
    if (policy == FallbackPolicy::Warn && warned_ops().insert(s.name + "@" + dev.str()).second)
        std::cerr << "[biocompute] CPU fallback for '" << s.name << "' on " << dev.str()
                  << (reason.empty() ? "" : ": " + reason) << "\n";
    backend.record_fallback();
    std::vector<Tensor> host_inputs;
    for (const auto& t : inputs) host_inputs.push_back(detail::transfer(t, cpu()));
    auto cpu_backend = get_backend(cpu());
    auto outs = run_kernel(s, host_inputs, attrs, *cpu_backend);
    for (int idx : s.mutated_inputs) {
        const Tensor& orig = inputs[size_t(idx)];
        const Tensor& changed = host_inputs[size_t(idx)];
        if (!orig.defined()) continue;
        Tensor back = detail::transfer(changed, dev);
        if (orig.is_contiguous()) {
            auto bytes = back.to_bytes();
            orig.backend().write(*orig.storage()->buffer, size_t(orig.offset()) * dtype_size(orig.dtype()), bytes.data(),
                                 bytes.size());
            ++orig.storage()->version;
        } else {
            NoGradGuard ng;
            copy_(orig, back);
        }
    }
    for (auto& o : outs) o = detail::transfer(o, dev);
    return outs;
}

std::vector<Tensor> run_kernel(const OpSchema& s, std::vector<Tensor> inputs, const Attrs& attrs, Backend& backend) {
    DeviceKind kind = backend.device().kind;

    // 1. Acceleration providers (Apex Tech and friends).
    std::vector<std::shared_ptr<AccelerationProvider>> provs;
    {
        std::lock_guard<std::mutex> lock(provider_mutex);
        auto it = providers().find(kind);
        if (it != providers().end()) provs = it->second;
    }
    for (auto& p : provs) {
        if (p->accepts(s.name, inputs, attrs)) {
            double t0 = detail::now_ms();
            auto outs = p->run(s.name, inputs, attrs);
            backend.record_op(s.name + "@" + p->name(), detail::now_ms() - t0);
            return outs;
        }
    }

    // 2. Precision promotion for F16 storage without F16 arithmetic.
    bool has_f16 = false, has_f64 = false;
    for (const auto& t : inputs) {
        if (!t.defined()) continue;
        has_f16 |= t.dtype() == DType::F16;
        has_f64 |= t.dtype() == DType::F64;
    }
    if (s.float_compute && has_f16 && !backend.supports_dtype(DType::F16, true)) {
        std::vector<Tensor> promoted = inputs;
        for (auto& t : promoted)
            if (t.defined() && t.dtype() == DType::F16) t = call1("cast", {t}, Attrs().i("dtype", int64_t(DType::F32)));
        auto outs = run_kernel(s, promoted, attrs, backend);
        for (int idx : s.mutated_inputs) {
            const Tensor& orig = inputs[size_t(idx)];
            if (orig.defined() && orig.dtype() == DType::F16) {
                NoGradGuard ng;
                copy_(orig, promoted[size_t(idx)]);
            }
        }
        for (auto& o : outs)
            if (o.defined() && o.dtype() == DType::F32) o = call1("cast", {o}, Attrs().i("dtype", int64_t(DType::F16)));
        return outs;
    }

    // 3. Layout requirements.
    if (s.requires_contiguous) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto& t = inputs[i];
            if (!t.defined() || t.is_contiguous()) continue;
            bool mutated = std::find(s.mutated_inputs.begin(), s.mutated_inputs.end(), int(i)) != s.mutated_inputs.end();
            BC_CHECK(!mutated, InvalidArgument, "in-place operation '" + s.name + "' requires a contiguous target");
            t = t.contiguous();
        }
    }

    // 4. Backend kernel with capability fallback.
    std::string reason;
    if (has_f64 && !backend.supports_dtype(DType::F64, true)) {
        reason = "float64 arithmetic not supported by this device";
    } else {
        auto it = s.kernels.find(kind);
        if (it != s.kernels.end()) {
            try {
                struct KernelDeviceGuard {
                    Device prev;
                    explicit KernelDeviceGuard(const Device& d) : prev(detail::kernel_device()) { detail::kernel_device() = d; }
                    ~KernelDeviceGuard() { detail::kernel_device() = prev; }
                } guard(backend.device());
                double t0 = detail::now_ms();
                auto outs = it->second(inputs, attrs);
                backend.record_op(s.name, detail::now_ms() - t0);
                return outs;
            } catch (const Error& e) {
                if (e.code() != ErrorCode::Unsupported) throw;
                reason = e.what();
            }
        } else {
            reason = "no " + std::string(device_kind_name(kind)) + " kernel registered";
        }
    }
    return fallback_to_cpu(s, inputs, attrs, backend, reason);
}

bool any_requires_grad(const std::vector<Tensor>& inputs) {
    for (const auto& t : inputs)
        if (t.defined() && t.requires_grad()) return true;
    return false;
}

uint64_t next_sequence() {
    static std::atomic<uint64_t> seq{0};
    return ++seq;
}

}  // namespace

std::vector<Tensor> call(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs) {
    const OpSchema& s = registry().find(op);
    BC_CHECK(s.num_inputs < 0 || int(inputs.size()) == s.num_inputs, InvalidArgument,
             "operation '" + op + "' expects " + std::to_string(s.num_inputs) + " inputs, got " +
                 std::to_string(inputs.size()));
    DepthGuard depth;
    const Tensor* first = nullptr;
    for (const auto& t : inputs) {
        if (!t.defined()) continue;
        if (!first) first = &t;
        else
            BC_CHECK(t.device() == first->device(), DeviceMismatch,
                     "operation '" + op + "' received tensors on " + first->device().str() + " and " +
                         t.device().str() + "; move them to one device with .to()");
    }
    BC_CHECK(first != nullptr, InvalidArgument, "operation '" + op + "' requires at least one defined input");
    Backend& backend = first->backend();
    backend.ensure_healthy();

    for (int idx : s.mutated_inputs) {
        const Tensor& t = inputs[size_t(idx)];
        BC_CHECK(!(grad_enabled() && t.defined() && t.requires_grad()), InvalidArgument,
                 "in-place operation '" + op + "' on a tensor that requires grad; wrap it in NoGradGuard / no_grad()");
    }

    std::vector<Tensor> outs;
    if (s.generic) {
        outs = s.generic(inputs, attrs);
    } else {
        outs = run_kernel(s, inputs, attrs, backend);
    }
    for (int idx : s.mutated_inputs)
        if (inputs[size_t(idx)].defined()) ++inputs[size_t(idx)].storage()->version;
    // A kernel may hand an input straight back (e.g. a no-op cast); give the
    // output its own identity so autograd metadata never aliases the input.
    for (auto& o : outs) {
        if (!o.defined()) continue;
        for (const auto& t : inputs)
            if (t.defined() && t.impl() == o.impl()) { o = detail::alias(o); break; }
    }

    // Autograd recording.
    if (!s.composite && s.mutated_inputs.empty() && grad_enabled() && any_requires_grad(inputs)) {
        bool differentiable = false;
        for (int i = 0; i < std::min<int>(s.differentiable_outputs, int(outs.size())); ++i)
            differentiable |= outs[size_t(i)].defined() && is_floating(outs[size_t(i)].dtype());
        if (differentiable) {
            BC_CHECK(bool(s.backward), Unsupported, "operation '" + op + "' is not differentiable");
            auto node = std::make_shared<Node>();
            node->op = op;
            node->attrs = attrs;
            node->backward = s.backward;
            node->num_outputs = int(outs.size());
            node->sequence = next_sequence();
            for (const auto& t : inputs) {
                node->input_shapes.push_back(t.defined() ? t.shape() : Shape{});
                node->input_dtypes.push_back(t.defined() ? t.dtype() : DType::F32);
                node->saved_inputs.push_back(s.save_inputs ? detail::alias(t) : Tensor());
                bool needs = t.defined() && t.requires_grad();
                node->needs_input_grad.push_back(needs);
                Edge e;
                if (needs) {
                    if (t.grad_fn()) {
                        e.node = t.grad_fn();
                        e.output_nr = t.impl()->meta->output_nr;
                    } else {
                        e.leaf = t.impl();
                    }
                }
                node->next.push_back(e);
            }
            for (size_t i = 0; i < outs.size(); ++i) {
                node->saved_outputs.push_back(s.save_outputs ? detail::alias(outs[i]) : Tensor());
                node->outputs.push_back(outs[i].defined() ? std::weak_ptr<TensorImpl>(outs[i].impl())
                                                          : std::weak_ptr<TensorImpl>());
                if (int(i) < s.differentiable_outputs && outs[i].defined() && is_floating(outs[i].dtype())) {
                    // Views share storage but each output owns fresh autograd metadata.
                    auto impl = outs[i].impl();
                    impl->meta = std::make_shared<AutogradMeta>();
                    impl->meta->requires_grad = true;
                    impl->meta->grad_fn = node;
                    impl->meta->output_nr = int(i);
                }
            }
        }
    }

    if (detail::dispatch_depth() == 1) {
        if (auto* tracer = active_tracer()) tracer_record(tracer, op, inputs, attrs, outs);
    }
    return outs;
}

Tensor call1(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs) {
    auto outs = call(op, inputs, attrs);
    BC_CHECK(!outs.empty(), Internal, "operation '" + op + "' produced no outputs");
    return outs[0];
}

// ---- autograd engine ----------------------------------------------------------------
void Node::release() {
    saved_inputs.clear();
    saved_outputs.clear();
    released = true;
}

namespace {

struct Capture {
    std::unordered_map<TensorImpl*, Tensor*> leaves;
    std::map<std::pair<Node*, int>, Tensor*> nonleaves;
    bool accumulate_into_leaves = true;
};

Tensor accumulate(const Tensor& a, const Tensor& b) {
    if (!a.defined()) return b;
    if (!b.defined()) return a;
    return add(a, b);
}

void engine(const std::vector<Tensor>& roots, const std::vector<Tensor>& grads, const BackwardOptions& options,
            Capture* capture) {
    BC_CHECK(roots.size() == grads.size(), InvalidArgument, "backward: roots and grads differ in length");
    NoGradGuard guard;

    std::unordered_map<Node*, std::vector<Tensor>> pending;
    std::unordered_map<Node*, int> deps;
    std::unordered_map<Node*, std::shared_ptr<Node>> keep;
    std::unordered_set<Storage*> assigned_storage;

    auto deliver_leaf = [&](const std::shared_ptr<TensorImpl>& leaf, Tensor g) {
        if (!leaf || !g.defined()) return;
        if (capture) {
            auto it = capture->leaves.find(leaf.get());
            if (it != capture->leaves.end()) *it->second = accumulate(*it->second, g);
            if (!capture->accumulate_into_leaves) return;
        }
        if (!leaf->meta || !leaf->meta->requires_grad) return;
        if (g.dtype() != leaf->dtype) g = g.to(leaf->dtype);
        if (!g.is_contiguous()) g = g.contiguous();
        if (leaf->meta->grad) {
            leaf->meta->grad = add(Tensor(leaf->meta->grad), g).impl();
        } else {
            // Never let two leaves (or a leaf and the caller) share one gradient buffer:
            // optimizers and clipping update gradients in place.
            if (!assigned_storage.insert(g.storage().get()).second) g = g.clone();
            Tensor owned = detail::alias(g);
            leaf->meta->grad = owned.impl();
        }
    };

    // Seed.
    std::vector<std::shared_ptr<Node>> starts;
    for (size_t i = 0; i < roots.size(); ++i) {
        const Tensor& r = roots[i];
        BC_CHECK(r.defined(), InvalidArgument, "backward on an undefined tensor");
        BC_CHECK(r.requires_grad(), InvalidArgument,
                 "tensor does not require grad and has no grad_fn; nothing to differentiate");
        Tensor g = grads[i];
        if (!g.defined()) {
            BC_CHECK(r.numel() == 1, InvalidArgument,
                     "backward without an explicit gradient requires a single-element output, got " +
                         shape_str(r.shape()));
            g = ones(r.shape(), TensorOptions(r.device()).with_dtype(r.dtype()));
        }
        BC_CHECK(g.shape() == r.shape(), ShapeMismatch, "gradient shape " + shape_str(g.shape()) +
                                                            " does not match output shape " + shape_str(r.shape()));
        if (!r.grad_fn()) {
            deliver_leaf(r.impl(), g);
            continue;
        }
        auto node = r.grad_fn();
        BC_CHECK(!node->released, InvalidArgument,
                 "trying to backward through the graph a second time; pass retain_graph=true the first time");
        auto& slot = pending[node.get()];
        slot.resize(size_t(node->num_outputs));
        slot[size_t(r.impl()->meta->output_nr)] = accumulate(slot[size_t(r.impl()->meta->output_nr)], g);
        starts.push_back(node);
    }

    // Dependency counting over the reachable graph.
    std::vector<std::shared_ptr<Node>> stack = starts;
    std::unordered_set<Node*> seen;
    for (auto& s : starts) keep[s.get()] = s;
    while (!stack.empty()) {
        auto n = stack.back();
        stack.pop_back();
        if (!seen.insert(n.get()).second) continue;
        for (auto& e : n->next) {
            if (!e.node) continue;
            ++deps[e.node.get()];
            keep[e.node.get()] = e.node;
            stack.push_back(e.node);
        }
    }

    auto cmp = [](const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) { return a->sequence < b->sequence; };
    std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>, decltype(cmp)> ready(cmp);
    std::unordered_set<Node*> queued;
    for (auto& s : starts)
        if (deps[s.get()] == 0 && queued.insert(s.get()).second) ready.push(s);

    while (!ready.empty()) {
        auto node = ready.top();
        ready.pop();
        BC_CHECK(!node->released, InvalidArgument,
                 "trying to backward through the graph a second time; pass retain_graph=true the first time");
        std::vector<Tensor> gout = std::move(pending[node.get()]);
        pending.erase(node.get());
        gout.resize(size_t(node->num_outputs));

        for (int i = 0; i < node->num_outputs; ++i) {
            if (!gout[size_t(i)].defined()) continue;
            if (capture) {
                auto it = capture->nonleaves.find({node.get(), i});
                if (it != capture->nonleaves.end()) *it->second = accumulate(*it->second, gout[size_t(i)]);
            }
            if (auto out = node->outputs[size_t(i)].lock()) {
                if (out->meta && out->meta->retain_grad && (!capture || capture->accumulate_into_leaves)) {
                    Tensor g = gout[size_t(i)].contiguous();
                    out->meta->grad = out->meta->grad ? add(Tensor(out->meta->grad), g).impl() : g.clone().impl();
                }
            }
        }

        bool any = std::any_of(gout.begin(), gout.end(), [](const Tensor& t) { return t.defined(); });
        std::vector<Tensor> gin;
        if (any) {
            GradContext ctx{node->saved_inputs, node->saved_outputs, gout, node->attrs, node->needs_input_grad};
            gin = node->backward(ctx);
            BC_CHECK(gin.size() == node->next.size(), Internal,
                     "backward of '" + node->op + "' returned " + std::to_string(gin.size()) + " gradients for " +
                         std::to_string(node->next.size()) + " inputs");
        } else {
            gin.resize(node->next.size());
        }

        for (size_t i = 0; i < node->next.size(); ++i) {
            const Edge& e = node->next[i];
            if (!e.valid()) continue;
            Tensor g = node->needs_input_grad[i] ? gin[i] : Tensor();
            if (g.defined()) {
                BC_CHECK(g.shape() == node->input_shapes[i], Internal,
                         "backward of '" + node->op + "' produced gradient " + shape_str(g.shape()) + " for input " +
                             std::to_string(i) + " of shape " + shape_str(node->input_shapes[i]));
                if (g.dtype() != node->input_dtypes[i]) g = g.to(node->input_dtypes[i]);
            }
            if (e.leaf) {
                deliver_leaf(e.leaf, g);
            } else {
                auto& slot = pending[e.node.get()];
                slot.resize(size_t(e.node->num_outputs));
                if (g.defined()) slot[size_t(e.output_nr)] = accumulate(slot[size_t(e.output_nr)], g);
                if (--deps[e.node.get()] == 0 && queued.insert(e.node.get()).second) ready.push(e.node);
            }
        }
        if (!options.retain_graph) node->release();
    }
}

}  // namespace

void run_backward(const std::vector<Tensor>& roots, const std::vector<Tensor>& grads, const BackwardOptions& options) {
    engine(roots, grads, options, nullptr);
}

std::vector<Tensor> grad(const std::vector<Tensor>& outputs, const std::vector<Tensor>& inputs,
                         const std::vector<Tensor>& grad_outputs, bool retain_graph) {
    std::vector<Tensor> results(inputs.size());
    Capture cap;
    cap.accumulate_into_leaves = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const Tensor& t = inputs[i];
        BC_CHECK(t.defined() && t.requires_grad(), InvalidArgument, "grad(): every input must require grad");
        if (t.grad_fn()) cap.nonleaves[{t.grad_fn().get(), t.impl()->meta->output_nr}] = &results[i];
        else cap.leaves[t.impl().get()] = &results[i];
    }
    std::vector<Tensor> seeds = grad_outputs;
    seeds.resize(outputs.size());
    BackwardOptions o;
    o.retain_graph = retain_graph;
    engine(outputs, seeds, o, &cap);
    for (size_t i = 0; i < inputs.size(); ++i)
        if (!results[i].defined()) results[i] = zeros(inputs[i].shape(), TensorOptions(inputs[i].device()).with_dtype(inputs[i].dtype()));
    return results;
}

GradcheckResult gradcheck(const std::function<Tensor(const std::vector<Tensor>&)>& fn,
                          const std::vector<Tensor>& inputs, double eps, double atol, double rtol) {
    GradcheckResult res;
    std::vector<Tensor> x;
    for (const auto& t : inputs) {
        Tensor c = detail::transfer(t.detach(), cpu());
        if (is_floating(c.dtype())) {
            c = c.to(DType::F64).clone();
            if (t.requires_grad()) c.set_requires_grad(true);
        } else {
            c = c.clone();
        }
        x.push_back(c);
    }
    Tensor out = fn(x);
    Rng rng(1234);
    std::vector<double> wv(static_cast<size_t>(out.numel()));
    for (auto& w : wv) w = double(rng.normal());
    Tensor w = from_vector(wv, out.shape(), TensorOptions(cpu()).with_dtype(DType::F64));
    auto scalarize = [&](const Tensor& o) { return sum(mul(o.to(DType::F64), w)); };
    std::vector<Tensor> diff_inputs;
    std::vector<size_t> which;
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i].requires_grad()) { diff_inputs.push_back(x[i]); which.push_back(i); }
    BC_CHECK(!diff_inputs.empty(), InvalidArgument, "gradcheck: no input requires grad");
    auto analytic = grad({scalarize(out)}, diff_inputs);
    std::ostringstream report;
    for (size_t k = 0; k < diff_inputs.size(); ++k) {
        Tensor xi = x[which[k]];
        auto base = xi.to_vector<double>();
        auto an = analytic[k].to_vector<double>();
        for (size_t j = 0; j < base.size(); ++j) {
            auto v = base;
            double fp, fm;
            {
                NoGradGuard ng;
                v[j] = base[j] + eps;
                xi.copy_from_host(v.data(), v.size() * 8);
                fp = scalarize(fn(x)).item();
                v[j] = base[j] - eps;
                xi.copy_from_host(v.data(), v.size() * 8);
                fm = scalarize(fn(x)).item();
                xi.copy_from_host(base.data(), base.size() * 8);
            }
            double num = (fp - fm) / (2 * eps);
            double err = std::abs(num - an[j]);
            double rel = err / std::max(1e-12, std::abs(num));
            res.max_abs_error = std::max(res.max_abs_error, err);
            if (std::abs(num) > atol) res.max_rel_error = std::max(res.max_rel_error, rel);
            if (!(err <= atol + rtol * std::abs(num))) {
                if (res.passed) report << "input " << which[k] << " element " << j << ": analytic " << an[j]
                                       << " numeric " << num << "; ";
                res.passed = false;
            }
        }
    }
    report << "max_abs_error=" << res.max_abs_error << " max_rel_error=" << res.max_rel_error;
    res.report = report.str();
    return res;
}

// ---- graph tracing ------------------------------------------------------------------
struct GraphTracer {
    Graph* graph = nullptr;
    std::unordered_map<TensorImpl*, int> ids;
    std::vector<Tensor> keep_alive;  // impl pointers stay unique while tracing
    int value(const Tensor& t, bool create_constant) {
        if (!t.defined()) return -1;
        auto it = ids.find(t.impl().get());
        if (it != ids.end()) return it->second;
        int id = graph->num_values_++;
        ids[t.impl().get()] = id;
        keep_alive.push_back(t);
        if (create_constant) graph->constants_[id] = t;
        return id;
    }
    void add_step(Graph::Step step) { graph->steps_.push_back(std::move(step)); }
};

namespace {
thread_local GraphTracer* current_tracer = nullptr;
}

GraphTracer* active_tracer() { return current_tracer; }

void tracer_record(GraphTracer* tracer, const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs,
                   const std::vector<Tensor>& outputs) {
    Graph::Step step;
    step.op = op;
    step.attrs = attrs;
    for (const auto& t : inputs) step.inputs.push_back(tracer->value(t, true));
    for (const auto& t : outputs) step.outputs.push_back(tracer->value(t, false));
    tracer->add_step(std::move(step));
}

Graph Graph::trace(const Fn& fn, const std::vector<Tensor>& example_inputs) {
    BC_CHECK(current_tracer == nullptr, InvalidArgument, "nested graph tracing is not supported");
    Graph g;
    GraphTracer tracer;
    tracer.graph = &g;
    for (const auto& t : example_inputs) g.input_ids_.push_back(tracer.value(t, false));
    current_tracer = &tracer;
    std::vector<Tensor> outs;
    try {
        outs = fn(example_inputs);
    } catch (...) {
        current_tracer = nullptr;
        throw;
    }
    current_tracer = nullptr;
    for (const auto& t : outs) {
        auto it = tracer.ids.find(t.impl().get());
        BC_CHECK(it != tracer.ids.end(), InvalidArgument,
                 "graph output was not produced by a traced operation or input");
        g.output_ids_.push_back(it->second);
    }
    return g;
}

std::vector<Tensor> Graph::run(const std::vector<Tensor>& inputs) const {
    BC_CHECK(inputs.size() == input_ids_.size(), InvalidArgument, "graph expects " + std::to_string(input_ids_.size()) +
                                                                     " inputs, got " + std::to_string(inputs.size()));
    std::vector<Tensor> values(static_cast<size_t>(num_values_));
    for (const auto& [id, t] : constants_) values[size_t(id)] = t;
    for (size_t i = 0; i < inputs.size(); ++i) values[size_t(input_ids_[i])] = inputs[i];
    for (const auto& step : steps_) {
        std::vector<Tensor> in;
        for (int id : step.inputs) in.push_back(id < 0 ? Tensor() : values[size_t(id)]);
        auto outs = call(step.op, in, step.attrs);
        BC_CHECK(outs.size() == step.outputs.size(), Internal, "graph replay output arity changed for " + step.op);
        for (size_t i = 0; i < outs.size(); ++i) values[size_t(step.outputs[i])] = outs[i];
    }
    std::vector<Tensor> result;
    for (int id : output_ids_) result.push_back(values[size_t(id)]);
    return result;
}

std::string Graph::to_json() const {
    std::ostringstream o;
    o << "{\"inputs\":[";
    for (size_t i = 0; i < input_ids_.size(); ++i) o << (i ? "," : "") << input_ids_[i];
    o << "],\"outputs\":[";
    for (size_t i = 0; i < output_ids_.size(); ++i) o << (i ? "," : "") << output_ids_[i];
    o << "],\"constants\":[";
    bool first = true;
    for (const auto& [id, t] : constants_) {
        o << (first ? "" : ",") << "{\"id\":" << id << ",\"shape\":\"" << shape_str(t.shape()) << "\",\"dtype\":\""
          << dtype_name(t.dtype()) << "\"}";
        first = false;
    }
    o << "],\"steps\":[";
    for (size_t i = 0; i < steps_.size(); ++i) {
        const auto& s = steps_[i];
        o << (i ? "," : "") << "{\"op\":\"" << json_escape(s.op) << "\",\"attrs\":\"" << json_escape(s.attrs.to_string())
          << "\",\"inputs\":[";
        for (size_t j = 0; j < s.inputs.size(); ++j) o << (j ? "," : "") << s.inputs[j];
        o << "],\"outputs\":[";
        for (size_t j = 0; j < s.outputs.size(); ++j) o << (j ? "," : "") << s.outputs[j];
        o << "]}";
    }
    o << "]}";
    return o.str();
}

}  // namespace bc
