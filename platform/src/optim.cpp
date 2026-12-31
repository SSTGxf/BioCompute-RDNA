#include "biocompute/optim.hpp"

#include "internal.hpp"

#include <cmath>
#include <set>

namespace bc {
namespace optim {

void Optimizer::zero_grad() {
    for (auto& g : groups_)
        for (auto& p : g.params) p.zero_grad();
}

std::vector<Tensor> Optimizer::parameters() const {
    std::vector<Tensor> out;
    for (const auto& g : groups_) out.insert(out.end(), g.params.begin(), g.params.end());
    return out;
}

void Optimizer::load_state_tensors(const std::map<std::string, Tensor>&) {}

Json Optimizer::state_json() const {
    Json j = Json::object();
    j["name"] = name();
    j["lr"] = lr_;
    j["steps"] = steps_;
    return j;
}

void Optimizer::load_state_json(const Json& j) {
    BC_CHECK(j.get("name", std::string()) == name(), InvalidArgument,
             "checkpoint optimizer '" + j.get("name", std::string()) + "' does not match " + name());
    lr_ = j.get("lr", lr_);
    steps_ = j.get_int("steps", steps_);
}

namespace {
void check_params(const std::vector<ParamGroup>& groups) {
    std::set<TensorImpl*> seen;
    for (const auto& g : groups)
        for (const auto& p : g.params) {
            BC_CHECK(p.defined() && p.is_leaf() && is_floating(p.dtype()), InvalidArgument,
                     "optimizer parameters must be floating leaf tensors");
            BC_CHECK(seen.insert(p.impl().get()).second, InvalidArgument, "parameter appears twice in optimizer");
        }
}
}  // namespace

// ---- AdamW -------------------------------------------------------------------------------
AdamW::AdamW(std::vector<Tensor> params, AdamWOptions o) : AdamW(std::vector<ParamGroup>{{std::move(params), -1}}, o) {}

AdamW::AdamW(std::vector<ParamGroup> groups, AdamWOptions o) : options(o) {
    BC_CHECK(o.lr >= 0 && o.beta1 >= 0 && o.beta1 < 1 && o.beta2 >= 0 && o.beta2 < 1 && o.eps > 0 && o.weight_decay >= 0,
             InvalidArgument, "invalid AdamW hyperparameters");
    groups_ = std::move(groups);
    check_params(groups_);
    lr_ = o.lr;
}

void AdamW::ensure_state() {
    if (!m_.empty()) return;
    for (const auto& g : groups_)
        for (const auto& p : g.params) {
            m_.push_back(zeros(p.shape(), TensorOptions(p.device()).with_dtype(p.dtype())));
            v_.push_back(zeros(p.shape(), TensorOptions(p.device()).with_dtype(p.dtype())));
        }
}

void AdamW::step() {
    NoGradGuard ng;
    ensure_state();
    ++steps_;
    double bc1 = 1.0 - std::pow(options.beta1, double(steps_));
    double bc2 = 1.0 - std::pow(options.beta2, double(steps_));
    size_t i = 0;
    for (const auto& g : groups_) {
        double wd = g.weight_decay >= 0 ? g.weight_decay : options.weight_decay;
        for (const auto& p : g.params) {
            Tensor grad = p.grad();
            if (grad.defined()) {
                if (m_[i].device() != p.device()) {
                    m_[i] = m_[i].to(p.device());
                    v_[i] = v_[i].to(p.device());
                }
                call("adamw_", {p, grad, m_[i], v_[i]},
                     Attrs().f("lr", lr_).f("beta1", options.beta1).f("beta2", options.beta2).f("eps", options.eps)
                         .f("weight_decay", wd).f("bc1", bc1).f("bc2", bc2));
            }
            ++i;
        }
    }
}

std::vector<std::pair<std::string, Tensor>> AdamW::state_tensors() const {
    std::vector<std::pair<std::string, Tensor>> out;
    for (size_t i = 0; i < m_.size(); ++i) {
        out.emplace_back(std::to_string(i) + ".exp_avg", m_[i]);
        out.emplace_back(std::to_string(i) + ".exp_avg_sq", v_[i]);
    }
    return out;
}

void AdamW::load_state_tensors(const std::map<std::string, Tensor>& state) {
    if (state.empty()) return;
    ensure_state();
    NoGradGuard ng;
    for (size_t i = 0; i < m_.size(); ++i) {
        auto a = state.find(std::to_string(i) + ".exp_avg"), b = state.find(std::to_string(i) + ".exp_avg_sq");
        BC_CHECK(a != state.end() && b != state.end(), InvalidArgument, "checkpoint lacks AdamW state for parameter " +
                                                                           std::to_string(i));
        BC_CHECK(a->second.shape() == m_[i].shape(), ShapeMismatch, "AdamW state shape mismatch for parameter " +
                                                                        std::to_string(i));
        copy_(m_[i], a->second);
        copy_(v_[i], b->second);
    }
}

Json AdamW::state_json() const {
    Json j = Optimizer::state_json();
    j["beta1"] = options.beta1;
    j["beta2"] = options.beta2;
    j["eps"] = options.eps;
    j["weight_decay"] = options.weight_decay;
    return j;
}

void AdamW::load_state_json(const Json& j) {
    Optimizer::load_state_json(j);
    options.beta1 = j.get("beta1", options.beta1);
    options.beta2 = j.get("beta2", options.beta2);
    options.eps = j.get("eps", options.eps);
    options.weight_decay = j.get("weight_decay", options.weight_decay);
}

// ---- SGD ----------------------------------------------------------------------------------
SGD::SGD(std::vector<Tensor> params, SGDOptions o) : options(o) {
    BC_CHECK(o.lr >= 0 && o.momentum >= 0 && o.weight_decay >= 0, InvalidArgument, "invalid SGD hyperparameters");
    BC_CHECK(!o.nesterov || (o.momentum > 0 && o.dampening == 0), InvalidArgument,
             "Nesterov momentum requires momentum > 0 and zero dampening");
    groups_.push_back({std::move(params), -1});
    check_params(groups_);
    lr_ = o.lr;
}

void SGD::step() {
    NoGradGuard ng;
    ++steps_;
    auto& params = groups_[0].params;
    if (buf_.empty()) {
        buf_.resize(params.size());
        started_.assign(params.size(), false);
    }
    for (size_t i = 0; i < params.size(); ++i) {
        const Tensor& p = params[i];
        Tensor grad = p.grad();
        if (!grad.defined()) continue;
        if (options.momentum != 0 && !buf_[i].defined())
            buf_[i] = zeros(p.shape(), TensorOptions(p.device()).with_dtype(p.dtype()));
        call("sgd_", {p, grad, buf_[i]},
             Attrs().f("lr", lr_).f("momentum", options.momentum).f("dampening", options.dampening)
                 .f("weight_decay", options.weight_decay).i("nesterov", options.nesterov).i("first", !started_[i]));
        started_[i] = true;
    }
}

std::vector<std::pair<std::string, Tensor>> SGD::state_tensors() const {
    std::vector<std::pair<std::string, Tensor>> out;
    for (size_t i = 0; i < buf_.size(); ++i)
        if (buf_[i].defined()) out.emplace_back(std::to_string(i) + ".momentum_buffer", buf_[i]);
    return out;
}

void SGD::load_state_tensors(const std::map<std::string, Tensor>& state) {
    auto& params = groups_[0].params;
    buf_.assign(params.size(), Tensor());
    started_.assign(params.size(), false);
    for (size_t i = 0; i < params.size(); ++i) {
        auto it = state.find(std::to_string(i) + ".momentum_buffer");
        if (it == state.end()) continue;
        buf_[i] = it->second.to(params[i].device()).clone();
        started_[i] = true;
    }
}

Json SGD::state_json() const {
    Json j = Optimizer::state_json();
    j["momentum"] = options.momentum;
    j["weight_decay"] = options.weight_decay;
    return j;
}

std::vector<ParamGroup> decay_groups(const nn::Module& model, double weight_decay) {
    ParamGroup decay{{}, weight_decay}, no_decay{{}, 0.0};
    std::set<TensorImpl*> seen;
    for (const auto& [name, p] : model.named_parameters()) {
        if (!seen.insert(p.impl().get()).second) continue;
        (p.dim() < 2 ? no_decay : decay).params.push_back(p);
    }
    std::vector<ParamGroup> out;
    if (!decay.params.empty()) out.push_back(decay);
    if (!no_decay.params.empty()) out.push_back(no_decay);
    return out;
}

// ---- schedules ------------------------------------------------------------------------------
double StepLR::lr_at(int64_t step) const {
    return lr_ * std::pow(gamma_, double(step / std::max<int64_t>(step_size_, 1)));
}

// Matches BioLLM src/train.py lr_at(): lr * step / warmup during warmup, then
// cosine from lr to min_lr with progress clamped to 1.
double WarmupCosine::lr_at(int64_t step) const {
    if (step < warmup_) return base_ * double(step) / double(std::max<int64_t>(1, warmup_));
    double progress = double(step - warmup_) / double(std::max<int64_t>(total_ - warmup_, 1));
    progress = std::min(1.0, progress);
    return min_ + (base_ - min_) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
}

double LinearWarmup::lr_at(int64_t step) const {
    if (step < warmup_) return base_ * double(step) / double(std::max<int64_t>(1, warmup_));
    return base_;
}

// ---- clipping & scaling -----------------------------------------------------------------------
Tensor clip_grad_norm(const std::vector<Tensor>& params, double max_norm) {
    BC_CHECK(max_norm > 0, InvalidArgument, "max_norm must be positive");
    NoGradGuard ng;
    Tensor total;
    Device dev;
    for (const auto& p : params) {
        Tensor g = p.grad();
        if (!g.defined()) continue;
        if (!total.defined()) dev = g.device();
        Tensor s = sum(square(g.to(DType::F32))).reshape({1});
        if (s.device() != dev) s = s.to(dev);
        total = total.defined() ? add(total, s) : s;
    }
    if (!total.defined()) return zeros({1});
    for (const auto& p : params) {
        Tensor g = p.grad();
        if (!g.defined()) continue;
        Tensor t = g.device() == dev ? total : total.to(g.device());
        call("clip_scale_", {g, t}, Attrs().f("max_norm", max_norm));
    }
    return sqrt(total);
}

GradScaler::GradScaler(double init_scale, double growth, double backoff, int64_t interval, bool enabled)
    : scale_(init_scale), growth_(growth), backoff_(backoff), interval_(interval), enabled_(enabled) {
    BC_CHECK(init_scale > 0 && growth > 1 && backoff > 0 && backoff < 1 && interval > 0, InvalidArgument,
             "invalid GradScaler settings");
}

Tensor GradScaler::scale(const Tensor& loss) const { return enabled_ ? mul_scalar(loss, scale_) : loss; }

bool GradScaler::unscale(Optimizer& opt) {
    if (!enabled_) return true;
    if (unscaled_) return !found_inf_;
    NoGradGuard ng;
    double bad = 0;
    Tensor count;
    for (const auto& p : opt.parameters()) {
        Tensor g = p.grad();
        if (!g.defined()) continue;
        bc::scale_(g, 1.0 / scale_);
        Tensor c = nonfinite_count(g);
        count = count.defined() ? add(count, c.device() == count.device() ? c : c.to(count.device())) : c;
    }
    if (count.defined()) bad = count.item();
    found_inf_ = bad > 0;
    unscaled_ = true;
    return !found_inf_;
}

bool GradScaler::step(Optimizer& opt) {
    if (!enabled_) {
        opt.step();
        return true;
    }
    bool ok = unscale(opt);
    if (ok) {
        opt.step();
        if (++good_ >= interval_) {
            scale_ = std::min(scale_ * growth_, 16777216.0);
            good_ = 0;
        }
    } else {
        ++skipped_;
        good_ = 0;
        scale_ = std::max(scale_ * backoff_, 1.0);
    }
    unscaled_ = false;
    found_inf_ = false;
    return ok;
}

Json GradScaler::state_json() const {
    Json j = Json::object();
    j["scale"] = scale_;
    j["good_steps"] = good_;
    j["skipped"] = skipped_;
    j["enabled"] = enabled_;
    return j;
}

void GradScaler::load_state_json(const Json& j) {
    scale_ = j.get("scale", scale_);
    good_ = j.get_int("good_steps", good_);
    skipped_ = j.get_int("skipped", skipped_);
}

}  // namespace optim
}  // namespace bc
