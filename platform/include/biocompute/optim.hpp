// BioCompute Train — optimizers, learning-rate schedules, clipping, loss scaling.
#pragma once

#include "biocompute/nn.hpp"

namespace bc {
namespace optim {

struct ParamGroup {
    std::vector<Tensor> params;
    double weight_decay = -1;  // < 0: use the optimizer default
};

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual std::string name() const = 0;
    virtual void step() = 0;
    void zero_grad();
    double lr() const { return lr_; }
    void set_lr(double lr) { lr_ = lr; }
    int64_t steps() const { return steps_; }
    std::vector<Tensor> parameters() const;
    // Checkpoint support: optimizer tensors by stable name and scalar state.
    virtual std::vector<std::pair<std::string, Tensor>> state_tensors() const { return {}; }
    virtual void load_state_tensors(const std::map<std::string, Tensor>& state);
    virtual Json state_json() const;
    virtual void load_state_json(const Json& j);

protected:
    std::vector<ParamGroup> groups_;
    double lr_ = 1e-3;
    int64_t steps_ = 0;
};

struct AdamWOptions {
    double lr = 1e-3;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double weight_decay = 0.01;
};

class AdamW : public Optimizer {
public:
    AdamW(std::vector<Tensor> params, AdamWOptions options = {});
    AdamW(std::vector<ParamGroup> groups, AdamWOptions options = {});
    std::string name() const override { return "AdamW"; }
    void step() override;
    std::vector<std::pair<std::string, Tensor>> state_tensors() const override;
    void load_state_tensors(const std::map<std::string, Tensor>& state) override;
    Json state_json() const override;
    void load_state_json(const Json& j) override;
    AdamWOptions options;

private:
    void ensure_state();
    std::vector<Tensor> m_, v_;
};

struct SGDOptions {
    double lr = 1e-2;
    double momentum = 0;
    double dampening = 0;
    double weight_decay = 0;
    bool nesterov = false;
};

class SGD : public Optimizer {
public:
    SGD(std::vector<Tensor> params, SGDOptions options = {});
    std::string name() const override { return "SGD"; }
    void step() override;
    std::vector<std::pair<std::string, Tensor>> state_tensors() const override;
    void load_state_tensors(const std::map<std::string, Tensor>& state) override;
    Json state_json() const override;
    SGDOptions options;

private:
    std::vector<Tensor> buf_;
    std::vector<bool> started_;
};

// Splits parameters into decay / no-decay groups (biases and 1-D norm weights
// receive no weight decay), the common transformer recipe.
std::vector<ParamGroup> decay_groups(const nn::Module& model, double weight_decay);

// ---- schedules ---------------------------------------------------------------------------
class LRScheduler {
public:
    virtual ~LRScheduler() = default;
    virtual double lr_at(int64_t step) const = 0;
    virtual std::string name() const = 0;
    void apply(Optimizer& opt, int64_t step) const { opt.set_lr(lr_at(step)); }
};

class ConstantLR : public LRScheduler {
public:
    explicit ConstantLR(double lr) : lr_(lr) {}
    double lr_at(int64_t) const override { return lr_; }
    std::string name() const override { return "constant"; }

private:
    double lr_;
};

class StepLR : public LRScheduler {
public:
    StepLR(double lr, int64_t step_size, double gamma) : lr_(lr), step_size_(step_size), gamma_(gamma) {}
    double lr_at(int64_t step) const override;
    std::string name() const override { return "step"; }

private:
    double lr_;
    int64_t step_size_;
    double gamma_;
};

// Linear warmup to base_lr, then cosine decay to min_lr at total_steps.
// Bit-for-bit the schedule in BioLLM src/train.py (Sinclair).
class WarmupCosine : public LRScheduler {
public:
    WarmupCosine(double base_lr, double min_lr, int64_t warmup_steps, int64_t total_steps)
        : base_(base_lr), min_(min_lr), warmup_(warmup_steps), total_(total_steps) {}
    double lr_at(int64_t step) const override;
    std::string name() const override { return "warmup_cosine"; }

private:
    double base_, min_;
    int64_t warmup_, total_;
};

class LinearWarmup : public LRScheduler {
public:
    LinearWarmup(double base_lr, int64_t warmup_steps) : base_(base_lr), warmup_(warmup_steps) {}
    double lr_at(int64_t step) const override;
    std::string name() const override { return "linear_warmup"; }

private:
    double base_;
    int64_t warmup_;
};

// Scales gradients in place so their global L2 norm is at most max_norm.
// Runs entirely on the parameters' device; returns the pre-clip norm as a
// one-element tensor (reading it forces synchronization).
Tensor clip_grad_norm(const std::vector<Tensor>& params, double max_norm);

// Dynamic loss scaling for reduced-precision training. Steps whose gradients
// contain Inf/NaN are skipped and the scale backs off.
class GradScaler {
public:
    explicit GradScaler(double init_scale = 65536.0, double growth = 2.0, double backoff = 0.5, int64_t interval = 2000,
                        bool enabled = true);
    Tensor scale(const Tensor& loss) const;
    // Unscale gradients and detect non-finite values (one host sync).
    bool unscale(Optimizer& opt);
    // Steps the optimizer unless non-finite gradients were found; updates scale.
    bool step(Optimizer& opt);
    double current_scale() const { return scale_; }
    int64_t skipped_steps() const { return skipped_; }
    bool enabled() const { return enabled_; }
    Json state_json() const;
    void load_state_json(const Json& j);

private:
    double scale_, growth_, backoff_;
    int64_t interval_, good_ = 0, skipped_ = 0;
    bool enabled_;
    bool unscaled_ = false, found_inf_ = false;
};

}  // namespace optim
}  // namespace bc
