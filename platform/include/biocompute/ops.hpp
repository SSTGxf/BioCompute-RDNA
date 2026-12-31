// BioCompute Runtime — operation registry, dispatcher and functional API.
#pragma once

#include "biocompute/tensor.hpp"

#include <functional>

namespace bc {

using KernelFn = std::function<std::vector<Tensor>(const std::vector<Tensor>& inputs, const Attrs& attrs)>;

struct GradContext {
    const std::vector<Tensor>& inputs;        // detached aliases of the inputs
    const std::vector<Tensor>& outputs;       // detached aliases of the outputs
    const std::vector<Tensor>& grad_outputs;  // undefined where no gradient arrived
    const Attrs& attrs;
    const std::vector<bool>& needs_input_grad;
};
using BackwardFn = std::function<std::vector<Tensor>(const GradContext& ctx)>;

struct OpSchema {
    std::string name;
    std::string doc;
    int num_inputs = -1;            // -1: variadic
    int num_outputs = 1;
    // Number of leading outputs that carry gradients (rest are auxiliary).
    int differentiable_outputs = 1;
    bool requires_contiguous = false;
    // F16 inputs are computed in F32 when the backend lacks F16 arithmetic.
    bool float_compute = true;
    // Mutates the listed inputs in place; never recorded by autograd.
    std::vector<int> mutated_inputs;
    // Backend-independent implementation (views, composites).
    KernelFn generic;
    // Composite ops dispatch other ops; autograd is recorded by those.
    bool composite = false;
    // Memory-aware autograd: only keep what the backward formula reads.
    bool save_inputs = true;
    bool save_outputs = false;
    BackwardFn backward;
    std::map<DeviceKind, KernelFn> kernels;
};

class OpRegistry {
public:
    void define(OpSchema schema);
    void set_kernel(const std::string& op, DeviceKind kind, KernelFn fn);
    void set_backward(const std::string& op, BackwardFn fn);
    const OpSchema& find(const std::string& op) const;
    bool contains(const std::string& op) const;
    std::vector<std::string> names() const;
    std::string to_json() const;

private:
    std::map<std::string, OpSchema> ops_;
};

OpRegistry& registry();

// Extension point for acceleration engines (Apex Tech, Catalyst-tuned
// kernels). Providers are consulted before built-in kernels.
class AccelerationProvider {
public:
    virtual ~AccelerationProvider() = default;
    virtual std::string name() const = 0;
    virtual std::string version() const = 0;
    virtual bool accepts(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs) const = 0;
    virtual std::vector<Tensor> run(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs) = 0;
};
void register_provider(DeviceKind kind, std::shared_ptr<AccelerationProvider> provider);
void clear_providers();
std::vector<std::string> provider_names();

enum class FallbackPolicy : int { Allow = 0, Warn = 1, Error = 2 };
void set_fallback_policy(FallbackPolicy policy);
FallbackPolicy fallback_policy();

// Execute a registered operation with dispatch, precision promotion,
// capability fallback, profiling, tracing and autograd recording.
std::vector<Tensor> call(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs = Attrs());
Tensor call1(const std::string& op, const std::vector<Tensor>& inputs, const Attrs& attrs = Attrs());

// ---- grad mode -------------------------------------------------------------
bool grad_enabled();
void set_grad_enabled(bool enabled);
struct NoGradGuard {
    NoGradGuard();
    ~NoGradGuard();
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;

private:
    bool previous_;
};

// ---- functional API --------------------------------------------------------
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor add_scalar(const Tensor& a, double v);
Tensor mul_scalar(const Tensor& a, double v);
Tensor pow_scalar(const Tensor& a, double p);
Tensor clamp(const Tensor& a, double lo, double hi);
Tensor neg(const Tensor& a);
Tensor exp(const Tensor& a);
Tensor log(const Tensor& a);
Tensor sqrt(const Tensor& a);
Tensor rsqrt(const Tensor& a);
Tensor tanh(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor abs(const Tensor& a);
Tensor square(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor gelu(const Tensor& a, bool tanh_approximation = false);
Tensor silu(const Tensor& a);

Tensor matmul(const Tensor& a, const Tensor& b);
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor());

Tensor sum(const Tensor& a, std::vector<int64_t> dims = {}, bool keepdim = false);
Tensor mean(const Tensor& a, std::vector<int64_t> dims = {}, bool keepdim = false);
Tensor sum_to(const Tensor& a, const Shape& shape);  // reverses broadcasting
Tensor max_values(const Tensor& a, int64_t dim, bool keepdim = false);  // no gradient
Tensor argmax(const Tensor& a, int64_t dim);                             // I32 result
Tensor softmax(const Tensor& a, int64_t dim = -1);
Tensor log_softmax(const Tensor& a, int64_t dim = -1);

Tensor cat(const std::vector<Tensor>& tensors, int64_t dim);
Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, double eps = 1e-5);
Tensor rms_norm(const Tensor& x, const Tensor& weight, double eps = 1e-6);
Tensor embedding(const Tensor& indices, const Tensor& weight);
Tensor dropout(const Tensor& x, double p, bool training, Rng* rng = nullptr);
Tensor cross_entropy(const Tensor& logits, const Tensor& targets, int64_t ignore_index = -100);
Tensor mse_loss(const Tensor& input, const Tensor& target);
Tensor scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    bool causal, const Tensor& attn_mask = Tensor(),
                                    double dropout_p = 0, bool training = false, Rng* rng = nullptr);
Tensor causal_mask(int64_t queries, int64_t keys, const Device& device);
Tensor nonfinite_count(const Tensor& a);  // [1] F32 tensor

// In-place helpers (no autograd; tensors must not require grad in grad mode).
void copy_(const Tensor& dst, const Tensor& src);
void fill_(const Tensor& dst, double value);
void add_(const Tensor& dst, const Tensor& src, double alpha = 1.0);
void scale_(const Tensor& dst, double factor);

}  // namespace bc
