// BioCompute NN — reusable neural network modules.
//
// Parameter names follow PyTorch conventions so state dicts can be exchanged
// with BioLLM checkpoints by name (see TransformerLM).
#pragma once

#include "biocompute/autograd.hpp"
#include "biocompute/json.hpp"

namespace bc {
namespace nn {

class Module : public std::enable_shared_from_this<Module> {
public:
    virtual ~Module() = default;
    virtual std::string type_name() const = 0;
    // Single-input forward; multi-input modules expose their own methods.
    virtual Tensor forward(const Tensor& x);
    Tensor operator()(const Tensor& x) { return forward(x); }

    std::vector<std::pair<std::string, Tensor>> named_parameters(const std::string& prefix = "") const;
    std::vector<Tensor> parameters() const;  // unique (tied weights appear once)
    std::vector<std::pair<std::string, std::shared_ptr<Module>>> named_children() const { return children_; }
    int64_t num_parameters() const;

    void train(bool on = true);
    void eval() { train(false); }
    bool is_training() const { return training_; }

    // Moves parameters in place (tensor identities are preserved, so an
    // optimizer created earlier keeps working).
    Module& to(const Device& device);
    Module& to(DType dtype);
    void zero_grad();

    // Replace (or add) a direct parameter, e.g. to tie weights between modules.
    void set_parameter(const std::string& name, const Tensor& value);

    std::map<std::string, Tensor> state_dict() const;
    // Copies values into existing parameters. Returns names that were missing.
    std::vector<std::string> load_state_dict(const std::map<std::string, Tensor>& state, bool strict = true);

protected:
    Tensor register_parameter(const std::string& name, Tensor value);
    template <class M> std::shared_ptr<M> register_module(const std::string& name, std::shared_ptr<M> m) {
        children_.emplace_back(name, m);
        return m;
    }
    std::vector<std::pair<std::string, Tensor>> params_;
    std::vector<std::pair<std::string, std::shared_ptr<Module>>> children_;
    bool training_ = true;
};

using ModulePtr = std::shared_ptr<Module>;

struct InitOptions {
    Device device = default_device();
    Rng* rng = nullptr;
};

class Linear : public Module {
public:
    Linear(int64_t in_features, int64_t out_features, bool bias = true, const InitOptions& init = {});
    std::string type_name() const override { return "Linear"; }
    Tensor forward(const Tensor& x) override;
    Tensor weight, bias;
    int64_t in_features, out_features;
    // Weight-only INT8 inference path (per-output-channel symmetric). Used
    // automatically when set and gradients are disabled.
    void quantize_int8();
    void dequantize();
    bool quantized() const { return qweight.defined(); }
    Tensor qweight, qscale;
};

class Embedding : public Module {
public:
    Embedding(int64_t num_embeddings, int64_t dim, const InitOptions& init = {});
    std::string type_name() const override { return "Embedding"; }
    Tensor forward(const Tensor& indices) override;
    Tensor weight;
};

class LayerNorm : public Module {
public:
    explicit LayerNorm(int64_t dim, double eps = 1e-5, bool affine = true, const InitOptions& init = {});
    std::string type_name() const override { return "LayerNorm"; }
    Tensor forward(const Tensor& x) override;
    Tensor weight, bias;
    double eps;
};

class RMSNorm : public Module {
public:
    explicit RMSNorm(int64_t dim, double eps = 1e-6, const InitOptions& init = {});
    std::string type_name() const override { return "RMSNorm"; }
    Tensor forward(const Tensor& x) override;
    Tensor weight;
    double eps;
};

class Dropout : public Module {
public:
    explicit Dropout(double p = 0.1, Rng* rng = nullptr) : p(p), rng(rng) {}
    std::string type_name() const override { return "Dropout"; }
    Tensor forward(const Tensor& x) override { return dropout(x, p, training_, rng); }
    double p;
    Rng* rng;
};

class GELU : public Module {
public:
    explicit GELU(bool tanh_approximation = false) : tanh_(tanh_approximation) {}
    std::string type_name() const override { return "GELU"; }
    Tensor forward(const Tensor& x) override { return gelu(x, tanh_); }

private:
    bool tanh_;
};

class ReLU : public Module {
public:
    std::string type_name() const override { return "ReLU"; }
    Tensor forward(const Tensor& x) override { return relu(x); }
};

class SiLU : public Module {
public:
    std::string type_name() const override { return "SiLU"; }
    Tensor forward(const Tensor& x) override { return silu(x); }
};

class Softmax : public Module {
public:
    explicit Softmax(int64_t dim = -1) : dim(dim) {}
    std::string type_name() const override { return "Softmax"; }
    Tensor forward(const Tensor& x) override { return softmax(x, dim); }
    int64_t dim;
};

class Sequential : public Module {
public:
    Sequential() = default;
    explicit Sequential(std::vector<ModulePtr> modules);
    std::string type_name() const override { return "Sequential"; }
    Tensor forward(const Tensor& x) override;
    void push_back(ModulePtr m);
    size_t size() const { return children_.size(); }
    ModulePtr operator[](size_t i) const { return children_.at(i).second; }
};

// Key/value cache for incremental decoding: [batch, heads, capacity, head_dim].
struct LayerCache {
    Tensor k, v;
};

class MultiheadAttention : public Module {
public:
    MultiheadAttention(int64_t dim, int64_t heads, double dropout = 0.0, bool causal = true,
                       bool qkv_bias = false, bool out_bias = true, const InitOptions& init = {});
    std::string type_name() const override { return "MultiheadAttention"; }
    Tensor forward(const Tensor& x) override;
    // Incremental decoding: x [B, t, C] at positions [pos, pos+t).
    Tensor forward_cached(const Tensor& x, LayerCache& cache, int64_t pos);
    std::shared_ptr<Linear> key, query, value, proj;
    int64_t dim, heads;
    double attn_dropout;
    bool causal;
    Rng* rng = nullptr;

private:
    Tensor split_heads(const Tensor& t) const;
    Tensor merge_heads(const Tensor& t) const;
};

// Pre-norm transformer block (Sinclair / nanoGPT layout).
class TransformerBlock : public Module {
public:
    TransformerBlock(int64_t dim, int64_t heads, double dropout = 0.0, int64_t mlp_ratio = 4,
                     const InitOptions& init = {});
    std::string type_name() const override { return "TransformerBlock"; }
    Tensor forward(const Tensor& x) override;
    Tensor forward_cached(const Tensor& x, LayerCache& cache, int64_t pos);
    std::shared_ptr<LayerNorm> ln1, ln2;
    std::shared_ptr<MultiheadAttention> attn;
    std::shared_ptr<Sequential> mlp;
};

struct TransformerConfig {
    int64_t vocab_size = 8000;
    int64_t block_size = 128;
    int64_t n_layer = 10;
    int64_t n_head = 10;
    int64_t n_embd = 640;
    double dropout = 0.1;
    bool tie_weights = true;
    std::string to_json() const;
    static TransformerConfig from_json(const Json& j);
    int64_t parameter_count() const;
};

struct KVCache {
    std::vector<LayerCache> layers;
    int64_t length = 0;
    int64_t capacity = 0;
    int64_t batch = 0;
};

// Decoder-only language model matching BioLLM's BioGPT (Sinclair) layout:
// token + learned position embeddings, pre-norm blocks, final LayerNorm and a
// head tied to the token embedding.
class TransformerLM : public Module {
public:
    explicit TransformerLM(const TransformerConfig& config, const InitOptions& init = {});
    std::string type_name() const override { return "TransformerLM"; }
    Tensor forward(const Tensor& idx) override;  // int32 [B, T] -> logits [B, T, V]
    Tensor loss(const Tensor& idx, const Tensor& targets);
    KVCache make_cache(int64_t batch, int64_t capacity = 0) const;
    Tensor forward_cached(const Tensor& idx, KVCache& cache);  // [B, t] at cache.length
    void quantize_int8();
    TransformerConfig config;
    std::shared_ptr<Embedding> token_emb, pos_emb;
    std::shared_ptr<Dropout> drop;
    std::vector<std::shared_ptr<TransformerBlock>> blocks;
    std::shared_ptr<LayerNorm> ln_f;
    std::shared_ptr<Linear> head;
    Rng* rng = nullptr;
    void set_rng(Rng* r);
};

// ---- custom layer registration -------------------------------------------------
using ModuleFactory = std::function<ModulePtr(const Json& config, const InitOptions& init)>;
void register_module_type(const std::string& name, ModuleFactory factory);
ModulePtr create_module(const std::string& name, const Json& config, const InitOptions& init = {});
std::vector<std::string> module_types();
// Builds a Sequential from [{"type": "Linear", "in_features": 4, ...}, ...].
std::shared_ptr<Sequential> sequential_from_json(const Json& spec, const InitOptions& init = {});

}  // namespace nn
}  // namespace bc
