#include "biocompute/nn.hpp"

#include "internal.hpp"

#include <cmath>
#include <mutex>
#include <set>

namespace bc {
namespace nn {

namespace {

Tensor param_from(std::vector<float> values, const Shape& shape, const Device& device) {
    Tensor t = from_vector(values, shape, TensorOptions(device));
    t.set_requires_grad(true);
    return t;
}

Tensor uniform_param(const Shape& shape, double bound, const InitOptions& init) {
    Rng& r = init.rng ? *init.rng : default_rng();
    std::vector<float> v(static_cast<size_t>(numel(shape)));
    for (auto& x : v) x = float((r.uniform() * 2.0 - 1.0) * bound);
    return param_from(std::move(v), shape, init.device);
}

Tensor normal_param(const Shape& shape, double stddev, const InitOptions& init) {
    Rng& r = init.rng ? *init.rng : default_rng();
    std::vector<float> v(static_cast<size_t>(numel(shape)));
    for (auto& x : v) x = float(r.normal() * stddev);
    return param_from(std::move(v), shape, init.device);
}

Tensor const_param(const Shape& shape, float value, const InitOptions& init) {
    return param_from(std::vector<float>(static_cast<size_t>(numel(shape)), value), shape, init.device);
}

// Overwrite a parameter's values without changing its identity.
void assign(const Tensor& dst, const Tensor& src) {
    NoGradGuard ng;
    copy_(dst, src);
}

}  // namespace

// ---- Module -------------------------------------------------------------------------
Tensor Module::forward(const Tensor&) {
    fail(ErrorCode::Unsupported, type_name() + " does not implement single-input forward()");
}

Tensor Module::register_parameter(const std::string& name, Tensor value) {
    if (value.defined() && is_floating(value.dtype()) && !value.requires_grad()) value.set_requires_grad(true);
    params_.emplace_back(name, value);
    return value;
}

void Module::set_parameter(const std::string& name, const Tensor& value) {
    for (auto& [n, t] : params_)
        if (n == name) {
            t = value;
            return;
        }
    params_.emplace_back(name, value);
}

std::vector<std::pair<std::string, Tensor>> Module::named_parameters(const std::string& prefix) const {
    std::vector<std::pair<std::string, Tensor>> out;
    for (const auto& [n, t] : params_)
        if (t.defined()) out.emplace_back(prefix + n, t);
    for (const auto& [n, c] : children_) {
        auto sub = c->named_parameters(prefix + n + ".");
        out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

std::vector<Tensor> Module::parameters() const {
    std::vector<Tensor> out;
    std::set<TensorImpl*> seen;
    for (const auto& [n, t] : named_parameters())
        if (seen.insert(t.impl().get()).second) out.push_back(t);
    return out;
}

int64_t Module::num_parameters() const {
    int64_t n = 0;
    for (const auto& p : parameters()) n += p.numel();
    return n;
}

void Module::train(bool on) {
    training_ = on;
    for (auto& [n, c] : children_) c->train(on);
}

Module& Module::to(const Device& device) {
    for (auto& p : parameters()) {
        if (p.device() == device) continue;
        Tensor moved = detail::transfer(p.detach(), device);
        auto impl = p.impl();
        impl->storage = moved.storage();
        impl->shape = moved.shape();
        impl->strides = moved.strides();
        impl->offset = moved.offset();
        if (impl->meta) impl->meta->grad = nullptr;
    }
    return *this;
}

Module& Module::to(DType dtype) {
    for (auto& p : parameters()) {
        if (p.dtype() == dtype || !is_floating(p.dtype())) continue;
        Tensor cast;
        {
            NoGradGuard ng;
            cast = p.detach().to(dtype).contiguous();
        }
        auto impl = p.impl();
        impl->storage = cast.storage();
        impl->strides = cast.strides();
        impl->offset = cast.offset();
        impl->dtype = dtype;
        if (impl->meta) impl->meta->grad = nullptr;
    }
    return *this;
}

void Module::zero_grad() {
    for (auto& p : parameters()) p.zero_grad();
}

std::map<std::string, Tensor> Module::state_dict() const {
    std::map<std::string, Tensor> out;
    for (const auto& [n, t] : named_parameters()) out[n] = t.detach();
    return out;
}

std::vector<std::string> Module::load_state_dict(const std::map<std::string, Tensor>& state, bool strict) {
    std::vector<std::string> missing;
    std::set<std::string> used;
    for (const auto& [n, t] : named_parameters()) {
        auto it = state.find(n);
        if (it == state.end()) {
            missing.push_back(n);
            continue;
        }
        BC_CHECK(it->second.shape() == t.shape(), ShapeMismatch,
                 "load_state_dict: '" + n + "' has shape " + shape_str(it->second.shape()) + ", expected " +
                     shape_str(t.shape()));
        assign(t, it->second);
        used.insert(n);
    }
    if (strict) {
        BC_CHECK(missing.empty(), InvalidArgument, "load_state_dict: missing parameter '" +
                                                       (missing.empty() ? std::string() : missing[0]) + "'");
        for (const auto& [n, t] : state)
            BC_CHECK(used.count(n), InvalidArgument, "load_state_dict: unexpected parameter '" + n + "'");
    }
    return missing;
}

// ---- layers -----------------------------------------------------------------------------
Linear::Linear(int64_t in, int64_t out, bool with_bias, const InitOptions& init) : in_features(in), out_features(out) {
    BC_CHECK(in > 0 && out > 0, InvalidArgument, "Linear features must be positive");
    double bound = 1.0 / std::sqrt(double(in));
    weight = register_parameter("weight", uniform_param({out, in}, bound, init));
    if (with_bias) bias = register_parameter("bias", uniform_param({out}, bound, init));
}

Tensor Linear::forward(const Tensor& x) {
    if (qweight.defined() && !(grad_enabled() && x.requires_grad())) {
        Shape out_shape = x.shape();
        out_shape.back() = out_features;
        Tensor q = qweight.device() == x.device() ? qweight : qweight.to(x.device());
        Tensor s = qscale.device() == x.device() ? qscale : qscale.to(x.device());
        Tensor y = call1("linear_int8", {x.reshape({-1, in_features}), q, s, bias.defined() ? bias.detach() : Tensor()});
        return y.reshape(out_shape);
    }
    return linear(x, weight, bias);
}

void Linear::quantize_int8() {
    NoGradGuard ng;
    auto outs = call("quantize_int8_rows", {weight.detach().contiguous()});
    qweight = outs[0];
    qscale = outs[1];
}

void Linear::dequantize() {
    qweight = Tensor();
    qscale = Tensor();
}

Embedding::Embedding(int64_t n, int64_t dim, const InitOptions& init) {
    weight = register_parameter("weight", normal_param({n, dim}, 1.0, init));
}
Tensor Embedding::forward(const Tensor& idx) { return embedding(idx, weight); }

LayerNorm::LayerNorm(int64_t dim, double e, bool affine, const InitOptions& init) : eps(e) {
    if (affine) {
        weight = register_parameter("weight", const_param({dim}, 1.f, init));
        bias = register_parameter("bias", const_param({dim}, 0.f, init));
    }
}
Tensor LayerNorm::forward(const Tensor& x) { return layer_norm(x, weight, bias, eps); }

RMSNorm::RMSNorm(int64_t dim, double e, const InitOptions& init) : eps(e) {
    weight = register_parameter("weight", const_param({dim}, 1.f, init));
}
Tensor RMSNorm::forward(const Tensor& x) { return rms_norm(x, weight, eps); }

Sequential::Sequential(std::vector<ModulePtr> modules) {
    for (auto& m : modules) push_back(m);
}
void Sequential::push_back(ModulePtr m) {
    BC_CHECK(m != nullptr, InvalidArgument, "Sequential: null module");
    children_.emplace_back(std::to_string(children_.size()), m);
}
Tensor Sequential::forward(const Tensor& x) {
    Tensor y = x;
    for (auto& [n, m] : children_) y = m->forward(y);
    return y;
}

MultiheadAttention::MultiheadAttention(int64_t d, int64_t h, double dropout_p, bool is_causal, bool qkv_bias,
                                       bool out_bias, const InitOptions& init)
    : dim(d), heads(h), attn_dropout(dropout_p), causal(is_causal) {
    BC_CHECK(h > 0 && d % h == 0, InvalidArgument, "attention dim must be divisible by heads");
    key = register_module("key", std::make_shared<Linear>(d, d, qkv_bias, init));
    query = register_module("query", std::make_shared<Linear>(d, d, qkv_bias, init));
    value = register_module("value", std::make_shared<Linear>(d, d, qkv_bias, init));
    proj = register_module("proj", std::make_shared<Linear>(d, d, out_bias, init));
}

Tensor MultiheadAttention::split_heads(const Tensor& t) const {
    int64_t B = t.shape()[0], T = t.shape()[1];
    return t.reshape({B, T, heads, dim / heads}).permute({0, 2, 1, 3});
}

Tensor MultiheadAttention::merge_heads(const Tensor& t) const {
    int64_t B = t.shape()[0], T = t.shape()[2];
    return t.permute({0, 2, 1, 3}).reshape({B, T, dim});
}

Tensor MultiheadAttention::forward(const Tensor& x) {
    BC_CHECK(x.dim() == 3 && x.shape()[2] == dim, ShapeMismatch, "attention expects [batch, time, dim]");
    Tensor q = split_heads(query->forward(x)), k = split_heads(key->forward(x)), v = split_heads(value->forward(x));
    Tensor y = scaled_dot_product_attention(q, k, v, causal, Tensor(), attn_dropout, training_, rng);
    return dropout(proj->forward(merge_heads(y)), attn_dropout, training_, rng);
}

Tensor MultiheadAttention::forward_cached(const Tensor& x, LayerCache& cache, int64_t pos) {
    int64_t t = x.shape()[1];
    BC_CHECK(cache.k.defined() && pos + t <= cache.k.shape()[2], InvalidArgument, "KV cache capacity exceeded");
    Tensor q = split_heads(query->forward(x)), k = split_heads(key->forward(x)), v = split_heads(value->forward(x));
    {
        NoGradGuard ng;
        copy_(cache.k.slice(2, pos, pos + t), k);
        copy_(cache.v.slice(2, pos, pos + t), v);
    }
    Tensor kk = cache.k.slice(2, 0, pos + t), vv = cache.v.slice(2, 0, pos + t);
    Tensor y = scaled_dot_product_attention(q, kk, vv, causal, Tensor(), 0.0, false, nullptr);
    return proj->forward(merge_heads(y));
}

TransformerBlock::TransformerBlock(int64_t d, int64_t h, double p, int64_t ratio, const InitOptions& init) {
    ln1 = register_module("ln1", std::make_shared<LayerNorm>(d, 1e-5, true, init));
    attn = register_module("attn", std::make_shared<MultiheadAttention>(d, h, p, true, false, true, init));
    ln2 = register_module("ln2", std::make_shared<LayerNorm>(d, 1e-5, true, init));
    mlp = register_module("mlp", std::make_shared<Sequential>(std::vector<ModulePtr>{
                                     std::make_shared<Linear>(d, ratio * d, true, init), std::make_shared<GELU>(),
                                     std::make_shared<Linear>(ratio * d, d, true, init), std::make_shared<Dropout>(p)}));
}

Tensor TransformerBlock::forward(const Tensor& x) {
    Tensor h = add(x, attn->forward(ln1->forward(x)));
    return add(h, mlp->forward(ln2->forward(h)));
}

Tensor TransformerBlock::forward_cached(const Tensor& x, LayerCache& cache, int64_t pos) {
    Tensor h = add(x, attn->forward_cached(ln1->forward(x), cache, pos));
    return add(h, mlp->forward(ln2->forward(h)));
}

// ---- TransformerLM -------------------------------------------------------------------------
std::string TransformerConfig::to_json() const {
    Json j = Json::object();
    j["vocab_size"] = vocab_size;
    j["block_size"] = block_size;
    j["n_layer"] = n_layer;
    j["n_head"] = n_head;
    j["n_embd"] = n_embd;
    j["dropout"] = dropout;
    j["tie_weights"] = tie_weights;
    return j.dump();
}

TransformerConfig TransformerConfig::from_json(const Json& j0) {
    const Json& j = j0.contains("model") ? j0["model"] : j0;
    TransformerConfig c;
    c.vocab_size = j.get_int("vocab_size", c.vocab_size);
    c.block_size = j.get_int("block_size", c.block_size);
    c.n_layer = j.get_int("n_layer", c.n_layer);
    c.n_head = j.get_int("n_head", c.n_head);
    c.n_embd = j.get_int("n_embd", c.n_embd);
    c.dropout = j.get("dropout", c.dropout);
    c.tie_weights = j.get_bool("tie_weights", c.tie_weights);
    BC_CHECK(c.vocab_size > 0 && c.block_size > 0 && c.n_layer > 0 && c.n_head > 0 && c.n_embd % c.n_head == 0,
             InvalidArgument, "invalid transformer configuration");
    return c;
}

int64_t TransformerConfig::parameter_count() const {
    int64_t C = n_embd, V = vocab_size, T = block_size;
    int64_t per_layer = 2 * 2 * C + 3 * C * C + (C * C + C) + (C * 4 * C + 4 * C) + (4 * C * C + C);
    return V * C + T * C + n_layer * per_layer + 2 * C + (tie_weights ? 0 : V * C);
}

TransformerLM::TransformerLM(const TransformerConfig& c, const InitOptions& init) : config(c) {
    token_emb = register_module("token_emb", std::make_shared<Embedding>(c.vocab_size, c.n_embd, init));
    pos_emb = register_module("pos_emb", std::make_shared<Embedding>(c.block_size, c.n_embd, init));
    drop = register_module("drop", std::make_shared<Dropout>(c.dropout));
    auto seq = register_module("blocks", std::make_shared<Sequential>());
    for (int64_t i = 0; i < c.n_layer; ++i) {
        auto b = std::make_shared<TransformerBlock>(c.n_embd, c.n_head, c.dropout, 4, init);
        blocks.push_back(b);
        seq->push_back(b);
    }
    ln_f = register_module("ln_f", std::make_shared<LayerNorm>(c.n_embd, 1e-5, true, init));
    head = register_module("head", std::make_shared<Linear>(c.n_embd, c.vocab_size, false, init));
    // BioGPT initialization: N(0, 0.02) for linear and embedding weights, zero biases.
    Rng& r = init.rng ? *init.rng : default_rng();
    for (auto& [name, p] : named_parameters()) {
        bool is_bias = name.size() >= 4 && name.compare(name.size() - 4, 4, "bias") == 0;
        bool is_norm = name.find("ln") != std::string::npos;
        if (is_norm) continue;
        std::vector<float> v(static_cast<size_t>(p.numel()), 0.f);
        if (!is_bias)
            for (auto& x : v) x = float(r.normal() * 0.02);
        assign(p, from_vector(v, p.shape(), TensorOptions(p.device())));
    }
    if (c.tie_weights) {
        head->weight = token_emb->weight;
        head->set_parameter("weight", token_emb->weight);
    }
}

void TransformerLM::set_rng(Rng* r) {
    rng = r;
    drop->rng = r;
    for (auto& b : blocks) {
        b->attn->rng = r;
        std::static_pointer_cast<Dropout>((*b->mlp)[3])->rng = r;
    }
}

namespace {
Tensor positions(int64_t start, int64_t count, const Device& device) {
    std::vector<int32_t> v(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) v[size_t(i)] = int32_t(start + i);
    return from_vector(v, {count}, TensorOptions(device));
}
}  // namespace

Tensor TransformerLM::forward(const Tensor& idx) {
    BC_CHECK(idx.dim() == 2 && idx.dtype() == DType::I32, InvalidArgument, "TransformerLM expects int32 [batch, time]");
    int64_t T = idx.shape()[1];
    BC_CHECK(T <= config.block_size, InvalidArgument,
             "sequence length " + std::to_string(T) + " exceeds block_size " + std::to_string(config.block_size));
    Tensor x = add(token_emb->forward(idx), pos_emb->forward(positions(0, T, idx.device())));
    x = drop->forward(x);
    for (auto& b : blocks) x = b->forward(x);
    return head->forward(ln_f->forward(x));
}

Tensor TransformerLM::loss(const Tensor& idx, const Tensor& targets) {
    Tensor logits = forward(idx);
    return cross_entropy(logits.reshape({-1, config.vocab_size}), targets.reshape({-1}));
}

KVCache TransformerLM::make_cache(int64_t batch, int64_t capacity) const {
    KVCache c;
    c.capacity = capacity > 0 ? std::min(capacity, config.block_size) : config.block_size;
    c.batch = batch;
    Device dev = token_emb->weight.device();
    int64_t hd = config.n_embd / config.n_head;
    for (int64_t i = 0; i < config.n_layer; ++i) {
        LayerCache l;
        l.k = zeros({batch, config.n_head, c.capacity, hd}, TensorOptions(dev));
        l.v = zeros({batch, config.n_head, c.capacity, hd}, TensorOptions(dev));
        c.layers.push_back(l);
    }
    return c;
}

Tensor TransformerLM::forward_cached(const Tensor& idx, KVCache& cache) {
    BC_CHECK(idx.dim() == 2 && idx.dtype() == DType::I32 && idx.shape()[0] == cache.batch, InvalidArgument,
             "forward_cached expects int32 [cache.batch, time]");
    int64_t t = idx.shape()[1], pos = cache.length;
    BC_CHECK(pos + t <= cache.capacity, InvalidArgument, "KV cache is full; context exceeds block_size");
    Tensor x = add(token_emb->forward(idx), pos_emb->forward(positions(pos, t, idx.device())));
    for (size_t i = 0; i < blocks.size(); ++i) x = blocks[i]->forward_cached(x, cache.layers[i], pos);
    cache.length += t;
    return head->forward(ln_f->forward(x));
}

void TransformerLM::quantize_int8() {
    for (auto& b : blocks) {
        for (auto l : {b->attn->key, b->attn->query, b->attn->value, b->attn->proj}) l->quantize_int8();
        std::static_pointer_cast<Linear>((*b->mlp)[0])->quantize_int8();
        std::static_pointer_cast<Linear>((*b->mlp)[2])->quantize_int8();
    }
    head->quantize_int8();
}

// ---- registry ----------------------------------------------------------------------------
namespace {
std::mutex reg_mutex;
std::map<std::string, ModuleFactory>& factories() {
    static std::map<std::string, ModuleFactory> f = [] {
        std::map<std::string, ModuleFactory> m;
        m["Linear"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<Linear>(c.get_int("in_features", 0), c.get_int("out_features", 0),
                                            c.get_bool("bias", true), i);
        };
        m["Embedding"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<Embedding>(c.get_int("num_embeddings", 0), c.get_int("embedding_dim", 0), i);
        };
        m["LayerNorm"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<LayerNorm>(c.get_int("dim", c.get_int("normalized_shape", 0)), c.get("eps", 1e-5),
                                               c.get_bool("elementwise_affine", true), i);
        };
        m["RMSNorm"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<RMSNorm>(c.get_int("dim", 0), c.get("eps", 1e-6), i);
        };
        m["Dropout"] = [](const Json& c, const InitOptions&) { return std::make_shared<Dropout>(c.get("p", 0.1)); };
        m["GELU"] = [](const Json& c, const InitOptions&) {
            return std::make_shared<GELU>(c.get("approximate", std::string("none")) == "tanh");
        };
        m["ReLU"] = [](const Json&, const InitOptions&) { return std::make_shared<ReLU>(); };
        m["SiLU"] = [](const Json&, const InitOptions&) { return std::make_shared<SiLU>(); };
        m["Softmax"] = [](const Json& c, const InitOptions&) { return std::make_shared<Softmax>(c.get_int("dim", -1)); };
        m["MultiheadAttention"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<MultiheadAttention>(c.get_int("dim", 0), c.get_int("heads", 1), c.get("dropout", 0.0),
                                                        c.get_bool("causal", true), c.get_bool("qkv_bias", false),
                                                        c.get_bool("out_bias", true), i);
        };
        m["TransformerBlock"] = [](const Json& c, const InitOptions& i) {
            return std::make_shared<TransformerBlock>(c.get_int("dim", 0), c.get_int("heads", 1), c.get("dropout", 0.0),
                                                      c.get_int("mlp_ratio", 4), i);
        };
        m["Sequential"] = [](const Json& c, const InitOptions& i) -> ModulePtr { return sequential_from_json(c["layers"], i); };
        m["TransformerLM"] = [](const Json& c, const InitOptions& i) -> ModulePtr {
            return std::make_shared<TransformerLM>(TransformerConfig::from_json(c), i);
        };
        return m;
    }();
    return f;
}
}  // namespace

void register_module_type(const std::string& name, ModuleFactory factory) {
    BC_CHECK(!name.empty() && factory, InvalidArgument, "register_module_type needs a name and a factory");
    std::lock_guard<std::mutex> lock(reg_mutex);
    factories()[name] = std::move(factory);
}

ModulePtr create_module(const std::string& name, const Json& config, const InitOptions& init) {
    ModuleFactory f;
    {
        std::lock_guard<std::mutex> lock(reg_mutex);
        auto it = factories().find(name);
        BC_CHECK(it != factories().end(), InvalidArgument, "unknown module type '" + name + "'");
        f = it->second;
    }
    return f(config, init);
}

std::vector<std::string> module_types() {
    std::lock_guard<std::mutex> lock(reg_mutex);
    std::vector<std::string> out;
    for (auto& [k, v] : factories()) out.push_back(k);
    return out;
}

std::shared_ptr<Sequential> sequential_from_json(const Json& spec, const InitOptions& init) {
    BC_CHECK(spec.is_array(), InvalidArgument, "Sequential specification must be a JSON array of layers");
    auto seq = std::make_shared<Sequential>();
    for (size_t i = 0; i < spec.size(); ++i) {
        const Json& layer = spec[i];
        seq->push_back(create_module(layer.get("type", std::string()), layer, init));
    }
    return seq;
}

}  // namespace nn
}  // namespace bc
