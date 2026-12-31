#include "biocompute/inference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace bc {
namespace inference {

std::vector<double> sampling_distribution(const float* logits, int64_t vocab, const SamplingConfig& c) {
    BC_CHECK(vocab > 0, InvalidArgument, "empty logits");
    std::vector<double> p(size_t(vocab), 0.0);
    if (c.greedy || c.temperature <= 0) {
        int64_t best = 0;
        for (int64_t i = 1; i < vocab; ++i)
            if (logits[i] > logits[best]) best = i;
        p[size_t(best)] = 1.0;
        return p;
    }
    std::vector<double> z(static_cast<size_t>(vocab));
    for (int64_t i = 0; i < vocab; ++i) z[size_t(i)] = double(logits[i]) / c.temperature;
    std::vector<int64_t> order(static_cast<size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return z[size_t(a)] > z[size_t(b)]; });
    int64_t keep = vocab;
    if (c.top_k > 0) keep = std::min(keep, c.top_k);
    double m = z[size_t(order[0])];
    double total = 0;
    for (int64_t r = 0; r < keep; ++r) total += std::exp(z[size_t(order[size_t(r)])] - m);
    if (c.top_p < 1.0) {
        // Smallest prefix whose probability mass reaches top_p (at least one token).
        double acc = 0;
        int64_t cut = keep;
        for (int64_t r = 0; r < keep; ++r) {
            acc += std::exp(z[size_t(order[size_t(r)])] - m) / total;
            if (acc >= c.top_p) {
                cut = r + 1;
                break;
            }
        }
        keep = cut;
        total = 0;
        for (int64_t r = 0; r < keep; ++r) total += std::exp(z[size_t(order[size_t(r)])] - m);
    }
    for (int64_t r = 0; r < keep; ++r) {
        int64_t i = order[size_t(r)];
        p[size_t(i)] = std::exp(z[size_t(i)] - m) / total;
    }
    return p;
}

int32_t sample_token(const float* logits, int64_t vocab, const SamplingConfig& c, Rng& rng) {
    auto p = sampling_distribution(logits, vocab, c);
    if (c.greedy || c.temperature <= 0) return int32_t(std::max_element(p.begin(), p.end()) - p.begin());
    double u = double(rng.uniform());
    double acc = 0;
    int32_t last = 0;
    for (int64_t i = 0; i < vocab; ++i) {
        if (p[size_t(i)] <= 0) continue;
        acc += p[size_t(i)];
        last = int32_t(i);
        if (u < acc) return int32_t(i);
    }
    return last;
}

namespace {
std::vector<std::vector<int32_t>> generate_group(nn::TransformerLM& model, const std::vector<std::vector<int32_t>>& prompts,
                                                 const std::vector<size_t>& ids, const SamplingConfig& c, Rng& rng,
                                                 const TokenCallback& on_token) {
    int64_t B = int64_t(ids.size());
    int64_t P = int64_t(prompts[ids[0]].size());
    int64_t V = model.config.vocab_size, ctx = model.config.block_size;
    Device dev = model.token_emb->weight.device();
    std::vector<std::vector<int32_t>> seqs;
    for (auto i : ids) seqs.push_back(prompts[i]);
    std::vector<bool> done(size_t(B), false);
    bool cache_ok = c.use_cache && P + c.max_new_tokens <= ctx;
    nn::KVCache cache;
    if (cache_ok) cache = model.make_cache(B, std::min<int64_t>(ctx, P + c.max_new_tokens));
    auto last_logits = [&](const Tensor& logits) {
        int64_t T = logits.shape()[1];
        return logits.slice(1, T - 1, T).reshape({B, V}).to_vector<float>();
    };
    std::vector<float> rows;
    if (cache_ok) {
        std::vector<int32_t> flat;
        for (auto& s : seqs) flat.insert(flat.end(), s.begin(), s.end());
        rows = last_logits(model.forward_cached(from_vector(flat, {B, P}, TensorOptions(dev)), cache));
    }
    for (int64_t step = 0; step < c.max_new_tokens; ++step) {
        if (!cache_ok) {
            // Sliding window over the last block_size tokens.
            int64_t T = std::min<int64_t>(int64_t(seqs[0].size()), ctx);
            std::vector<int32_t> flat;
            for (auto& s : seqs) flat.insert(flat.end(), s.end() - T, s.end());
            rows = last_logits(model.forward(from_vector(flat, {B, T}, TensorOptions(dev))));
        }
        std::vector<int32_t> next(static_cast<size_t>(B));
        bool any = false;
        for (int64_t b = 0; b < B; ++b) {
            next[size_t(b)] = sample_token(rows.data() + b * V, V, c, rng);
            if (done[size_t(b)]) continue;
            seqs[size_t(b)].push_back(next[size_t(b)]);
            if (on_token && !on_token(ids[size_t(b)], next[size_t(b)])) done[size_t(b)] = true;
            if (c.eos_token >= 0 && next[size_t(b)] == c.eos_token) done[size_t(b)] = true;
            any |= !done[size_t(b)];
        }
        if (!any) break;
        if (cache_ok && step + 1 < c.max_new_tokens)
            rows = last_logits(model.forward_cached(from_vector(next, {B, 1}, TensorOptions(dev)), cache));
    }
    return seqs;
}
}  // namespace

std::vector<std::vector<int32_t>> generate(nn::TransformerLM& model, const std::vector<std::vector<int32_t>>& prompts,
                                           const SamplingConfig& c, const TokenCallback& on_token) {
    BC_CHECK(c.max_new_tokens >= 0, InvalidArgument, "max_new_tokens must be >= 0");
    for (const auto& p : prompts) {
        BC_CHECK(!p.empty(), InvalidArgument, "generate: empty prompt");
        for (auto t : p)
            BC_CHECK(t >= 0 && t < model.config.vocab_size, InvalidArgument, "prompt token outside vocabulary");
    }
    bool was_training = model.is_training();
    model.eval();
    NoGradGuard ng;
    Rng rng(c.seed);
    std::map<size_t, std::vector<size_t>> by_len;
    for (size_t i = 0; i < prompts.size(); ++i) by_len[prompts[i].size()].push_back(i);
    std::vector<std::vector<int32_t>> out(prompts.size());
    for (auto& [len, ids] : by_len) {
        BC_CHECK(int64_t(len) <= model.config.block_size || !c.use_cache, InvalidArgument,
                 "prompt longer than block_size");
        auto res = generate_group(model, prompts, ids, c, rng, on_token);
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k]] = std::move(res[k]);
    }
    model.train(was_training);
    return out;
}

const char* quant_scheme_name(QuantScheme s) {
    switch (s) {
        case QuantScheme::None: return "none";
        case QuantScheme::Int8WeightOnly: return "int8_weight_only";
        case QuantScheme::Int4WeightOnly: return "int4_weight_only";
    }
    return "unknown";
}

void quantize(nn::TransformerLM& model, QuantScheme scheme) {
    switch (scheme) {
        case QuantScheme::None: return;
        case QuantScheme::Int8WeightOnly: model.quantize_int8(); return;
        case QuantScheme::Int4WeightOnly:
            fail(ErrorCode::Unsupported, "INT4 weight-only quantization is an interface placeholder and not implemented");
    }
}

void save_model(const std::string& path, nn::TransformerLM& model, const Json& extra) {
    NamedTensors t;
    for (const auto& [n, p] : model.named_parameters()) t.emplace_back(n, p);
    Json meta = Json::object();
    meta["kind"] = "model";
    meta["architecture"] = "TransformerLM";
    meta["config"] = Json::parse(model.config.to_json());
    meta["extra"] = extra;
    save_checkpoint(path, t, meta);
}

std::shared_ptr<nn::TransformerLM> load_model(const std::string& path, const Device& device) {
    CheckpointReader r(path);
    const Json& meta = r.metadata();
    std::string kind = meta.get("kind", std::string());
    BC_CHECK(kind == "model" || kind == "training_state", InvalidArgument, path + " does not contain a model");
    Json cfg = kind == "model"                  ? meta["config"]
               : meta["model_config"].is_object() ? meta["model_config"]
                                                   : meta["extra"]["model_config"];
    BC_CHECK(cfg.is_object(), InvalidArgument, path + " lacks a model configuration");
    nn::InitOptions init;
    init.device = device;
    Rng rng(0);
    init.rng = &rng;
    auto model = std::make_shared<nn::TransformerLM>(nn::TransformerConfig::from_json(cfg), init);
    model->load_state_dict(r.load_all(kind == "model" ? "" : "model.", device), true);
    model->eval();
    return model;
}

}  // namespace inference
}  // namespace bc
