// BioCompute Inference — sampling, KV-cached generation, streaming and
// quantization interfaces.
#pragma once

#include "biocompute/checkpoint.hpp"
#include "biocompute/nn.hpp"

namespace bc {
namespace inference {

struct SamplingConfig {
    bool greedy = false;
    double temperature = 1.0;
    int64_t top_k = 0;        // 0 disables
    double top_p = 1.0;       // 1 disables nucleus filtering
    int64_t max_new_tokens = 32;
    int32_t eos_token = -1;   // stop when generated (-1: never)
    uint64_t seed = 0;
    bool use_cache = true;    // KV cache; false recomputes the full context
};

// Selects a token from one row of logits on the host.
int32_t sample_token(const float* logits, int64_t vocab, const SamplingConfig& config, Rng& rng);
// The post-filter probability distribution (for testing and diagnostics).
std::vector<double> sampling_distribution(const float* logits, int64_t vocab, const SamplingConfig& config);

// Streaming callback: (sequence index, token) -> continue?
using TokenCallback = std::function<bool(size_t sequence, int32_t token)>;

// Generates continuations. Prompts of equal length are decoded as one batch;
// differing lengths are grouped by length. Returns prompt + generated tokens.
std::vector<std::vector<int32_t>> generate(nn::TransformerLM& model, const std::vector<std::vector<int32_t>>& prompts,
                                           const SamplingConfig& config, const TokenCallback& on_token = nullptr);

enum class QuantScheme { None, Int8WeightOnly, Int4WeightOnly };
const char* quant_scheme_name(QuantScheme s);
// Applies a scheme to every Linear layer. Int8WeightOnly is implemented
// (CPU kernel; other devices fall back to CPU). Int4 throws Unsupported.
void quantize(nn::TransformerLM& model, QuantScheme scheme);

// Native inference bundle: model config + weights (+ optional tokenizer path).
void save_model(const std::string& path, nn::TransformerLM& model, const Json& extra = Json::object());
std::shared_ptr<nn::TransformerLM> load_model(const std::string& path, const Device& device = cpu());

}  // namespace inference
}  // namespace bc
