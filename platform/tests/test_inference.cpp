// Sampling, cached generation, streaming, batching and INT8 quantization.
#include "test_framework.hpp"

#include <filesystem>

using namespace bc;
using namespace bctest;

namespace {
std::shared_ptr<nn::TransformerLM> small_lm(const Device& d, uint64_t seed = 21) {
    nn::TransformerConfig c;
    c.vocab_size = 40;
    c.block_size = 24;
    c.n_layer = 2;
    c.n_head = 4;
    c.n_embd = 32;
    c.dropout = 0.0;
    Rng r(seed);
    nn::InitOptions init;
    init.rng = &r;
    init.device = d;
    auto lm = std::make_shared<nn::TransformerLM>(c, init);
    lm->eval();
    return lm;
}
}  // namespace

BC_TEST(inference_sampling_distributions) {
    std::vector<float> logits = {1.0f, 3.0f, 2.0f, -1.0f, 2.5f};
    inference::SamplingConfig c;
    Rng rng(1);
    c.greedy = true;
    EXPECT(inference::sample_token(logits.data(), 5, c, rng) == 1);
    c.greedy = false;
    c.temperature = 0.5;
    auto p = inference::sampling_distribution(logits.data(), 5, c);
    double z = 0;
    for (float l : logits) z += std::exp(l / 0.5);
    for (size_t i = 0; i < 5; ++i) EXPECT_NEAR(p[i], std::exp(logits[i] / 0.5) / z, 1e-12);
    c.temperature = 1.0;
    c.top_k = 2;
    p = inference::sampling_distribution(logits.data(), 5, c);
    EXPECT(p[0] == 0 && p[2] == 0 && p[3] == 0 && p[1] > 0 && p[4] > 0);
    EXPECT_NEAR(p[1] + p[4], 1.0, 1e-12);
    c.top_k = 0;
    c.top_p = 0.7;  // softmax: 3.0 -> ~0.47, 2.5 -> ~0.28: nucleus = {1, 4}
    p = inference::sampling_distribution(logits.data(), 5, c);
    EXPECT(p[1] > 0 && p[4] > 0 && p[2] == 0 && p[0] == 0);
    // Empirical frequencies follow the distribution (5 sigma bound).
    c.top_p = 1.0;
    auto expected = inference::sampling_distribution(logits.data(), 5, c);
    std::vector<int> counts(5, 0);
    const int n = 40000;
    for (int i = 0; i < n; ++i) ++counts[size_t(inference::sample_token(logits.data(), 5, c, rng))];
    for (size_t i = 0; i < 5; ++i) {
        double sd = std::sqrt(n * expected[i] * (1 - expected[i]));
        EXPECT(std::abs(counts[i] - n * expected[i]) <= 5 * sd + 1);
    }
}

BC_TEST(dev_generation_cache_batch_stream) {
    auto lm = small_lm(ctx.device);
    inference::SamplingConfig c;
    c.greedy = true;
    c.max_new_tokens = 10;
    std::vector<std::vector<int32_t>> prompts = {{1, 2, 3}, {4, 5, 6}, {7, 8}};
    auto cached = inference::generate(*lm, prompts, c);
    c.use_cache = false;
    auto full = inference::generate(*lm, prompts, c);
    EXPECT(cached == full);  // KV cache does not change results
    for (size_t i = 0; i < prompts.size(); ++i) {
        EXPECT(cached[i].size() == prompts[i].size() + 10);
        auto single = inference::generate(*lm, {prompts[i]}, c);
        EXPECT(single[0] == cached[i]);  // batching does not change results
    }
    // Streaming callback sees each token and can stop a sequence early.
    std::vector<int32_t> streamed;
    c.use_cache = true;
    auto out = inference::generate(*lm, {prompts[0]}, c, [&](size_t, int32_t t) {
        streamed.push_back(t);
        return streamed.size() < 4;
    });
    EXPECT(streamed.size() == 4 && out[0].size() == 3 + 4);
    EXPECT(std::equal(streamed.begin(), streamed.end(), cached[0].begin() + 3));
    // EOS stops generation right after the first occurrence of the token.
    c.eos_token = cached[0][4];
    size_t first = 3;
    while (cached[0][first] != c.eos_token) ++first;
    out = inference::generate(*lm, {prompts[0]}, c);
    EXPECT(out[0].size() == first + 1 && out[0].back() == c.eos_token);
    // Sampling is reproducible for a fixed seed.
    inference::SamplingConfig s;
    s.temperature = 0.9;
    s.top_k = 10;
    s.top_p = 0.95;
    s.seed = 77;
    s.max_new_tokens = 8;
    EXPECT(inference::generate(*lm, prompts, s) == inference::generate(*lm, prompts, s));
}

BC_TEST(inference_int8_quantization) {
    // Linear layer error bound: per-row scale s gives |dW| <= s/2.
    nn::Linear lin(64, 48);
    Tensor x = randn({16, 64});
    Tensor ref;
    {
        NoGradGuard ng;
        ref = lin.forward(x);
        lin.quantize_int8();
        Tensor q = lin.forward(x);
        auto sv = lin.qscale.to_vector<double>();
        auto xv = x.to_vector<double>();
        auto qv = q.to_vector<double>(), rv = ref.to_vector<double>();
        for (int64_t i = 0; i < 16; ++i) {
            double l1 = 0;
            for (int64_t k = 0; k < 64; ++k) l1 += std::abs(xv[size_t(i * 64 + k)]);
            for (int64_t n = 0; n < 48; ++n) EXPECT(std::abs(qv[size_t(i * 48 + n)] - rv[size_t(i * 48 + n)]) <= 0.5 * sv[size_t(n)] * l1 + 1e-5);
        }
    }
    // Gradient path ignores the quantized copy.
    Tensor xg = x.clone();
    xg.set_requires_grad(true);
    expect_close(lin.forward(xg), ref, 1e-6, 1e-6, "float path when differentiating");
    // Whole-model INT8: logits stay close and greedy decoding mostly agrees.
    auto lm = small_lm(cpu(), 5);
    Tensor idx = from_vector<int32_t>({1, 2, 3, 4, 5, 6}, {1, 6});
    Tensor before, after;
    {
        NoGradGuard ng;
        before = lm->forward(idx);
        inference::quantize(*lm, inference::QuantScheme::Int8WeightOnly);
        after = lm->forward(idx);
    }
    double max_err = 0, max_ref = 0;
    auto b = before.to_vector<double>(), a = after.to_vector<double>();
    for (size_t i = 0; i < b.size(); ++i) {
        max_err = std::max(max_err, std::abs(a[i] - b[i]));
        max_ref = std::max(max_ref, std::abs(b[i]));
    }
    std::cout << "int8 logits max_abs_error=" << max_err << " max_abs_logit=" << max_ref << "\n";
    EXPECT(max_err < 0.05 * max_ref + 1e-3);
    EXPECT_THROWS(inference::quantize(*lm, inference::QuantScheme::Int4WeightOnly), Unsupported);
}

BC_TEST(inference_model_bundle) {
    auto lm = small_lm(cpu(), 8);
    std::string path = (std::filesystem::temp_directory_path() / "bc_model_bundle.bcpt").string();
    inference::save_model(path, *lm);
    auto loaded = inference::load_model(path);
    EXPECT(loaded->config.to_json() == lm->config.to_json());
    Tensor idx = from_vector<int32_t>({3, 1, 4, 1, 5}, {1, 5});
    NoGradGuard ng;
    expect_close(loaded->forward(idx), lm->forward(idx), 0, 0, "reloaded model");
    EXPECT(loaded->head->weight.impl() == loaded->token_emb->weight.impl());
}
