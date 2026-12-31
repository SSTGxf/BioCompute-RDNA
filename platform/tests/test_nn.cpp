// Neural network modules, optimizers and schedules.
#include "test_framework.hpp"

using namespace bc;
using namespace bctest;

BC_TEST(nn_modules_and_state_dict) {
    Rng r(1);
    nn::InitOptions init;
    init.rng = &r;
    auto seq = std::make_shared<nn::Sequential>(std::vector<nn::ModulePtr>{
        std::make_shared<nn::Linear>(6, 10, true, init), std::make_shared<nn::GELU>(),
        std::make_shared<nn::LayerNorm>(10, 1e-5, true, init), std::make_shared<nn::Linear>(10, 3, false, init)});
    EXPECT(seq->num_parameters() == 6 * 10 + 10 + 10 + 10 + 10 * 3);
    auto names = seq->named_parameters();
    EXPECT(names[0].first == "0.weight" && names.back().first == "3.weight");
    Tensor x = randn({4, 6});
    Tensor y = seq->forward(x);
    EXPECT(y.shape() == Shape({4, 3}));
    // state_dict round trip into a freshly initialised clone
    Rng r2(2);
    init.rng = &r2;
    auto other = std::make_shared<nn::Sequential>(std::vector<nn::ModulePtr>{
        std::make_shared<nn::Linear>(6, 10, true, init), std::make_shared<nn::GELU>(),
        std::make_shared<nn::LayerNorm>(10, 1e-5, true, init), std::make_shared<nn::Linear>(10, 3, false, init)});
    other->load_state_dict(seq->state_dict());
    expect_close(other->forward(x), y, 0, 0, "state_dict round trip");
    auto bad = seq->state_dict();
    bad.erase("0.bias");
    EXPECT_THROWS(other->load_state_dict(bad), InvalidArgument);
    // JSON construction through the module registry, including a custom layer type.
    nn::register_module_type("Scale2", [](const Json&, const nn::InitOptions&) -> nn::ModulePtr {
        struct Scale2 : nn::Module {
            std::string type_name() const override { return "Scale2"; }
            Tensor forward(const Tensor& t) override { return mul_scalar(t, 2.0); }
        };
        return std::make_shared<Scale2>();
    });
    auto built = nn::sequential_from_json(Json::parse(
        R"([{"type":"Linear","in_features":6,"out_features":4},{"type":"Scale2"},{"type":"SiLU"},{"type":"Dropout","p":0.5}])"));
    built->eval();
    EXPECT(built->forward(x).shape() == Shape({4, 4}));
    EXPECT_THROWS(nn::create_module("NoSuchLayer", Json::object()), InvalidArgument);
}

BC_TEST(nn_transformer_sinclair_layout) {
    nn::TransformerConfig sinclair;  // defaults = Sinclair v0.1 architecture
    EXPECT(sinclair.parameter_count() == 54419200);
    nn::TransformerConfig c;
    c.vocab_size = 50;
    c.block_size = 16;
    c.n_layer = 2;
    c.n_head = 2;
    c.n_embd = 16;
    c.dropout = 0.0;
    Rng r(3);
    nn::InitOptions init;
    init.rng = &r;
    nn::TransformerLM lm(c, init);
    EXPECT(lm.num_parameters() == c.parameter_count());
    auto sd = lm.state_dict();
    for (const char* key : {"token_emb.weight", "pos_emb.weight", "blocks.0.ln1.weight", "blocks.0.attn.key.weight",
                            "blocks.0.attn.query.weight", "blocks.0.attn.value.weight", "blocks.0.attn.proj.bias",
                            "blocks.1.mlp.0.weight", "blocks.1.mlp.2.bias", "ln_f.weight", "head.weight"})
        EXPECT(sd.count(key));
    EXPECT(lm.head->weight.impl() == lm.token_emb->weight.impl());  // tied
    Tensor idx = from_vector<int32_t>({1, 2, 3, 4, 5, 6, 7, 8}, {2, 4});
    Tensor logits = lm.forward(idx);
    EXPECT(logits.shape() == Shape({2, 4, 50}));
    // Causality: changing a later token must not change earlier logits.
    Tensor idx2 = from_vector<int32_t>({1, 2, 3, 9, 5, 6, 7, 8}, {2, 4});
    Tensor l2 = lm.forward(idx2);
    expect_close(l2.slice(1, 0, 3), logits.slice(1, 0, 3), 1e-6, 0, "causal prefix");
    // KV-cached incremental decoding equals the full forward.
    auto cache = lm.make_cache(2);
    Tensor a = lm.forward_cached(idx.slice(1, 0, 3).contiguous(), cache);
    Tensor b = lm.forward_cached(idx.slice(1, 3, 4).contiguous(), cache);
    expect_close(cat({a, b}, 1), logits, 1e-5, 1e-5, "kv cache");
    // Tied gradient: embedding receives gradient from both uses.
    Tensor loss = lm.loss(idx, from_vector<int32_t>({2, 3, 4, 5, 6, 7, 8, 9}, {2, 4}));
    loss.backward();
    EXPECT(lm.token_emb->weight.grad().defined());
    EXPECT(std::isfinite(loss.item()) && loss.item() > 3.0);  // ~ln(50) at init
    EXPECT_THROWS(lm.forward(zeros({1, 17}, TensorOptions(DType::I32))), InvalidArgument);
}

BC_TEST(optim_adamw_sgd_reference) {
    // AdamW against a hand-written double-precision implementation.
    std::vector<double> p = {0.5, -1.0, 2.0}, m(3, 0), v(3, 0);
    std::vector<std::vector<double>> grads = {{0.1, -0.2, 0.3}, {0.05, 0.4, -0.1}, {-0.3, 0.0, 0.2}};
    Tensor tp = from_vector<double>(p, {3});
    tp.set_requires_grad(true);
    optim::AdamWOptions o;
    o.lr = 0.01;
    o.beta1 = 0.9;
    o.beta2 = 0.95;
    o.weight_decay = 0.1;
    optim::AdamW opt({tp}, o);
    for (size_t t = 0; t < grads.size(); ++t) {
        tp.set_grad(from_vector<double>(grads[t], {3}));
        opt.step();
        double bc1 = 1 - std::pow(0.9, double(t + 1)), bc2 = 1 - std::pow(0.95, double(t + 1));
        for (size_t i = 0; i < 3; ++i) {
            double g = grads[t][i];
            p[i] *= 1 - o.lr * o.weight_decay;
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.95 * v[i] + 0.05 * g * g;
            p[i] -= o.lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + o.eps);
        }
    }
    expect_close(tp.detach(), p, 1e-12, 1e-12, "AdamW");
    // SGD with momentum and Nesterov.
    std::vector<double> q = {1.0, -2.0}, buf(2, 0);
    Tensor tq = from_vector<double>(q, {2});
    tq.set_requires_grad(true);
    optim::SGDOptions so;
    so.lr = 0.1;
    so.momentum = 0.9;
    so.nesterov = true;
    so.weight_decay = 0.01;
    optim::SGD sgd({tq}, so);
    for (int t = 0; t < 3; ++t) {
        std::vector<double> g = {0.3 * (t + 1), -0.1};
        tq.set_grad(from_vector<double>(g, {2}));
        sgd.step();
        for (size_t i = 0; i < 2; ++i) {
            double d = g[i] + 0.01 * q[i];
            buf[i] = t == 0 ? d : 0.9 * buf[i] + d;
            q[i] -= 0.1 * (d + 0.9 * buf[i]);
        }
    }
    expect_close(tq.detach(), q, 1e-12, 1e-12, "SGD nesterov");
}

BC_TEST(optim_schedules_clipping_scaler) {
    // BioLLM src/train.py schedule, re-implemented independently.
    auto biollm = [](int64_t step, double lr, double min_lr, int64_t warmup, int64_t steps) {
        if (step < warmup) return lr * double(step) / double(std::max<int64_t>(1, warmup));
        double progress = double(step - warmup) / double(std::max<int64_t>(1, steps - warmup));
        double cosine = 0.5 * (1 + std::cos(3.14159265358979323846 * std::min(1.0, progress)));
        return min_lr + (lr - min_lr) * cosine;
    };
    optim::WarmupCosine s(3e-4, 3e-5, 50, 500);
    for (int64_t st : {0, 1, 25, 49, 50, 51, 200, 499, 500, 800}) EXPECT_NEAR(s.lr_at(st), biollm(st, 3e-4, 3e-5, 50, 500), 1e-15);
    optim::StepLR step(1.0, 10, 0.5);
    EXPECT_NEAR(step.lr_at(25), 0.25, 1e-15);
    // Gradient clipping to a global norm.
    Tensor a = from_vector<float>({3, 0}, {2}), b = from_vector<float>({0, 4}, {2});
    a.set_requires_grad(true);
    b.set_requires_grad(true);
    a.set_grad(from_vector<float>({3, 0}, {2}));
    b.set_grad(from_vector<float>({0, 4}, {2}));
    Tensor norm = optim::clip_grad_norm({a, b}, 1.0);
    EXPECT_NEAR(norm.item(), 5.0, 1e-6);
    expect_close(a.grad(), std::vector<double>{0.6, 0}, 1e-6, 0, "clip a");
    expect_close(b.grad(), std::vector<double>{0, 0.8}, 1e-6, 0, "clip b");
    // GradScaler skips steps with non-finite gradients and backs off.
    Tensor p = from_vector<float>({1, 1}, {2});
    p.set_requires_grad(true);
    optim::SGD sgd({p}, optim::SGDOptions{0.1});
    optim::GradScaler scaler(1024.0);
    p.set_grad(from_vector<float>({INFINITY, 1}, {2}));
    EXPECT(!scaler.step(sgd));
    EXPECT(scaler.current_scale() == 512.0 && scaler.skipped_steps() == 1);
    expect_close(p.detach(), std::vector<double>{1, 1}, 0, 0, "skipped step leaves params");
    p.set_grad(from_vector<float>({512, 512}, {2}));  // scaled grads of 1.0
    EXPECT(scaler.step(sgd));
    expect_close(p.detach(), std::vector<double>{0.9, 0.9}, 1e-6, 0, "unscaled step");
}

BC_TEST(dev_module_to_device_keeps_identity) {
    if (ctx.device.kind == DeviceKind::CPU) throw Skip{"needs a non-CPU device"};
    nn::Linear lin(5, 3);
    Tensor w = lin.weight;
    optim::AdamW opt(lin.parameters());
    Tensor x = randn({4, 5});
    Tensor ref = lin.forward(x).detach();
    lin.to(ctx.device);
    EXPECT(w.device() == ctx.device && lin.weight.impl() == w.impl());
    Tensor y = lin.forward(x.to(ctx.device));
    expect_close(y, ref, 1e-5, 1e-5, "moved module output");
    sum(y).backward();
    opt.step();  // optimizer state follows the parameters
    EXPECT(lin.weight.device() == ctx.device);
}
