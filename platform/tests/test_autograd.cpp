// Automatic differentiation: numerical gradient checks and semantics.
#include "test_framework.hpp"

using namespace bc;
using namespace bctest;

namespace {
Tensor leaf(const Shape& s, uint64_t seed, float lo = -1, float hi = 1) {
    Tensor t = from_vector(random_values(size_t(numel(s)), seed, lo, hi), s, TensorOptions(cpu()));
    t.set_requires_grad(true);
    return t;
}

void check(const char* what, const std::function<Tensor(const std::vector<Tensor>&)>& fn,
           const std::vector<Tensor>& in, double atol = 1e-6, double rtol = 1e-4) {
    auto r = gradcheck(fn, in, 1e-6, atol, rtol);
    if (!r.passed) throw std::runtime_error(std::string("gradcheck ") + what + ": " + r.report);
}
}  // namespace

BC_TEST(autograd_gradcheck_elementwise) {
    Tensor a = leaf({3, 4}, 1, 0.2f, 1.5f), b = leaf({4}, 2, 0.5f, 1.5f);
    for (const char* fn : {"exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid", "relu", "gelu", "gelu_tanh", "silu", "abs",
                           "square", "neg"}) {
        std::string f = fn;
        check(fn, [f](const std::vector<Tensor>& x) {
            Tensor y = add_scalar(x[0], f == "relu" || f == "abs" || f == "gelu" || f == "silu" || f == "gelu_tanh" ? -0.85 : 0.0);
            return call1("unary", {y}, Attrs().s("fn", f));
        }, {a});
    }
    check("pow", [](const std::vector<Tensor>& x) { return pow_scalar(x[0], 2.7); }, {a});
    check("clamp", [](const std::vector<Tensor>& x) { return clamp(x[0], 0.5, 1.1); }, {a});
    check("add", [](const std::vector<Tensor>& x) { return add(x[0], x[1]); }, {a, b});
    check("sub", [](const std::vector<Tensor>& x) { return sub(x[1], x[0]); }, {a, b});
    check("mul", [](const std::vector<Tensor>& x) { return mul(x[0], x[1]); }, {a, b});
    check("div", [](const std::vector<Tensor>& x) { return div(x[0], x[1]); }, {a, b});
    check("maximum", [](const std::vector<Tensor>& x) { return call1("binary", {x[0], x[1]}, Attrs().s("fn", "maximum")); },
          {a, b});
    check("chain", [](const std::vector<Tensor>& x) { return mul(tanh(x[0]), exp(neg(x[1]))); }, {a, b});
    Rng seeded(7);
    check("dropout", [](const std::vector<Tensor>& x) {
        Rng r(99);  // identical mask on every evaluation
        return dropout(x[0], 0.4, true, &r);
    }, {a});
}

BC_TEST(autograd_gradcheck_linear_algebra) {
    Tensor a = leaf({2, 3, 5}, 3), b = leaf({5, 4}, 4), w = leaf({4, 5}, 5), bias = leaf({4}, 6);
    check("matmul broadcast", [](const std::vector<Tensor>& x) { return matmul(x[0], x[1]); }, {a, b});
    check("matmul transposed", [](const std::vector<Tensor>& x) { return matmul(x[0], x[1].t()); }, {a, w});
    check("linear", [](const std::vector<Tensor>& x) { return linear(x[0], x[1], x[2]); }, {a, w, bias});
    check("sum dims", [](const std::vector<Tensor>& x) { return sum(x[0], {0, 2}, true); }, {a});
    check("mean", [](const std::vector<Tensor>& x) { return mean(x[0], {1}); }, {a});
    check("softmax", [](const std::vector<Tensor>& x) { return softmax(x[0], 1); }, {a});
    check("log_softmax", [](const std::vector<Tensor>& x) { return log_softmax(x[0], -1); }, {a});
    check("views", [](const std::vector<Tensor>& x) {
        return x[0].permute({2, 0, 1}).slice(0, 1, 5, 2).reshape({-1}).expand({2, 12});
    }, {a});
    check("cat", [](const std::vector<Tensor>& x) { return cat({x[0], mul_scalar(x[0], 2.0)}, 1); }, {a});
    check("select/unsqueeze", [](const std::vector<Tensor>& x) { return x[0].select(1, 2).unsqueeze(0); }, {a});
}

BC_TEST(autograd_gradcheck_nn_ops) {
    Tensor x = leaf({4, 6}, 7), w = leaf({6}, 8), b = leaf({6}, 9);
    check("layer_norm", [](const std::vector<Tensor>& v) { return layer_norm(v[0], v[1], v[2]); }, {x, w, b});
    check("layer_norm no affine", [](const std::vector<Tensor>& v) { return layer_norm(v[0], Tensor(), Tensor()); }, {x});
    check("rms_norm", [](const std::vector<Tensor>& v) { return rms_norm(v[0], v[1]); }, {x, w});
    Tensor table = leaf({5, 3}, 10);
    Tensor idx = from_vector<int32_t>({1, 4, 1, 0}, {2, 2});
    check("embedding (repeated index)", [idx](const std::vector<Tensor>& v) { return embedding(idx, v[0]); }, {table});
    Tensor t = from_vector<int32_t>({2, -100, 5, 0}, {4});
    check("cross_entropy", [t](const std::vector<Tensor>& v) { return cross_entropy(v[0], t); }, {x});
    check("mse", [](const std::vector<Tensor>& v) { return mse_loss(v[0], v[1]); }, {x, leaf({4, 6}, 11)});
    Tensor q = leaf({1, 2, 3, 4}, 12), k = leaf({1, 2, 3, 4}, 13), v = leaf({1, 2, 3, 4}, 14);
    check("causal attention", [](const std::vector<Tensor>& z) { return scaled_dot_product_attention(z[0], z[1], z[2], true); },
          {q, k, v});
}

BC_TEST(autograd_semantics) {
    Tensor a = leaf({3}, 20);
    // Accumulation across two backward passes.
    sum(mul(a, a)).backward();
    auto g1 = a.grad().to_vector<double>();
    sum(mul(a, a)).backward();
    auto g2 = a.grad().to_vector<double>();
    for (size_t i = 0; i < 3; ++i) EXPECT_NEAR(g2[i], 2 * g1[i], 1e-6);
    a.zero_grad();
    EXPECT(!a.grad().defined());
    // detach stops gradients; no_grad records nothing.
    Tensor d = mul(a.detach(), a);
    sum(d).backward();
    expect_close(a.grad(), a.detach(), 1e-7, 0, "detach");
    {
        NoGradGuard ng;
        Tensor y = mul(a, a);
        EXPECT(!y.requires_grad());
    }
    // Backward twice without retain_graph fails clearly.
    a.zero_grad();
    Tensor y = sum(exp(a));
    y.backward(Tensor(), true);
    y.backward();
    EXPECT_THROWS(y.backward(), InvalidArgument);
    // retain_grad on an intermediate.
    a.zero_grad();
    Tensor h = mul_scalar(a, 3.0);
    h.retain_grad();
    sum(square(h)).backward();
    expect_close(h.grad(), mul_scalar(h.detach(), 2.0), 1e-6, 1e-6, "retain_grad");
    // Shared input used twice and tied leaves get independent gradient buffers.
    Tensor p = leaf({2}, 21), q = leaf({2}, 22);
    Tensor s = add(p, q);
    sum(s).backward();
    EXPECT(p.grad().storage() != q.grad().storage());
    // In-place on a leaf requiring grad is rejected in grad mode.
    EXPECT_THROWS(scale_(p, 2.0), InvalidArgument);
    // grad() does not touch .grad
    p.zero_grad();
    auto gs = grad({sum(mul(p, p))}, {p});
    EXPECT(!p.grad().defined());
    expect_close(gs[0], mul_scalar(p.detach(), 2.0), 1e-6, 0, "grad()");
    // Non-scalar backward needs a gradient argument.
    EXPECT_THROWS(mul(p, p).backward(), InvalidArgument);
}

BC_TEST(autograd_memory_release) {
    auto backend = get_backend(Device::parse("cpu:4"));
    TensorOptions o(Device::parse("cpu:4"));
    uint64_t base = backend->stats().bytes_in_use;
    {
        Tensor x = randn({64, 64}, o);
        x.set_requires_grad(true);
        Tensor y = x;
        for (int i = 0; i < 5; ++i) y = tanh(matmul(y, x));
        Tensor loss = sum(y);
        auto node = loss.grad_fn();
        uint64_t peak_before = backend->stats().bytes_in_use;
        loss.backward();
        EXPECT(node->released);  // saved tensors freed after use
        EXPECT(backend->stats().bytes_in_use < peak_before + 64 * 64 * 4 * 2);
    }
    EXPECT(backend->stats().bytes_in_use == base);  // ownership: everything returned
}

BC_TEST(dev_backward_parity) {
    if (ctx.device.kind == DeviceKind::CPU) throw Skip{"parity test compares a device against the CPU reference"};
    // Small transformer-style graph; gradients on the device must match CPU.
    auto run = [&](const Device& dev, std::vector<std::vector<double>>* grads) {
        Rng r(5);
        auto mk = [&](const Shape& s, uint64_t seed) {
            Tensor t = from_vector(random_values(size_t(numel(s)), seed), s, TensorOptions(dev));
            t.set_requires_grad(true);
            return t;
        };
        Tensor x = mk({2, 5, 8}, 1), w1 = mk({16, 8}, 2), b1 = mk({16}, 3), w2 = mk({8, 16}, 4), g = mk({8}, 5), bb = mk({8}, 6);
        Tensor emb = mk({11, 8}, 7);
        Tensor idx = from_vector<int32_t>({1, 3, 10, 3, 0, 2, 2, 9, 4, 1}, {2, 5}, TensorOptions(dev));
        Tensor h = add(x, embedding(idx, emb));
        Tensor hn = layer_norm(h, g, bb);
        Tensor q = hn.reshape({2, 5, 2, 4}).permute({0, 2, 1, 3});
        Tensor att = scaled_dot_product_attention(q, q, q, true).permute({0, 2, 1, 3}).reshape({2, 5, 8});
        Tensor m = linear(gelu(linear(add(h, att), w1, b1)), w2);
        Rng dr(42);
        m = dropout(m, 0.25, true, &dr);
        Tensor logits = matmul(m, emb.t());
        Tensor tgt = from_vector<int32_t>({2, 3, 4, 5, 6, 7, 8, 9, 10, 0}, {10}, TensorOptions(dev));
        Tensor loss = cross_entropy(logits.reshape({10, 11}), tgt);
        loss.backward();
        for (auto t : {x, w1, b1, w2, g, bb, emb}) grads->push_back(t.grad().to_vector<double>());
        return loss.item();
    };
    std::vector<std::vector<double>> gc, gd;
    double lc = run(cpu(), &gc), ld = run(ctx.device, &gd);
    EXPECT_NEAR(lc, ld, 1e-5);
    for (size_t i = 0; i < gc.size(); ++i) expect_close(gd[i], gc[i], 2e-5, 2e-4, "gradient " + std::to_string(i));
}
