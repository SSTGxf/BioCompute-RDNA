// Tensor library tests against independent host reference implementations.
#include "test_framework.hpp"

using namespace bc;
using namespace bctest;

namespace {
Tensor on(const std::vector<float>& v, const Shape& s, const Device& d) { return from_vector(v, s, TensorOptions(d)); }

// Reference strided read of a row-major host buffer.
double ref_at(const std::vector<float>& v, const Shape& shape, const std::vector<int64_t>& idx) {
    int64_t off = 0, stride = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        off += idx[d] * stride;
        stride *= shape[d];
    }
    return v[size_t(off)];
}
}  // namespace

BC_TEST(dev_views_and_layout) {
    auto v = random_values(2 * 3 * 4, 1);
    Tensor x = on(v, {2, 3, 4}, ctx.device);
    // transpose(0,2) -> [4,3,2]
    Tensor t = x.transpose(0, 2);
    EXPECT(t.shape() == Shape({4, 3, 2}));
    EXPECT(!t.is_contiguous());
    std::vector<double> ref, ref_t;
    for (int64_t i = 0; i < 4; ++i)
        for (int64_t j = 0; j < 3; ++j)
            for (int64_t k = 0; k < 2; ++k) ref_t.push_back(ref_at(v, {2, 3, 4}, {k, j, i}));
    expect_close(t.contiguous(), ref_t, 0, 0, "transpose");
    // slice with step
    Tensor s = x.slice(2, 1, 4, 2);  // indices 1,3
    ref.clear();
    for (int64_t a = 0; a < 2; ++a)
        for (int64_t b = 0; b < 3; ++b)
            for (int64_t c : {1, 3}) ref.push_back(ref_at(v, {2, 3, 4}, {a, b, c}));
    expect_close(s, ref, 0, 0, "slice step");
    // negative bounds
    expect_close(x.slice(1, -2, 3), x.slice(1, 1, 3), 0, 0, "negative slice");
    // reshape of a non-contiguous view copies
    Tensor r = t.reshape({-1});
    EXPECT(r.numel() == 24 && r.is_contiguous());
    expect_close(r, ref_t, 0, 0, "reshape of strided view");
    // select / unsqueeze / squeeze / flatten / expand
    Tensor sel = x.select(1, 2);
    EXPECT(sel.shape() == Shape({2, 4}));
    ref.clear();
    for (int64_t a = 0; a < 2; ++a)
        for (int64_t c = 0; c < 4; ++c) ref.push_back(ref_at(v, {2, 3, 4}, {a, 2, c}));
    expect_close(sel, ref, 0, 0, "select");
    EXPECT(sel.unsqueeze(0).shape() == Shape({1, 2, 4}));
    EXPECT(sel.unsqueeze(0).squeeze(0).shape() == Shape({2, 4}));
    EXPECT(x.flatten(1).shape() == Shape({2, 12}));
    Tensor col = on({1, 2, 3}, {3, 1}, ctx.device);
    Tensor e = col.expand({3, 4});
    expect_close(e, std::vector<double>{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}, 0, 0, "expand");
    EXPECT_THROWS(x.view({4, 6}).transpose(0, 1).view({24}), InvalidArgument);
    EXPECT_THROWS(x.reshape({5, 5}), ShapeMismatch);
}

BC_TEST(dev_elementwise_reference) {
    auto av = random_values(5 * 7, 2, 0.1f, 2.0f);
    auto bv = random_values(7, 3, 0.5f, 1.5f);
    Tensor a = on(av, {5, 7}, ctx.device), b = on(bv, {7}, ctx.device);
    auto ref2 = [&](auto f) {
        std::vector<double> r;
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 7; ++j) r.push_back(f(double(av[size_t(i * 7 + j)]), double(bv[size_t(j)])));
        return r;
    };
    double tol = ctx.device.kind == DeviceKind::CPU ? 1e-6 : 2e-5;
    expect_close(add(a, b), ref2([](double x, double y) { return x + y; }), tol, tol, "add broadcast");
    expect_close(sub(a, b), ref2([](double x, double y) { return x - y; }), tol, tol, "sub");
    expect_close(mul(a, b), ref2([](double x, double y) { return x * y; }), tol, tol, "mul");
    expect_close(div(a, b), ref2([](double x, double y) { return x / y; }), tol, tol, "div");
    auto ref1 = [&](auto f) {
        std::vector<double> r;
        for (float x : av) r.push_back(f(double(x)));
        return r;
    };
    expect_close(exp(a), ref1([](double x) { return std::exp(x); }), tol, tol, "exp");
    expect_close(log(a), ref1([](double x) { return std::log(x); }), tol, tol, "log");
    expect_close(sqrt(a), ref1([](double x) { return std::sqrt(x); }), tol, tol, "sqrt");
    expect_close(rsqrt(a), ref1([](double x) { return 1 / std::sqrt(x); }), tol, tol, "rsqrt");
    expect_close(tanh(a), ref1([](double x) { return std::tanh(x); }), tol, tol, "tanh");
    expect_close(sigmoid(a), ref1([](double x) { return 1 / (1 + std::exp(-x)); }), tol, tol, "sigmoid");
    Tensor c = add_scalar(a, -1.0);
    auto cv = c.to_vector<double>();
    auto refc = [&](auto f) {
        std::vector<double> r;
        for (double x : cv) r.push_back(f(x));
        return r;
    };
    expect_close(relu(c), refc([](double x) { return x > 0 ? x : 0; }), tol, tol, "relu");
    expect_close(gelu(c), refc([](double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); }), 1e-5, 1e-5, "gelu");
    expect_close(gelu(c, true), refc([](double x) {
                     return 0.5 * x * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)));
                 }),
                 1e-5, 1e-5, "gelu_tanh");
    expect_close(silu(c), refc([](double x) { return x / (1 + std::exp(-x)); }), tol, tol, "silu");
    expect_close(abs(c), refc([](double x) { return std::abs(x); }), tol, tol, "abs");
    expect_close(square(c), refc([](double x) { return x * x; }), tol, tol, "square");
    expect_close(pow_scalar(c, 3.0), refc([](double x) { return x * x * x; }), 1e-5, 1e-5, "pow3 negative base");
    expect_close(clamp(c, -0.2, 0.3), refc([](double x) { return std::min(std::max(x, -0.2), 0.3); }), tol, tol, "clamp");
    expect_close(mul_scalar(c, 2.5), refc([](double x) { return 2.5 * x; }), tol, tol, "mul_scalar");
    expect_close(neg(c), refc([](double x) { return -x; }), 0, 0, "neg");
    // Strided (transposed) operands with broadcasting along a different axis.
    Tensor at = a.t();  // [7,5]
    Tensor bc2 = on({1, 2, 3, 4, 5}, {5}, ctx.device);
    std::vector<double> r;
    for (int j = 0; j < 7; ++j)
        for (int i = 0; i < 5; ++i) r.push_back(double(av[size_t(i * 7 + j)]) * double(i + 1));
    expect_close(mul(at, bc2), r, tol, tol, "strided broadcast");
}

BC_TEST(dev_matmul_reference) {
    // Batched + broadcast batch + transposed operand, odd sizes.
    int64_t B = 3, M = 17, K = 33, N = 9;
    auto av = random_values(size_t(B * M * K), 4), bv = random_values(size_t(K * N), 5);
    Tensor a = on(av, {B, M, K}, ctx.device), b = on(bv, {K, N}, ctx.device);
    std::vector<double> ref(size_t(B * M * N), 0.0);
    for (int64_t bi = 0; bi < B; ++bi)
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j) {
                double s = 0;
                for (int64_t k = 0; k < K; ++k) s += double(av[size_t((bi * M + i) * K + k)]) * double(bv[size_t(k * N + j)]);
                ref[size_t((bi * M + i) * N + j)] = s;
            }
    expect_close(matmul(a, b), ref, 1e-4, 1e-4, "batched broadcast matmul");
    // B given transposed in memory: bt is [N,K] -> use bt.t()
    Tensor bt = on(bv, {K, N}, ctx.device).t().contiguous();
    expect_close(matmul(a, bt.t()), ref, 1e-4, 1e-4, "transposed rhs");
    // vector cases
    Tensor v = on(std::vector<float>(av.begin(), av.begin() + K), {K}, ctx.device);
    Tensor mv = matmul(b.t(), v);  // [N]
    std::vector<double> rv(size_t(N), 0);
    for (int64_t j = 0; j < N; ++j)
        for (int64_t k = 0; k < K; ++k) rv[size_t(j)] += double(bv[size_t(k * N + j)]) * double(av[size_t(k)]);
    expect_close(mv, rv, 1e-4, 1e-4, "matrix-vector");
    // linear with bias equals x W^T + b
    auto wv = random_values(size_t(N * K), 6), biasv = random_values(size_t(N), 7);
    Tensor w = on(wv, {N, K}, ctx.device), bias = on(biasv, {N}, ctx.device);
    Tensor y = linear(a, w, bias);
    EXPECT(y.shape() == Shape({B, M, N}));
    std::vector<double> ry;
    for (int64_t r = 0; r < B * M; ++r)
        for (int64_t j = 0; j < N; ++j) {
            double s = biasv[size_t(j)];
            for (int64_t k = 0; k < K; ++k) s += double(av[size_t(r * K + k)]) * double(wv[size_t(j * K + k)]);
            ry.push_back(s);
        }
    expect_close(y, ry, 1e-4, 1e-4, "linear");
    EXPECT_THROWS(matmul(a, on(bv, {N, K}, ctx.device)), ShapeMismatch);
}

BC_TEST(dev_reductions_and_softmax) {
    int64_t R = 6, C = 300;  // C > workgroup size exercises strided accumulation
    auto xv = random_values(size_t(R * C), 8, -3, 3);
    Tensor x = on(xv, {R, C}, ctx.device);
    std::vector<double> rs(size_t(R), 0), cs(size_t(C), 0), mx(size_t(R), -1e30);
    std::vector<int32_t> am(size_t(R), 0);
    double total = 0;
    for (int64_t i = 0; i < R; ++i)
        for (int64_t j = 0; j < C; ++j) {
            double v = xv[size_t(i * C + j)];
            rs[size_t(i)] += v;
            cs[size_t(j)] += v;
            total += v;
            if (v > mx[size_t(i)]) {
                mx[size_t(i)] = v;
                am[size_t(i)] = int32_t(j);
            }
        }
    expect_close(sum(x, {1}), rs, 1e-4, 1e-5, "row sum");
    expect_close(sum(x, {0}), cs, 1e-4, 1e-5, "column sum");
    expect_close(sum(x), std::vector<double>{total}, 1e-3, 1e-5, "total sum");
    expect_close(mean(x, {1}, true), [&] {
        std::vector<double> r;
        for (double v : rs) r.push_back(v / double(C));
        return r;
    }(), 1e-5, 1e-5, "mean keepdim");
    EXPECT(mean(x, {1}, true).shape() == Shape({R, 1}));
    expect_close(max_values(x, 1), mx, 0, 0, "max");
    auto got_am = argmax(x, -1).to_vector<int32_t>();
    EXPECT(got_am == am);
    // Large single-row reduction exercises the two-pass path on devices.
    auto big = random_values(100000, 9);
    double bs = 0;
    for (float v : big) bs += v;
    expect_close(sum(on(big, {100000}, ctx.device)), std::vector<double>{bs}, 1e-2, 1e-4, "large sum");
    // softmax / log_softmax along both dims
    std::vector<double> sm(xv.size()), lsm(xv.size());
    for (int64_t i = 0; i < R; ++i) {
        double m = -1e30, z = 0;
        for (int64_t j = 0; j < C; ++j) m = std::max(m, double(xv[size_t(i * C + j)]));
        for (int64_t j = 0; j < C; ++j) z += std::exp(double(xv[size_t(i * C + j)]) - m);
        for (int64_t j = 0; j < C; ++j) {
            sm[size_t(i * C + j)] = std::exp(double(xv[size_t(i * C + j)]) - m) / z;
            lsm[size_t(i * C + j)] = double(xv[size_t(i * C + j)]) - m - std::log(z);
        }
    }
    expect_close(softmax(x, -1), sm, 1e-6, 1e-4, "softmax");
    expect_close(log_softmax(x, 1), lsm, 1e-5, 1e-5, "log_softmax");
    expect_close(softmax(x.t(), 0).t(), sm, 1e-6, 1e-4, "softmax dim 0");
    Tensor inf = on({0, -INFINITY, 1}, {1, 3}, ctx.device);
    auto sv = softmax(inf).to_vector<double>();
    EXPECT(sv[1] == 0 && std::abs(sv[0] + sv[2] - 1) < 1e-6);
    // non-finite detection
    Tensor bad = on({1, NAN, 2, INFINITY}, {4}, ctx.device);
    EXPECT(nonfinite_count(bad).item() == 2);
}

BC_TEST(dev_norms_embedding_losses) {
    int64_t R = 5, D = 37;
    auto xv = random_values(size_t(R * D), 10, -2, 2), wv = random_values(size_t(D), 11), bv = random_values(size_t(D), 12);
    Tensor x = on(xv, {R, D}, ctx.device), w = on(wv, {D}, ctx.device), b = on(bv, {D}, ctx.device);
    std::vector<double> ln, rms;
    for (int64_t i = 0; i < R; ++i) {
        double mu = 0, var = 0, ms = 0;
        for (int64_t j = 0; j < D; ++j) mu += xv[size_t(i * D + j)];
        mu /= double(D);
        for (int64_t j = 0; j < D; ++j) {
            double d = xv[size_t(i * D + j)] - mu;
            var += d * d;
            ms += double(xv[size_t(i * D + j)]) * xv[size_t(i * D + j)];
        }
        var /= double(D);
        ms /= double(D);
        for (int64_t j = 0; j < D; ++j) {
            ln.push_back((xv[size_t(i * D + j)] - mu) / std::sqrt(var + 1e-5) * wv[size_t(j)] + bv[size_t(j)]);
            rms.push_back(xv[size_t(i * D + j)] / std::sqrt(ms + 1e-6) * wv[size_t(j)]);
        }
    }
    expect_close(layer_norm(x, w, b), ln, 1e-5, 1e-4, "layer_norm");
    expect_close(rms_norm(x, w), rms, 1e-5, 1e-4, "rms_norm");
    // embedding gather
    Tensor table = on(xv, {R, D}, ctx.device);
    Tensor idx = from_vector<int32_t>({4, 0, 4, 2}, {2, 2}, TensorOptions(ctx.device));
    Tensor emb = embedding(idx, table);
    EXPECT(emb.shape() == Shape({2, 2, D}));
    std::vector<double> er;
    for (int32_t r : {4, 0, 4, 2})
        for (int64_t j = 0; j < D; ++j) er.push_back(xv[size_t(r * D + j)]);
    expect_close(emb, er, 0, 0, "embedding");
    // cross entropy with ignore_index
    Tensor tg = from_vector<int32_t>({3, -100, 0, 36, 5}, {5}, TensorOptions(ctx.device));
    double ce = 0;
    int valid = 0;
    std::vector<int32_t> tv = {3, -100, 0, 36, 5};
    for (int64_t i = 0; i < R; ++i) {
        if (tv[size_t(i)] == -100) continue;
        double m = -1e30, z = 0;
        for (int64_t j = 0; j < D; ++j) m = std::max(m, double(xv[size_t(i * D + j)]));
        for (int64_t j = 0; j < D; ++j) z += std::exp(double(xv[size_t(i * D + j)]) - m);
        ce += std::log(z) + m - xv[size_t(i * D + tv[size_t(i)])];
        ++valid;
    }
    expect_close(cross_entropy(x, tg), std::vector<double>{ce / valid}, 1e-5, 1e-5, "cross_entropy");
    // mse
    double mse = 0;
    for (int64_t i = 0; i < R * D; ++i) mse += (xv[size_t(i)] - 0.5) * (xv[size_t(i)] - 0.5);
    expect_close(mse_loss(x, full({R, D}, 0.5, TensorOptions(ctx.device))), std::vector<double>{mse / double(R * D)}, 1e-5,
                 1e-5, "mse");
}

BC_TEST(dev_cat_copy_fill_inplace) {
    Tensor a = on({1, 2, 3, 4}, {2, 2}, ctx.device), b = on({5, 6}, {1, 2}, ctx.device);
    expect_close(cat({a, b}, 0), std::vector<double>{1, 2, 3, 4, 5, 6}, 0, 0, "cat dim0");
    expect_close(cat({a, a}, 1), std::vector<double>{1, 2, 1, 2, 3, 4, 3, 4}, 0, 0, "cat dim1");
    Tensor z = zeros({3, 4}, TensorOptions(ctx.device));
    copy_(z.slice(1, 1, 3), on({9, 8}, {2}, ctx.device));  // broadcast into a strided view
    expect_close(z, std::vector<double>{0, 9, 8, 0, 0, 9, 8, 0, 0, 9, 8, 0}, 0, 0, "copy_ strided broadcast");
    fill_(z.slice(0, 2, 3), 7.0);
    expect_close(z.select(0, 2), std::vector<double>{7, 7, 7, 7}, 0, 0, "fill_ view");
    add_(z, on({1, 1, 1, 1}, {4}, ctx.device), 2.0);
    expect_close(z.select(0, 0), std::vector<double>{2, 11, 10, 2}, 0, 0, "add_ broadcast");
    scale_(z, 0.5);
    expect_close(z.select(0, 0), std::vector<double>{1, 5.5, 5, 1}, 0, 0, "scale_");
}

BC_TEST(dev_dtype_f16_and_transfers) {
    std::vector<float> v = {0.5f, -1.25f, 65504.f, 1e-3f, 3.14159f};
    Tensor x = on(v, {5}, ctx.device);
    Tensor h = x.to(DType::F16);
    EXPECT(h.dtype() == DType::F16);
    std::vector<double> ref;
    for (float f : v) ref.push_back(double(half_to_float(float_to_half(f))));
    expect_close(h.to(DType::F32), ref, 0, 0, "f16 round trip");
    // Arithmetic on F16 storage is computed through F32 promotion and returns F16.
    Tensor s = add(h, h);
    EXPECT(s.dtype() == DType::F16);
    std::vector<double> r2;
    for (double f : ref) r2.push_back(double(half_to_float(float_to_half(float(2 * f)))));
    expect_close(s.to(DType::F32), r2, 0, 0, "f16 add");
    // int32 round trip and casts
    Tensor i = from_vector<int32_t>({-3, 0, 7}, {3}, TensorOptions(ctx.device));
    expect_close(i.to(DType::F32), std::vector<double>{-3, 0, 7}, 0, 0, "int->float");
    EXPECT(on({-2.7f, 3.9f}, {2}, ctx.device).to(DType::I32).to_vector<int32_t>() == std::vector<int32_t>({-2, 3}));
    // device round trip preserves values and strides become dense
    Tensor t = on(random_values(12, 13), {3, 4}, ctx.device).t();
    Tensor back = t.to(cpu()).to(ctx.device);
    expect_close(back, t, 0, 0, "transfer of a strided view");
    Tensor d = on(v, {5}, ctx.device).to(DType::F64);
    expect_close(mul(d, d), [&] {
        std::vector<double> r;
        for (float f : v) r.push_back(double(f) * double(f));
        return r;
    }(), 0, 1e-15, "f64 compute");
}

BC_TEST(core_half_conversion_exhaustive) {
    // Every finite half value must survive half -> float -> half.
    for (uint32_t h = 0; h < 65536; ++h) {
        uint16_t v = uint16_t(h);
        if (((v >> 10) & 0x1f) == 0x1f) continue;
        EXPECT(float_to_half(half_to_float(v)) == v);
    }
    EXPECT(float_to_half(1e6f) == 0x7c00);
    EXPECT(std::isnan(half_to_float(float_to_half(NAN))));
    EXPECT(half_to_float(float_to_half(5.96046448e-08f)) == 5.96046448e-08f);  // smallest subnormal
}

BC_TEST(core_attrs_and_json) {
    Attrs a = Attrs::parse("dim=-1;shape=[2,3];eps=1e-05;name=\"gelu\";flag=true");
    EXPECT(a.get_int("dim") == -1);
    EXPECT(a.get_ints("shape") == std::vector<int64_t>({2, 3}));
    EXPECT_NEAR(a.get_float("eps"), 1e-5, 1e-18);
    EXPECT(a.get_string("name") == "gelu");
    EXPECT(a.get_int("flag") == 1);
    Attrs b = Attrs::parse(a.to_string());
    EXPECT(b.to_string() == a.to_string());
    Json j = Json::parse(R"({"a":[1,2.5,"x\u00e9"],"b":{"c":null,"d":true},"e":-3e2})");
    EXPECT(j["a"].size() == 3 && j["a"][1].as_number() == 2.5);
    EXPECT(j["a"][2].as_string() == "x\xc3\xa9");
    EXPECT(j["b"]["c"].is_null() && j["b"]["d"].as_bool());
    EXPECT(j.get_int("e", 0) == -300);
    EXPECT(Json::parse(j.dump()).dump() == j.dump());
    EXPECT_THROWS(Json::parse("{\"a\":}"), InvalidArgument);
}
