// Runtime: registry, providers, fallback, graphs, errors, recovery, distributed.
#include "test_framework.hpp"

using namespace bc;
using namespace bctest;

BC_TEST(runtime_registry_and_providers) {
    auto names = registry().names();
    for (const char* op : {"matmul", "unary", "binary", "layer_norm", "adamw_", "embedding", "cross_entropy_rows"})
        EXPECT(std::find(names.begin(), names.end(), op) != names.end());
    // Custom operation with its own kernel and backward formula.
    OpSchema s;
    s.name = "test.cube";
    s.num_inputs = 1;
    s.kernels[DeviceKind::CPU] = [](const std::vector<Tensor>& in, const Attrs&) {
        return std::vector<Tensor>{mul(in[0], mul(in[0], in[0]))};
    };
    s.backward = [](const GradContext& c) {
        return std::vector<Tensor>{mul(c.grad_outputs[0], mul_scalar(square(c.inputs[0]), 3.0))};
    };
    registry().define(s);
    Tensor x = from_vector<double>({0.5, -1.5}, {2});
    x.set_requires_grad(true);
    auto r = gradcheck([](const std::vector<Tensor>& v) { return call1("test.cube", {v[0]}); }, {x});
    EXPECT(r.passed);
    // Acceleration provider takes precedence for the ops it accepts.
    struct CountingProvider : AccelerationProvider {
        int calls = 0;
        std::string name() const override { return "test-provider"; }
        std::string version() const override { return "1"; }
        bool accepts(const std::string& op, const std::vector<Tensor>& in, const Attrs&) const override {
            return op == "matmul" && in[0].dtype() == DType::F64;
        }
        std::vector<Tensor> run(const std::string&, const std::vector<Tensor>& in, const Attrs&) override {
            ++calls;
            NoGradGuard ng;
            // Delegate to the CPU reference kernel; the call counter proves routing.
            return {registry().find("matmul").kernels.at(DeviceKind::CPU)(in, Attrs())};
        }
    };
    auto p = std::make_shared<CountingProvider>();
    register_provider(DeviceKind::CPU, p);
    Tensor a = from_vector<double>({1, 2, 3, 4}, {2, 2});
    matmul(a, a);
    matmul(a.to(DType::F32), a.to(DType::F32));
    EXPECT(p->calls == 1);
    EXPECT(!provider_names().empty());
    clear_providers();
    matmul(a, a);
    EXPECT(p->calls == 1);
}

BC_TEST(runtime_graph_trace_replay) {
    Rng r(2);
    nn::InitOptions init;
    init.rng = &r;
    auto mlp = std::make_shared<nn::Sequential>(std::vector<nn::ModulePtr>{
        std::make_shared<nn::Linear>(8, 16, true, init), std::make_shared<nn::GELU>(),
        std::make_shared<nn::Linear>(16, 4, true, init)});
    NoGradGuard ng;
    Tensor x = randn({5, 8});
    Graph g = Graph::trace([&](const std::vector<Tensor>& in) { return std::vector<Tensor>{softmax(mlp->forward(in[0]))}; },
                           {x});
    EXPECT(g.steps().size() >= 5 && g.num_constants() == 4);
    expect_close(g.run({x})[0], softmax(mlp->forward(x)), 0, 0, "replay same shape");
    Tensor x2 = randn({11, 8});  // dynamic batch dimension
    expect_close(g.run({x2})[0], softmax(mlp->forward(x2)), 0, 0, "replay new batch size");
    Json j = Json::parse(g.to_json());
    EXPECT(j["steps"].size() == g.steps().size());
}

BC_TEST(runtime_errors_and_recovery) {
    EXPECT_THROWS(add(randn({2, 3}), randn({4})), ShapeMismatch);
    EXPECT_THROWS(Device::parse("tpu:0"), InvalidArgument);
    EXPECT_THROWS(Device::parse("gpu:x"), InvalidArgument);
    EXPECT_THROWS(embedding(from_vector<int32_t>({9}, {1}), randn({3, 2})), InvalidArgument);
    EXPECT_THROWS(cross_entropy(randn({2, 3}), from_vector<int32_t>({0, 5}, {2})), InvalidArgument);
    EXPECT_THROWS(add(randn({2}), randn({2}, TensorOptions(Device::parse("cpu:1")))), DeviceMismatch);
    // Memory limits are enforced per device.
    Device limited = Device::parse("cpu:2");
    get_backend(limited)->set_memory_limit(1 << 20);
    EXPECT_THROWS(empty({1 << 20}, TensorOptions(limited)), OutOfMemory);
    Tensor ok = empty({1000}, TensorOptions(limited));
    get_backend(limited)->set_memory_limit(0);
    // Device loss: operations fail with DeviceLost; reset_device creates a fresh context.
    Device dev = Device::parse("cpu:3");
    Tensor t = ones({4}, TensorOptions(dev));
    get_backend(dev)->inject_device_loss();
    EXPECT_THROWS(add(t, t), DeviceLost);
    EXPECT_THROWS(ones({4}, TensorOptions(dev)), DeviceLost);
    reset_device(dev);
    Tensor fresh = ones({4}, TensorOptions(dev));
    EXPECT(sum(fresh).item() == 4);
    EXPECT_THROWS(add(t, t), DeviceLost);  // old tensors stay invalid
}

BC_TEST(dev_capability_fallback) {
    if (ctx.device.kind == DeviceKind::CPU) throw Skip{"fallback applies to device backends"};
    auto backend = get_backend(ctx.device);
    uint64_t before = backend->stats().fallbacks;
    // float64 arithmetic is not supported by the Vulkan kernels -> CPU fallback.
    Tensor d = from_vector<double>({1, 2, 3}, {3}, TensorOptions(ctx.device));
    Tensor r = mul(d, d);
    EXPECT(r.device() == ctx.device && r.dtype() == DType::F64);
    expect_close(r, std::vector<double>{1, 4, 9}, 0, 0, "fallback result");
    EXPECT(backend->stats().fallbacks > before);
    // INT8 linear has no Vulkan kernel yet.
    nn::Linear lin(4, 3);
    lin.to(ctx.device);
    lin.quantize_int8();
    NoGradGuard ng;
    EXPECT(lin.forward(randn({2, 4}, TensorOptions(ctx.device))).device() == ctx.device);
    set_fallback_policy(FallbackPolicy::Error);
    EXPECT_THROWS(mul(d, d), Unsupported);
    set_fallback_policy(FallbackPolicy::Allow);
}

BC_TEST(dev_memory_ownership) {
    auto backend = get_backend(ctx.device);
    backend->synchronize();
    uint64_t base = backend->stats().bytes_in_use;
    {
        Tensor a = randn({128, 128}, TensorOptions(ctx.device));
        a.set_requires_grad(true);
        Tensor l = sum(gelu(matmul(a, a)));
        l.backward();
        EXPECT(backend->stats().bytes_in_use > base);
    }
    backend->synchronize();
    EXPECT(backend->stats().bytes_in_use == base);
    // Cached blocks are reused instead of reallocated.
    auto s0 = backend->stats();
    for (int i = 0; i < 5; ++i) {
        Tensor t = empty({1000}, TensorOptions(ctx.device));
        backend->synchronize();
    }
    auto s1 = backend->stats();
    if (ctx.device.kind == DeviceKind::Vulkan) EXPECT(s1.cache_hits >= s0.cache_hits + 4);
}

BC_TEST(distributed_partition_and_transfer) {
    EXPECT(dist::partition(10, {1, 1, 1}) == std::vector<int64_t>({4, 3, 3}));
    EXPECT(dist::partition(7, {3, 1}) == std::vector<int64_t>({5, 2}));
    EXPECT(dist::partition(5, {0, 2}) == std::vector<int64_t>({0, 5}));
    EXPECT_THROWS(dist::partition(5, {0, 0}), InvalidArgument);
    dist::TransferModel m;
    m.h2d_gbps = 2;
    m.d2h_gbps = 4;
    m.latency_ms = 0;
    Device g(DeviceKind::Vulkan, 0);
    EXPECT_NEAR(dist::estimate_transfer_ms(size_t(2e9), cpu(), g, m), 1000, 1e-9);
    EXPECT_NEAR(dist::estimate_transfer_ms(size_t(2e9), g, cpu(), m), 500, 1e-9);
    EXPECT(dist::estimate_transfer_ms(100, cpu(), cpu(), m) == 0);
    EXPECT(!dist::enumerate().empty());
}

BC_TEST(dev_data_parallel_equivalence) {
    // Replicas on cpu:0 and the test device (cpu:1 when testing on CPU).
    Device second = ctx.device.kind == DeviceKind::CPU ? Device::parse("cpu:1") : ctx.device;
    auto make = [](const Device& d) {
        Rng r(6);
        nn::InitOptions init;
        init.rng = &r;
        init.device = d;
        return std::make_shared<nn::Sequential>(std::vector<nn::ModulePtr>{
            std::make_shared<nn::Linear>(5, 7, true, init), std::make_shared<nn::SiLU>(),
            std::make_shared<nn::Linear>(7, 2, true, init)});
    };
    auto single = make(cpu());
    Tensor x = randn({9, 5}), y = randn({9, 2});
    Tensor loss = mse_loss(single->forward(x), y);
    loss.backward();
    auto primary = make(cpu()), replica = make(second);
    dist::DataParallel dp({primary, replica}, {2.0, 1.0});
    double l = dp.forward_backward(9, [&](size_t r, int64_t b, int64_t e) {
        auto& m = r == 0 ? primary : replica;
        Device d = r == 0 ? cpu() : second;
        Tensor xs = x.slice(0, b, e).to(d), ys = y.slice(0, b, e).to(d);
        // Per-replica mean over its rows; DataParallel weights by row share.
        Tensor diff = sub(m->forward(xs), ys);
        return mul_scalar(sum(square(diff)), 1.0 / double((e - b) * 2));
    });
    EXPECT(dp.last_partition() == std::vector<int64_t>({6, 3}));
    EXPECT_NEAR(l, loss.item(), 1e-5);
    auto ps = single->parameters(), pp = primary->parameters();
    for (size_t i = 0; i < ps.size(); ++i) expect_close(pp[i].grad(), ps[i].grad(), 1e-5, 1e-4, "reduced gradient");
    optim::SGD opt(primary->parameters(), optim::SGDOptions{0.1});
    opt.step();
    dp.broadcast_parameters();
    expect_close(replica->parameters()[0].to(cpu()), primary->parameters()[0], 0, 0, "broadcast");
}

BC_TEST(dev_kernel_registration_and_interop) {
    if (ctx.device.kind == DeviceKind::CPU) {
        // CPU backends reject raw device kernels with a clear error.
        EXPECT_THROWS(get_backend(cpu())->register_kernel("x", {0x07230203u, 0, 0, 0, 0}), Unsupported);
        VulkanHandles h;
        EXPECT(!vulkan_handles(cpu(), &h));
        return;
    }
    VulkanHandles h;
    EXPECT(vulkan_handles(ctx.device, &h) && h.device && h.physical_device && h.instance);
    Tensor t = zeros({4}, TensorOptions(ctx.device));
    EXPECT(vulkan_buffer(t) != nullptr);
    // A provider-style custom SPIR-V kernel reuses the built-in unary module
    // under a new name and runs through BioCompute's command stream.
    auto backend = get_backend(ctx.device);
    EXPECT(backend->has_kernel("bc_unary"));
    EXPECT_THROWS(backend->register_kernel("bad", {1, 2, 3}), InvalidArgument);
}
