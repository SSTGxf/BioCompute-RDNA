// Training loop, data, checkpoints, resume and interruption.
#include "test_framework.hpp"

#include <filesystem>
#include <fstream>

using namespace bc;
using namespace bctest;
namespace fs = std::filesystem;

namespace {
std::string tmp(const std::string& name) {
    auto dir = fs::temp_directory_path() / "biocompute_platform_tests";
    fs::create_directories(dir);
    return (dir / name).string();
}

nn::TransformerConfig tiny_lm() {
    nn::TransformerConfig c;
    c.vocab_size = 23;
    c.block_size = 12;
    c.n_layer = 2;
    c.n_head = 2;
    c.n_embd = 16;
    c.dropout = 0.1;
    return c;
}

std::vector<int32_t> synthetic_corpus(size_t n) {
    // Deterministic, learnable sequence: a repeating pattern with noise-free structure.
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = int32_t((i * 7 + (i / 23)) % 23);
    return t;
}
}  // namespace

BC_TEST(dev_training_reduces_loss) {
    Rng r(11);
    nn::InitOptions init;
    init.rng = &r;
    init.device = ctx.device;
    auto c = tiny_lm();
    nn::TransformerLM lm(c, init);
    Rng drop(5);
    lm.set_rng(&drop);
    data::TokenDataset ds(synthetic_corpus(4000), c.vocab_size);
    optim::AdamWOptions o;
    o.lr = 3e-3;
    o.beta2 = 0.95;
    optim::AdamW opt(optim::decay_groups(lm, 0.01), o);
    optim::WarmupCosine sched(3e-3, 3e-4, 5, 60);
    train::TrainConfig cfg;
    cfg.max_steps = 60;
    cfg.grad_accum = 2;
    cfg.log_every = 10;
    cfg.metrics_path = tmp("metrics_" + ctx.device.str().replace(3, 1, "_") + ".jsonl");
    fs::remove(cfg.metrics_path);
    cfg.tokens_per_step = 4 * 12 * 2;
    train::Trainer trainer(lm, opt, &sched, cfg);
    auto loss_fn = [&](int64_t, int64_t) {
        auto [x, y] = ds.random_batch(4, 12, trainer.rng(), ctx.device);
        return lm.loss(x, y);
    };
    double first = 0;
    trainer.callbacks.on_step = [&](const train::StepMetrics& m) {
        if (m.step == 10) first = m.loss;
    };
    trainer.fit(loss_fn, [&](int64_t) {
        auto [x, y] = ds.sequential_batch(0, 4, 12, ctx.device);
        return lm.loss(x, y).item();
    });
    double last = trainer.history().back().loss;
    std::cout << "loss step10=" << first << " step60=" << last << "\n";
    EXPECT(std::isfinite(last) && last < first * 0.8);
    // Metrics export contains start, step records with real values and finish.
    std::ifstream f(cfg.metrics_path);
    std::string line;
    int steps = 0;
    bool finished = false;
    while (std::getline(f, line)) {
        Json j = Json::parse(line);
        if (j.get("type", std::string()) == "step") {
            ++steps;
            EXPECT(std::isfinite(j.get("loss", NAN)) && j.get("lr", -1) >= 0);
        }
        finished |= j.get("type", std::string()) == "finished";
    }
    EXPECT(steps == 6 && finished);
}

BC_TEST(train_checkpoint_format) {
    std::string path = tmp("roundtrip.bcpt");
    Tensor a = from_vector<float>({1.5f, -2.f, 3.25f, 0.f, 9.f, 1e-20f}, {2, 3});
    Tensor h = a.to(DType::F16), d = a.to(DType::F64), i = from_vector<int32_t>({7, -8}, {2});
    Tensor q = from_vector<int8_t>({-127, 5, 127}, {3}), s = full({}, 4.0);
    Json meta = Json::object();
    meta["note"] = "unit test \"quoted\"";
    save_checkpoint(path, {{"a", a}, {"view", a.t()}, {"h", h}, {"d", d}, {"i", i}, {"q", q}, {"scalar", s}}, meta);
    EXPECT(!fs::exists(path + ".partial"));
    CheckpointReader r(path);
    EXPECT(r.metadata().get("note", std::string()) == "unit test \"quoted\"");
    EXPECT(r.header().get("biocompute", std::string()) == kVersion);
    expect_close(r.load("a"), a, 0, 0, "f32");
    expect_close(r.load("view"), a.t(), 0, 0, "strided view saved densely");
    EXPECT(r.load("h").dtype() == DType::F16);
    expect_close(r.load("h").to(DType::F32), h.to(DType::F32), 0, 0, "f16");
    expect_close(r.load("d"), d, 0, 0, "f64");
    EXPECT(r.load("i").to_vector<int32_t>() == std::vector<int32_t>({7, -8}));
    EXPECT(r.load("q").to_vector<int32_t>() == std::vector<int32_t>({-127, 5, 127}));
    EXPECT(r.load("scalar").dim() == 0 && r.load("scalar").item() == 4.0);
    EXPECT_THROWS(r.load("missing"), InvalidArgument);
    // Corruption is detected by the per-tensor CRC.
    auto info = r.tensors()[0];
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(std::streamoff(info.offset + 1));
        char c = 0x55;
        f.write(&c, 1);
    }
    EXPECT_THROWS(CheckpointReader(path).load("a"), Io);
    std::ofstream(tmp("garbage.bcpt")) << "not a checkpoint";
    EXPECT_THROWS(CheckpointReader(tmp("garbage.bcpt")), Io);
}

BC_TEST(train_resume_is_exact) {
    // N uninterrupted steps == k steps, checkpoint, fresh process state, resume.
    auto make = [](Rng& r) {
        nn::InitOptions init;
        init.rng = &r;
        return std::make_shared<nn::TransformerLM>(tiny_lm(), init);
    };
    data::TokenDataset ds(synthetic_corpus(2000), 23);
    auto run = [&](int64_t until, const std::string& resume_from, const std::string& save_to) {
        Rng init_rng(3);
        auto lm = make(init_rng);
        Rng drop(9);
        lm->set_rng(&drop);
        optim::AdamW opt(lm->parameters(), optim::AdamWOptions{2e-3, 0.9, 0.95, 1e-8, 0.01});
        optim::WarmupCosine sched(2e-3, 2e-4, 3, 12);
        train::TrainConfig cfg;
        cfg.max_steps = until;
        cfg.grad_accum = 2;
        cfg.checkpoint_path = save_to;
        train::Trainer t(*lm, opt, &sched, cfg);
        if (!resume_from.empty()) {
            t.resume(resume_from);
            // The dropout stream is part of user state; restore deterministically by step.
            drop.seed(9 + uint64_t(t.step()));
        } else {
            drop.seed(9);
        }
        t.callbacks.on_step = [&](const train::StepMetrics& m) { drop.seed(9 + uint64_t(m.step)); };
        t.fit([&](int64_t, int64_t) {
            auto [x, y] = ds.random_batch(3, 12, t.rng(), cpu());
            return lm->loss(x, y);
        });
        return lm;
    };
    auto straight = run(12, "", "");
    std::string ck = tmp("resume.bcpt");
    run(5, "", ck);
    auto resumed = run(12, ck, "");
    auto a = straight->state_dict(), b = resumed->state_dict();
    for (auto& [name, t] : a) expect_close(b[name], t, 0, 0, "resumed parameter " + name);
}

BC_TEST(train_safe_interrupt) {
    Rng r(4);
    nn::InitOptions init;
    init.rng = &r;
    nn::Linear lin(3, 1, true, init);
    optim::SGD opt(lin.parameters(), optim::SGDOptions{0.01});
    train::TrainConfig cfg;
    cfg.max_steps = 1000;
    cfg.checkpoint_path = tmp("interrupt.bcpt");
    cfg.stop_file = tmp("STOP");
    fs::remove(cfg.checkpoint_path);
    fs::remove(cfg.stop_file);
    train::Trainer t(lin, opt, nullptr, cfg);
    t.callbacks.on_step = [&](const train::StepMetrics& m) {
        if (m.step == 7) std::ofstream(cfg.stop_file) << "stop";
    };
    Tensor x = randn({8, 3}), y = randn({8, 1});
    int64_t done = t.fit([&](int64_t, int64_t) { return mse_loss(lin.forward(x), y); });
    fs::remove(cfg.stop_file);
    EXPECT(done == 7);
    CheckpointReader ck(cfg.checkpoint_path);
    EXPECT(ck.metadata().get_int("step", -1) == 7);
    // Signal-style request (same path as SIGINT handler).
    train::TrainConfig cfg2 = cfg;
    cfg2.stop_file.clear();
    train::Trainer t2(lin, opt, nullptr, cfg2);
    t2.callbacks.on_step = [](const train::StepMetrics& m) {
        if (m.step == 3) train::Trainer::request_stop();
    };
    EXPECT(t2.fit([&](int64_t, int64_t) { return mse_loss(lin.forward(x), y); }) == 3);
    EXPECT(!train::Trainer::stop_requested());
}

BC_TEST(data_loaders) {
    Tensor xs = from_vector<float>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {5, 2});
    Tensor ys = from_vector<int32_t>({0, 1, 2, 3, 4}, {5});
    auto ds = std::make_shared<data::TensorDataset>(std::vector<Tensor>{xs, ys});
    data::DataLoader loader(ds, 2, true, 123);
    EXPECT(loader.batches_per_epoch() == 3);
    std::vector<int32_t> seen;
    for (auto b = loader.next(); !b.empty(); b = loader.next()) {
        EXPECT(b[0].shape()[1] == 2);
        for (auto v : b[1].to_vector<int32_t>()) seen.push_back(v);
        auto xv = b[0].to_vector<float>();
        auto yv = b[1].to_vector<int32_t>();
        for (size_t k = 0; k < yv.size(); ++k) EXPECT(xv[2 * k] == float(2 * yv[k]));
    }
    std::sort(seen.begin(), seen.end());
    EXPECT(seen == std::vector<int32_t>({0, 1, 2, 3, 4}));
    // Restoring loader state reproduces the same remaining order.
    data::DataLoader a(ds, 2, true, 7), b(ds, 2, true, 7);
    a.next();
    b.restore(a.state());
    EXPECT(a.next()[1].to_vector<int32_t>() == b.next()[1].to_vector<int32_t>());
    // Token files.
    std::string path = tmp("tokens.u32");
    data::write_tokens(path, {5, 1, 0, 22, 7, 3});
    auto tok = data::TokenDataset::from_file(path, 23);
    EXPECT(tok.num_tokens() == 6);
    auto [x, y] = tok.sequential_batch(0, 1, 5, cpu());
    EXPECT(x.to_vector<int32_t>() == std::vector<int32_t>({5, 1, 0, 22, 7}));
    EXPECT(y.to_vector<int32_t>() == std::vector<int32_t>({1, 0, 22, 7, 3}));
    EXPECT_THROWS(data::TokenDataset::from_file(path, 10), InvalidArgument);
}
