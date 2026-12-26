// biocompute_lm: native (PyTorch-free) Sinclair-architecture training and
// inference command-line tool built on the BioCompute Platform C++ API.
//
//   biocompute_lm info
//   biocompute_lm train --config model.json --train train.u32 --val val.u32 --out run.bcpt [options]
//   biocompute_lm generate --model run.bcpt --prompt-ids 1,2,3 [sampling options]
//   biocompute_lm export --checkpoint run.bcpt --out model.bcpt
//   biocompute_lm apex-import --weights initial.bin --config model.json --out model.bcpt
//   biocompute_lm apex-export --model model.bcpt --out initial.bin
//   biocompute_lm bench [--device gpu:0] [--size 512]
//
// Every metric printed or written comes from the actual computation.
#include "biocompute/biocompute.hpp"

#include <chrono>
#include <set>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace bc;

namespace {

struct Args {
    std::string command;
    std::map<std::string, std::string> kv;
    std::set<std::string> flags;
    bool has(const std::string& k) const { return kv.count(k) || flags.count(k); }
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    std::string need(const std::string& k) const {
        auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("missing required option --" + k);
        return it->second;
    }
    double num(const std::string& k, double def) const { return has(k) ? std::stod(get(k)) : def; }
    int64_t integer(const std::string& k, int64_t def) const { return has(k) ? std::stoll(get(k)) : def; }
};

const std::set<std::string> kFlags = {"greedy", "loss-scaling", "int8", "no-cache", "quiet"};

Args parse(int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument " + s);
        s = s.substr(2);
        if (kFlags.count(s)) a.flags.insert(s);
        else if (i + 1 < argc) a.kv[s] = argv[++i];
        else throw std::runtime_error("option --" + s + " needs a value");
    }
    return a;
}

std::string read_file(const std::string& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot read " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

Json model_config_of(const CheckpointReader& r) {
    const Json& m = r.metadata();
    if (m.get("kind", std::string()) == "model") return m["config"];
    if (m["model_config"].is_object()) return m["model_config"];
    if (m["extra"]["model_config"].is_object()) return m["extra"]["model_config"];
    throw std::runtime_error("checkpoint has no model configuration");
}

int usage() {
    std::cout << "usage: biocompute_lm <info|train|generate|export|apex-import|apex-export|bench> [options]\n"
                 "  train    --config model.json --train train.u32 [--val val.u32] --out run.bcpt\n"
                 "           [--device gpu:0] [--steps 500] [--batch 8] [--accum 1] [--lr 3e-4] [--min-lr 3e-5]\n"
                 "           [--warmup 50] [--weight-decay 0.01] [--beta2 0.95] [--clip 1.0] [--seed 42]\n"
                 "           [--log-every 25] [--eval-every 100] [--eval-batches 4] [--checkpoint-every 0]\n"
                 "           [--metrics run.jsonl] [--stop-file STOP] [--resume run.bcpt] [--loss-scaling]\n"
                 "  generate --model run.bcpt --prompt-ids 1,2,3 [--max-new 64] [--temperature 0.8]\n"
                 "           [--top-k 40] [--top-p 1.0] [--greedy] [--seed 0] [--device gpu:0] [--int8] [--no-cache]\n"
                 "  export   --checkpoint run.bcpt --out model.bcpt\n"
                 "  apex-import --weights initial.bin --config model.json --out model.bcpt\n"
                 "  apex-export --model model.bcpt --out initial.bin\n"
                 "  bench    [--device gpu:0] [--size 512] [--repeats 5]\n";
    return 2;
}

// Apex Tech V2 initial-weights order (tools/biocompute_cli.py convert).
std::vector<std::pair<std::string, Shape>> apex_layout(const nn::TransformerConfig& c) {
    int64_t d = c.n_embd;
    std::vector<std::pair<std::string, Shape>> items = {{"token_emb.weight", {c.vocab_size, d}},
                                                       {"pos_emb.weight", {c.block_size, d}}};
    for (int64_t i = 0; i < c.n_layer; ++i) {
        std::string b = "blocks." + std::to_string(i) + ".";
        items.insert(items.end(), {{b + "ln1.weight", {d}}, {b + "ln1.bias", {d}}, {b + "attn.query.weight", {d, d}},
                                   {b + "attn.key.weight", {d, d}}, {b + "attn.value.weight", {d, d}},
                                   {b + "attn.proj.weight", {d, d}}, {b + "attn.proj.bias", {d}}, {b + "ln2.weight", {d}},
                                   {b + "ln2.bias", {d}}, {b + "mlp.0.weight", {4 * d, d}}, {b + "mlp.0.bias", {4 * d}},
                                   {b + "mlp.2.weight", {d, 4 * d}}, {b + "mlp.2.bias", {d}}});
    }
    items.push_back({"ln_f.weight", {d}});
    items.push_back({"ln_f.bias", {d}});
    return items;
}

int cmd_info() {
    std::cout << devices_json() << "\n";
    return 0;
}

int cmd_train(const Args& a) {
    Device dev = Device::parse(a.get("device", "cpu"));
    auto cfg = nn::TransformerConfig::from_json(Json::parse(read_file(a.need("config"))));
    auto train_ds = data::TokenDataset::from_file(a.need("train"), cfg.vocab_size);
    std::unique_ptr<data::TokenDataset> val_ds;
    if (a.has("val")) val_ds = std::make_unique<data::TokenDataset>(data::TokenDataset::from_file(a.get("val"), cfg.vocab_size));
    int64_t batch = a.integer("batch", 8), steps = a.integer("steps", 500);
    uint64_t seed = uint64_t(a.integer("seed", 42));
    manual_seed(seed);
    Rng init_rng(seed);
    nn::InitOptions init;
    init.device = dev;
    init.rng = &init_rng;
    nn::TransformerLM model(cfg, init);
    Rng dropout_rng(seed ^ 0xd2097a1cULL);
    model.set_rng(&dropout_rng);
    optim::AdamWOptions o;
    o.lr = a.num("lr", 3e-4);
    o.beta1 = a.num("beta1", 0.9);
    o.beta2 = a.num("beta2", 0.95);
    o.weight_decay = a.num("weight-decay", 0.01);
    optim::AdamW opt(model.parameters(), o);
    optim::WarmupCosine sched(o.lr, a.num("min-lr", o.lr * 0.1), a.integer("warmup", 50), steps);
    train::TrainConfig tc;
    tc.max_steps = steps;
    tc.grad_accum = a.integer("accum", 1);
    tc.grad_clip = a.num("clip", 1.0);
    tc.log_every = a.integer("log-every", 25);
    tc.eval_every = val_ds ? a.integer("eval-every", 100) : 0;
    tc.checkpoint_every = a.integer("checkpoint-every", 0);
    tc.checkpoint_path = a.need("out");
    tc.metrics_path = a.get("metrics");
    tc.stop_file = a.get("stop-file");
    tc.loss_scaling = a.has("loss-scaling");
    tc.seed = seed;
    tc.tokens_per_step = batch * cfg.block_size * tc.grad_accum;
    tc.extra["model_config"] = Json::parse(cfg.to_json());
    tc.extra["train_tokens"] = train_ds.num_tokens();
    tc.extra["train_fingerprint"] = std::to_string(train_ds.fingerprint());
    train::Trainer trainer(model, opt, &sched, tc);
    train::Trainer::install_signal_handlers();
    if (a.has("resume")) {
        Json meta = trainer.resume(a.get("resume"));
        std::string fp = meta["config"]["extra"].get("train_fingerprint", std::string());
        if (!fp.empty() && fp != std::to_string(train_ds.fingerprint()))
            throw std::runtime_error("resume checkpoint was trained on a different corpus");
        dropout_rng.seed((seed ^ 0xd2097a1cULL) + uint64_t(trainer.step()));
        std::cout << "resumed_step=" << trainer.step() << std::endl;
    }
    int64_t eval_batches = a.integer("eval-batches", 4);
    std::cout << "device=" << dev.str() << " name=\"" << get_backend(dev)->capabilities().name << "\" parameters="
              << model.num_parameters() << " train_tokens=" << train_ds.num_tokens() << std::endl;
    trainer.callbacks.on_step = [&](const train::StepMetrics& m) {
        dropout_rng.seed((seed ^ 0xd2097a1cULL) + uint64_t(m.step));
        if (!std::isnan(m.loss))
            std::cout << "step=" << m.step << " loss=" << m.loss << " lr=" << m.lr << " grad_norm=" << m.grad_norm
                      << " step_ms=" << m.step_ms << " tokens_per_second=" << m.tokens_per_second << std::endl;
    };
    trainer.callbacks.on_eval = [](int64_t s, double v) { std::cout << "eval step=" << s << " val_loss=" << v << std::endl; };
    trainer.callbacks.on_checkpoint = [](int64_t s, const std::string& p) {
        std::cout << "checkpoint step=" << s << " path=" << p << std::endl;
    };
    auto t0 = std::chrono::steady_clock::now();
    int64_t done = trainer.fit(
        [&](int64_t, int64_t) {
            auto [x, y] = train_ds.random_batch(batch, cfg.block_size, trainer.rng(), dev);
            return model.loss(x, y);
        },
        [&](int64_t) {
            int64_t n = std::min(eval_batches, val_ds->sequential_batches(batch, cfg.block_size));
            BC_CHECK(n > 0, InvalidArgument, "validation corpus too small for one batch");
            double total = 0;
            for (int64_t k = 0; k < n; ++k) {
                auto [x, y] = val_ds->sequential_batch(k, batch, cfg.block_size, dev);
                total += model.loss(x, y).item();
            }
            return total / double(n);
        });
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto stats = get_backend(dev)->stats();
    std::cout << "finished_step=" << done << " wall_seconds=" << secs << " device_stats=" << stats.to_json() << std::endl;
    return 0;
}

int cmd_generate(const Args& a) {
    Device dev = Device::parse(a.get("device", "cpu"));
    CheckpointReader r(a.need("model"));
    auto cfg = nn::TransformerConfig::from_json(model_config_of(r));
    nn::InitOptions init;
    init.device = dev;
    Rng rng(0);
    init.rng = &rng;
    nn::TransformerLM model(cfg, init);
    std::string prefix = r.metadata().get("kind", std::string()) == "model" ? "" : "model.";
    model.load_state_dict(r.load_all(prefix, dev), true);
    if (a.has("int8")) inference::quantize(model, inference::QuantScheme::Int8WeightOnly);
    std::vector<int32_t> prompt;
    std::stringstream ss(a.need("prompt-ids"));
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) prompt.push_back(int32_t(std::stol(tok)));
    inference::SamplingConfig sc;
    sc.greedy = a.has("greedy");
    sc.temperature = a.num("temperature", 0.8);
    sc.top_k = a.integer("top-k", 40);
    sc.top_p = a.num("top-p", 1.0);
    sc.max_new_tokens = a.integer("max-new", 64);
    sc.seed = uint64_t(a.integer("seed", 0));
    sc.eos_token = int32_t(a.integer("eos", -1));
    sc.use_cache = !a.has("no-cache");
    auto t0 = std::chrono::steady_clock::now();
    auto out = inference::generate(model, {prompt}, sc, [](size_t, int32_t t) {
        std::cout << "token " << t << std::endl;
        return true;
    });
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Json j = Json::object();
    Json ids = Json::array();
    for (auto t : out[0]) ids.push_back(int64_t(t));
    j["ids"] = ids;
    j["generated"] = int64_t(out[0].size() - prompt.size());
    j["seconds"] = secs;
    j["tokens_per_second"] = secs > 0 ? double(out[0].size() - prompt.size()) / secs : 0.0;
    j["device"] = dev.str();
    j["int8"] = a.has("int8");
    std::cout << "result " << j.dump() << std::endl;
    return 0;
}

int cmd_export(const Args& a) {
    CheckpointReader r(a.need("checkpoint"));
    auto cfg = nn::TransformerConfig::from_json(model_config_of(r));
    Rng rng(0);
    nn::InitOptions init;
    init.rng = &rng;
    nn::TransformerLM model(cfg, init);
    model.load_state_dict(r.load_all(r.metadata().get("kind", std::string()) == "model" ? "" : "model."), true);
    Json extra = Json::object();
    extra["source"] = a.need("checkpoint");
    extra["source_step"] = r.metadata().get_int("step", 0);
    inference::save_model(a.need("out"), model, extra);
    std::cout << "exported parameters=" << model.num_parameters() << " to " << a.need("out") << std::endl;
    return 0;
}

int cmd_apex_import(const Args& a) {
    auto cfg = nn::TransformerConfig::from_json(Json::parse(read_file(a.need("config"))));
    std::ifstream f(a.need("weights"), std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + a.need("weights"));
    Rng rng(0);
    nn::InitOptions init;
    init.rng = &rng;
    nn::TransformerLM model(cfg, init);
    std::map<std::string, Tensor> sd;
    for (auto& [name, shape] : apex_layout(cfg)) {
        std::vector<float> v(static_cast<size_t>(numel(shape)));
        f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
        if (!f) throw std::runtime_error("weights file is shorter than this configuration requires");
        sd[name] = from_vector(v, shape);
    }
    if (f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("weights file is longer than expected");
    sd["head.weight"] = sd["token_emb.weight"];
    model.load_state_dict(sd, true);
    Json extra = Json::object();
    extra["source"] = "apex_v2_initial_weights";
    inference::save_model(a.need("out"), model, extra);
    std::cout << "imported parameters=" << model.num_parameters() << std::endl;
    return 0;
}

int cmd_apex_export(const Args& a) {
    CheckpointReader r(a.need("model"));
    auto cfg = nn::TransformerConfig::from_json(model_config_of(r));
    BC_CHECK(cfg.tie_weights, Unsupported, "Apex Tech V2 requires a tied output head");
    auto sd = r.load_all(r.metadata().get("kind", std::string()) == "model" ? "" : "model.");
    std::string out = a.need("out");
    BC_CHECK(!std::filesystem::exists(out), Io, out + " already exists");
    std::ofstream f(out, std::ios::binary);
    int64_t n = 0;
    for (auto& [name, shape] : apex_layout(cfg)) {
        Tensor t = sd.at(name);
        BC_CHECK(t.shape() == shape, ShapeMismatch, name + " has an unexpected shape");
        auto v = t.to(DType::F32).to_vector<float>();
        f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
        n += t.numel();
    }
    BC_CHECK(bool(f), Io, "failed writing " + out);
    std::cout << "exported parameters=" << n << " for biocompute_apex_v2 --initial" << std::endl;
    return 0;
}

int cmd_bench(const Args& a) {
    Device dev = Device::parse(a.get("device", "cpu"));
    int64_t n = a.integer("size", 512), reps = a.integer("repeats", 5);
    Tensor x = randn({n, n}, TensorOptions(dev)), y = randn({n, n}, TensorOptions(dev));
    NoGradGuard ng;
    matmul(x, y).sum().item();
    auto t0 = std::chrono::steady_clock::now();
    Tensor z;
    for (int64_t i = 0; i < reps; ++i) z = matmul(x, y);
    z.sum().item();
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / double(reps);
    Json j = Json::object();
    j["device"] = dev.str();
    j["name"] = get_backend(dev)->capabilities().name;
    j["size"] = n;
    j["seconds_per_matmul"] = secs;
    j["gflops"] = 2.0 * double(n) * double(n) * double(n) / secs / 1e9;
    j["kernel"] = "biocompute platform reference GEMM (not Apex Tech)";
    std::cout << j.dump() << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a = parse(argc, argv);
        if (a.command == "info") return cmd_info();
        if (a.command == "train") return cmd_train(a);
        if (a.command == "generate") return cmd_generate(a);
        if (a.command == "export") return cmd_export(a);
        if (a.command == "apex-import") return cmd_apex_import(a);
        if (a.command == "apex-export") return cmd_apex_export(a);
        if (a.command == "bench") return cmd_bench(a);
        return usage();
    } catch (const Error& e) {
        std::cerr << "error [" << error_code_name(e.code()) << "]: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
