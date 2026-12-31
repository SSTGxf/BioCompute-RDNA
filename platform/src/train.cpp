#include "biocompute/train.hpp"

#include <chrono>
#include <csignal>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>

namespace bc {
namespace train {

namespace {
std::atomic<bool> g_stop{false};
extern "C" void bc_signal_handler(int) { g_stop.store(true); }
}  // namespace

Json TrainConfig::to_json() const {
    Json j = Json::object();
    j["max_steps"] = max_steps;
    j["grad_accum"] = grad_accum;
    j["grad_clip"] = grad_clip;
    j["log_every"] = log_every;
    j["eval_every"] = eval_every;
    j["checkpoint_every"] = checkpoint_every;
    j["checkpoint_path"] = checkpoint_path;
    j["metrics_path"] = metrics_path;
    j["stop_file"] = stop_file;
    j["loss_scaling"] = loss_scaling;
    j["seed"] = seed;
    j["tokens_per_step"] = tokens_per_step;
    j["extra"] = extra;
    return j;
}

TrainConfig TrainConfig::from_json(const Json& j) {
    TrainConfig c;
    c.max_steps = j.get_int("max_steps", c.max_steps);
    c.grad_accum = j.get_int("grad_accum", c.grad_accum);
    c.grad_clip = j.get("grad_clip", c.grad_clip);
    c.log_every = j.get_int("log_every", c.log_every);
    c.eval_every = j.get_int("eval_every", c.eval_every);
    c.checkpoint_every = j.get_int("checkpoint_every", c.checkpoint_every);
    c.checkpoint_path = j.get("checkpoint_path", c.checkpoint_path);
    c.metrics_path = j.get("metrics_path", c.metrics_path);
    c.stop_file = j.get("stop_file", c.stop_file);
    c.loss_scaling = j.get_bool("loss_scaling", c.loss_scaling);
    c.seed = uint64_t(j.get_int("seed", int64_t(c.seed)));
    c.tokens_per_step = j.get_int("tokens_per_step", c.tokens_per_step);
    if (j.contains("extra")) c.extra = j["extra"];
    BC_CHECK(c.max_steps >= 0 && c.grad_accum >= 1 && c.log_every >= 1, InvalidArgument, "invalid training configuration");
    return c;
}

Trainer::Trainer(nn::Module& model, optim::Optimizer& opt, const optim::LRScheduler* sched, TrainConfig cfg)
    : model_(model), opt_(opt), sched_(sched), cfg_(std::move(cfg)),
      scaler_(65536.0, 2.0, 0.5, 2000, cfg_.loss_scaling), rng_(cfg_.seed) {}

void Trainer::install_signal_handlers() {
    std::signal(SIGINT, bc_signal_handler);
    std::signal(SIGTERM, bc_signal_handler);
}
void Trainer::request_stop() { g_stop.store(true); }
bool Trainer::stop_requested() { return g_stop.load(); }
void Trainer::clear_stop() { g_stop.store(false); }

void Trainer::write_metrics(const Json& record) {
    if (cfg_.metrics_path.empty()) return;
    std::ofstream f(cfg_.metrics_path, std::ios::app);
    BC_CHECK(bool(f), Io, "cannot append metrics to " + cfg_.metrics_path);
    f << record.dump() << "\n";
}

int64_t Trainer::fit(const LossFn& loss_fn, const EvalFn& eval_fn) {
    BC_CHECK(bool(loss_fn), InvalidArgument, "fit() needs a loss function");
    model_.train(true);
    using Clock = std::chrono::steady_clock;
    {
        Json start = Json::object();
        start["type"] = "start";
        start["step"] = step_;
        start["config"] = cfg_.to_json();
        start["biocompute"] = kVersion;
        start["parameters"] = model_.num_parameters();
        write_metrics(start);
    }
    bool interrupted = false;
    while (step_ < cfg_.max_steps) {
        if (stop_requested() || (!cfg_.stop_file.empty() && std::filesystem::exists(cfg_.stop_file))) {
            interrupted = true;
            break;
        }
        auto t0 = Clock::now();
        if (sched_) sched_->apply(opt_, step_);
        opt_.zero_grad();
        Tensor loss_sum;
        for (int64_t micro = 0; micro < cfg_.grad_accum; ++micro) {
            Tensor loss = loss_fn(step_, micro);
            BC_CHECK(loss.defined() && loss.numel() == 1, InvalidArgument, "loss function must return a scalar");
            Tensor scaled = mul_scalar(scaler_.scale(loss), 1.0 / double(cfg_.grad_accum));
            scaled.backward();
            Tensor d = loss.detach();
            loss_sum = loss_sum.defined() ? add(loss_sum, d) : d;
        }
        StepMetrics m;
        m.step = step_ + 1;
        m.lr = opt_.lr();
        bool ok = true;
        Tensor norm;
        if (cfg_.loss_scaling) {
            ok = scaler_.unscale(opt_);
            if (ok && cfg_.grad_clip > 0) norm = optim::clip_grad_norm(opt_.parameters(), cfg_.grad_clip);
            ok = scaler_.step(opt_);
        } else {
            if (cfg_.grad_clip > 0) norm = optim::clip_grad_norm(opt_.parameters(), cfg_.grad_clip);
            opt_.step();
        }
        m.skipped = !ok;
        ++step_;
        bool log_now = step_ % cfg_.log_every == 0 || step_ == cfg_.max_steps;
        if (log_now) {
            // Reading values synchronizes the device; only done on log steps.
            m.loss = loss_sum.item() / double(cfg_.grad_accum);
            if (norm.defined()) m.grad_norm = norm.item();
        }
        m.step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (cfg_.tokens_per_step > 0 && m.step_ms > 0)
            m.tokens_per_second = double(cfg_.tokens_per_step) / (m.step_ms / 1000.0);
        history_.push_back(m);
        if (log_now) {
            Json r = Json::object();
            r["type"] = "step";
            r["step"] = m.step;
            r["loss"] = m.loss;
            r["lr"] = m.lr;
            r["grad_norm"] = m.grad_norm;
            r["step_ms"] = m.step_ms;
            r["tokens_per_second"] = m.tokens_per_second;
            r["skipped"] = m.skipped;
            if (cfg_.loss_scaling) r["loss_scale"] = scaler_.current_scale();
            write_metrics(r);
        }
        if (callbacks.on_step) callbacks.on_step(m);
        if (eval_fn && cfg_.eval_every > 0 && step_ % cfg_.eval_every == 0) {
            model_.eval();
            double v;
            {
                NoGradGuard ng;
                v = eval_fn(step_);
            }
            model_.train(true);
            Json r = Json::object();
            r["type"] = "eval";
            r["step"] = step_;
            r["val_loss"] = v;
            write_metrics(r);
            if (callbacks.on_eval) callbacks.on_eval(step_, v);
        }
        if (!cfg_.checkpoint_path.empty() && cfg_.checkpoint_every > 0 && step_ % cfg_.checkpoint_every == 0 &&
            step_ < cfg_.max_steps) {
            std::string p = cfg_.checkpoint_path + ".step" + std::to_string(step_);
            save(p);
            if (callbacks.on_checkpoint) callbacks.on_checkpoint(step_, p);
        }
    }
    if (!cfg_.checkpoint_path.empty() && (interrupted || step_ >= cfg_.max_steps)) {
        save(cfg_.checkpoint_path);
        if (callbacks.on_checkpoint) callbacks.on_checkpoint(step_, cfg_.checkpoint_path);
    }
    Json end = Json::object();
    end["type"] = interrupted ? "interrupted" : "finished";
    end["step"] = step_;
    write_metrics(end);
    if (interrupted) clear_stop();
    return step_;
}

void Trainer::save(const std::string& path, const Json& extra) {
    NamedTensors tensors;
    for (const auto& [n, t] : model_.named_parameters()) tensors.emplace_back("model." + n, t);
    // Tied parameters are stored once per name; loading re-copies into the shared tensor.
    for (const auto& [n, t] : opt_.state_tensors()) tensors.emplace_back("optim." + n, t);
    Json meta = Json::object();
    meta["kind"] = "training_state";
    meta["step"] = step_;
    meta["optimizer"] = opt_.state_json();
    meta["scaler"] = scaler_.state_json();
    meta["rng"] = rng_.state();
    meta["default_rng"] = default_rng().state();
    meta["config"] = cfg_.to_json();
    meta["scheduler"] = sched_ ? sched_->name() : std::string("none");
    meta["created_unix"] = int64_t(std::time(nullptr));
    meta["extra"] = extra;
    // Model architecture (if the caller recorded it) lets tools rebuild the model.
    if (cfg_.extra.contains("model_config")) meta["model_config"] = cfg_.extra["model_config"];
    save_checkpoint(path, tensors, meta);
}

Json Trainer::resume(const std::string& path) {
    CheckpointReader r(path);
    const Json& meta = r.metadata();
    BC_CHECK(meta.get("kind", std::string()) == "training_state", InvalidArgument,
             path + " is not a training-state checkpoint");
    Device dev = model_.parameters().empty() ? cpu() : model_.parameters()[0].device();
    model_.load_state_dict(r.load_all("model.", dev), true);
    opt_.load_state_json(meta["optimizer"]);
    opt_.load_state_tensors(r.load_all("optim.", dev));
    scaler_.load_state_json(meta["scaler"]);
    rng_.set_state(meta.get("rng", rng_.state()));
    if (meta.contains("default_rng")) default_rng().set_state(meta.get("default_rng", std::string()));
    step_ = meta.get_int("step", 0);
    return meta;
}

}  // namespace train
}  // namespace bc
