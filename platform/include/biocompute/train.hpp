// BioCompute Train — generic training loop with accumulation, clipping,
// schedules, validation, metrics export, checkpointing and safe resume.
#pragma once

#include "biocompute/checkpoint.hpp"
#include "biocompute/optim.hpp"

#include <atomic>

namespace bc {
namespace train {

struct TrainConfig {
    int64_t max_steps = 100;
    int64_t grad_accum = 1;
    double grad_clip = 1.0;          // <= 0 disables clipping
    int64_t log_every = 10;          // reads the loss back every N steps
    int64_t eval_every = 0;          // 0 disables periodic validation
    int64_t checkpoint_every = 0;    // 0: only final/interrupt checkpoints
    std::string checkpoint_path;     // empty: no checkpoints
    std::string metrics_path;        // JSON Lines; empty disables
    std::string stop_file;           // creating this file stops training safely
    bool loss_scaling = false;       // dynamic loss scaling (GradScaler)
    uint64_t seed = 42;
    int64_t tokens_per_step = 0;     // for throughput metrics (0 = unknown)
    Json extra = Json::object();     // user configuration stored in checkpoints

    Json to_json() const;
    static TrainConfig from_json(const Json& j);
};

struct StepMetrics {
    int64_t step = 0;
    double loss = std::nan("");      // NaN when not read back this step
    double lr = 0;
    double grad_norm = std::nan("");
    double step_ms = 0;
    double tokens_per_second = 0;
    bool skipped = false;            // non-finite gradients under loss scaling
};

struct Callbacks {
    std::function<void(const StepMetrics&)> on_step;
    std::function<void(int64_t step, double val_loss)> on_eval;
    std::function<void(int64_t step, const std::string& path)> on_checkpoint;
};

class Trainer {
public:
    // loss_fn(step, micro) must return a scalar loss for one micro-batch.
    using LossFn = std::function<Tensor(int64_t step, int64_t micro)>;
    using EvalFn = std::function<double(int64_t step)>;

    Trainer(nn::Module& model, optim::Optimizer& optimizer, const optim::LRScheduler* scheduler, TrainConfig config);

    // Runs until max_steps or a stop request. Returns the number of completed steps.
    int64_t fit(const LossFn& loss_fn, const EvalFn& eval_fn = nullptr);
    void save(const std::string& path, const Json& extra = Json::object());
    // Restores model, optimizer, scaler, RNG and step. Returns metadata.
    Json resume(const std::string& path);

    int64_t step() const { return step_; }
    Rng& rng() { return rng_; }
    const std::vector<StepMetrics>& history() const { return history_; }
    optim::GradScaler& scaler() { return scaler_; }
    Callbacks callbacks;

    // Safe interruption: SIGINT/SIGTERM (or request_stop) finish the current
    // step, write a checkpoint and return from fit().
    static void install_signal_handlers();
    static void request_stop();
    static bool stop_requested();
    static void clear_stop();

private:
    void write_metrics(const Json& record);
    nn::Module& model_;
    optim::Optimizer& opt_;
    const optim::LRScheduler* sched_;
    TrainConfig cfg_;
    optim::GradScaler scaler_;
    Rng rng_;
    int64_t step_ = 0;
    std::vector<StepMetrics> history_;
};

}  // namespace train
}  // namespace bc
