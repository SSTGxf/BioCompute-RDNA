// BioCompute Train — datasets and loaders.
#pragma once

#include "biocompute/tensor.hpp"

namespace bc {
namespace data {

class Dataset {
public:
    virtual ~Dataset() = default;
    virtual int64_t size() const = 0;
    // Host-side sample (CPU tensors); the loader stacks and moves batches.
    virtual std::vector<Tensor> get(int64_t index) const = 0;
};

// Rows of equally sized tensors (first dimension = sample index).
class TensorDataset : public Dataset {
public:
    explicit TensorDataset(std::vector<Tensor> tensors);
    int64_t size() const override;
    std::vector<Tensor> get(int64_t index) const override;

private:
    std::vector<Tensor> tensors_;
};

struct LoaderState {
    int64_t epoch = 0;
    int64_t position = 0;
};

class DataLoader {
public:
    DataLoader(std::shared_ptr<Dataset> dataset, int64_t batch_size, bool shuffle = true, uint64_t seed = 0,
               bool drop_last = false, Device device = cpu());
    // Next batch, or an empty vector at the end of an epoch (next call starts a new epoch).
    std::vector<Tensor> next();
    int64_t batches_per_epoch() const;
    LoaderState state() const { return state_; }
    void restore(const LoaderState& s);

private:
    void build_order();
    std::shared_ptr<Dataset> dataset_;
    int64_t batch_;
    bool shuffle_, drop_last_;
    uint64_t seed_;
    Device device_;
    std::vector<int64_t> order_;
    LoaderState state_;
};

// Token corpus in the BioCompute / BioLLM .u32 format (little-endian uint32).
class TokenDataset {
public:
    static TokenDataset from_file(const std::string& path, int64_t vocab_size = 0);
    explicit TokenDataset(std::vector<int32_t> tokens, int64_t vocab_size = 0);
    int64_t num_tokens() const { return int64_t(tokens_.size()); }
    const std::vector<int32_t>& tokens() const { return tokens_; }
    // Random windows (nanoGPT get_batch); deterministic for a given rng state.
    std::pair<Tensor, Tensor> random_batch(int64_t batch, int64_t context, Rng& rng, const Device& device) const;
    // Deterministic contiguous windows for validation: batch index k.
    std::pair<Tensor, Tensor> sequential_batch(int64_t k, int64_t batch, int64_t context, const Device& device) const;
    int64_t sequential_batches(int64_t batch, int64_t context) const;
    uint64_t fingerprint() const;  // FNV-1a of the token stream

private:
    std::vector<int32_t> tokens_;
};

void write_tokens(const std::string& path, const std::vector<int32_t>& tokens);

}  // namespace data
}  // namespace bc
