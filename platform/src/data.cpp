#include "biocompute/data.hpp"

#include "biocompute/ops.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>

namespace bc {
namespace data {

TensorDataset::TensorDataset(std::vector<Tensor> tensors) : tensors_(std::move(tensors)) {
    BC_CHECK(!tensors_.empty(), InvalidArgument, "TensorDataset needs at least one tensor");
    for (auto& t : tensors_) {
        BC_CHECK(t.dim() >= 1 && t.shape()[0] == tensors_[0].shape()[0], ShapeMismatch,
                 "TensorDataset tensors must share their first dimension");
        if (t.device() != cpu()) t = t.to(cpu());
        t = t.detach().contiguous();
    }
}

int64_t TensorDataset::size() const { return tensors_[0].shape()[0]; }

std::vector<Tensor> TensorDataset::get(int64_t i) const {
    std::vector<Tensor> out;
    for (const auto& t : tensors_) out.push_back(t.select(0, i));
    return out;
}

DataLoader::DataLoader(std::shared_ptr<Dataset> ds, int64_t batch, bool shuffle, uint64_t seed, bool drop_last, Device d)
    : dataset_(std::move(ds)), batch_(batch), shuffle_(shuffle), drop_last_(drop_last), seed_(seed), device_(d) {
    BC_CHECK(dataset_ && batch_ > 0, InvalidArgument, "DataLoader needs a dataset and a positive batch size");
    build_order();
}

void DataLoader::build_order() {
    order_.resize(size_t(dataset_->size()));
    std::iota(order_.begin(), order_.end(), 0);
    if (shuffle_) {
        Rng rng(seed_ * 0x9e3779b97f4a7c15ULL + uint64_t(state_.epoch) + 1);
        std::shuffle(order_.begin(), order_.end(), rng.engine());
    }
}

int64_t DataLoader::batches_per_epoch() const {
    int64_t n = dataset_->size();
    return drop_last_ ? n / batch_ : (n + batch_ - 1) / batch_;
}

void DataLoader::restore(const LoaderState& s) {
    state_ = s;
    build_order();
}

std::vector<Tensor> DataLoader::next() {
    int64_t n = dataset_->size();
    int64_t remaining = n - state_.position;
    if (remaining <= 0 || (drop_last_ && remaining < batch_)) {
        ++state_.epoch;
        state_.position = 0;
        build_order();
        return {};
    }
    int64_t count = std::min(batch_, remaining);
    std::vector<std::vector<Tensor>> columns;
    for (int64_t k = 0; k < count; ++k) {
        auto sample = dataset_->get(order_[size_t(state_.position + k)]);
        if (columns.empty()) columns.resize(sample.size());
        for (size_t c = 0; c < sample.size(); ++c) columns[c].push_back(sample[c].unsqueeze(0));
    }
    state_.position += count;
    std::vector<Tensor> batch;
    NoGradGuard ng;
    for (auto& col : columns) batch.push_back(cat(col, 0).to(device_));
    return batch;
}

TokenDataset TokenDataset::from_file(const std::string& path, int64_t vocab) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    BC_CHECK(bool(f), Io, "cannot open token file " + path);
    auto bytes = f.tellg();
    BC_CHECK(bytes % 4 == 0, Io, path + " is not a uint32 token file (size not a multiple of 4)");
    std::vector<uint32_t> raw(size_t(bytes) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), bytes);
    BC_CHECK(bool(f), Io, "failed to read " + path);
    std::vector<int32_t> tokens(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        uint32_t v = raw[i];
        // Files are little-endian; convert on big-endian hosts.
        const uint16_t probe = 1;
        if (*reinterpret_cast<const uint8_t*>(&probe) == 0)
            v = (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24);
        BC_CHECK(v <= uint32_t(INT32_MAX), InvalidArgument, "token id out of int32 range in " + path);
        tokens[i] = int32_t(v);
    }
    return TokenDataset(std::move(tokens), vocab);
}

TokenDataset::TokenDataset(std::vector<int32_t> tokens, int64_t vocab) : tokens_(std::move(tokens)) {
    if (vocab > 0)
        for (auto t : tokens_)
            BC_CHECK(t >= 0 && t < vocab, InvalidArgument,
                     "token " + std::to_string(t) + " outside vocabulary of size " + std::to_string(vocab));
}

std::pair<Tensor, Tensor> TokenDataset::random_batch(int64_t batch, int64_t context, Rng& rng, const Device& d) const {
    int64_t n = num_tokens();
    BC_CHECK(n > context + 1, InvalidArgument, "corpus has " + std::to_string(n) + " tokens; need more than context+1");
    std::vector<int32_t> x(size_t(batch * context)), y(size_t(batch * context));
    for (int64_t b = 0; b < batch; ++b) {
        int64_t start = int64_t(rng.next_u64() % uint64_t(n - context - 1));
        for (int64_t t = 0; t < context; ++t) {
            x[size_t(b * context + t)] = tokens_[size_t(start + t)];
            y[size_t(b * context + t)] = tokens_[size_t(start + t + 1)];
        }
    }
    return {from_vector(x, {batch, context}, TensorOptions(d)), from_vector(y, {batch, context}, TensorOptions(d))};
}

int64_t TokenDataset::sequential_batches(int64_t batch, int64_t context) const {
    int64_t windows = (num_tokens() - 1) / context;
    return windows / batch;
}

std::pair<Tensor, Tensor> TokenDataset::sequential_batch(int64_t k, int64_t batch, int64_t context, const Device& d) const {
    BC_CHECK(k >= 0 && k < sequential_batches(batch, context), InvalidArgument, "sequential batch index out of range");
    std::vector<int32_t> x(size_t(batch * context)), y(size_t(batch * context));
    for (int64_t b = 0; b < batch; ++b) {
        int64_t start = (k * batch + b) * context;
        for (int64_t t = 0; t < context; ++t) {
            x[size_t(b * context + t)] = tokens_[size_t(start + t)];
            y[size_t(b * context + t)] = tokens_[size_t(start + t + 1)];
        }
    }
    return {from_vector(x, {batch, context}, TensorOptions(d)), from_vector(y, {batch, context}, TensorOptions(d))};
}

uint64_t TokenDataset::fingerprint() const {
    uint64_t h = 1469598103934665603ULL;
    for (auto t : tokens_) {
        uint32_t v = uint32_t(t);
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

void write_tokens(const std::string& path, const std::vector<int32_t>& tokens) {
    std::ofstream f(path, std::ios::binary);
    BC_CHECK(bool(f), Io, "cannot write " + path);
    for (auto t : tokens) {
        uint32_t v = uint32_t(t);
        uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        f.write(reinterpret_cast<const char*>(b), 4);
    }
    BC_CHECK(bool(f), Io, "failed writing " + path);
}

}  // namespace data
}  // namespace bc
