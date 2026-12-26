// BioCompute Distributed — foundations for heterogeneous execution.
//
// Status: device enumeration, placement, measured transfer-cost estimation,
// proportional workload partitioning and a host-mediated data-parallel
// helper. Replicas execute sequentially on the calling thread; nothing here
// claims multi-GPU speedups, and multi-GPU training is not validated.
#pragma once

#include "biocompute/optim.hpp"

namespace bc {
namespace dist {

struct DeviceInfo {
    Device device;
    Capabilities capabilities;
};
std::vector<DeviceInfo> enumerate();

struct TransferModel {
    double h2d_gbps = 3.0;   // conservative default for restricted PCIe links
    double d2h_gbps = 3.0;
    double latency_ms = 0.05;
    bool measured = false;
    std::string to_json() const;
};

// Measures host<->device copy bandwidth with real transfers.
TransferModel probe_transfer(const Device& device, size_t bytes = size_t(16) << 20, int repeats = 3);
double estimate_transfer_ms(size_t bytes, const Device& from, const Device& to, const TransferModel& model = {});

// Splits `total` items proportionally to `weights` (largest-remainder method).
std::vector<int64_t> partition(int64_t total, const std::vector<double>& weights);

// Parameter placement plan: module parameter name -> device.
using Placement = std::map<std::string, Device>;
Placement place_all(const nn::Module& model, const Device& device);
void apply_placement(nn::Module& model, const Placement& plan);

// Data parallelism over replicas that may live on different devices (e.g.
// CPU + GPU). Gradients are reduced into the primary replica through the
// host, the primary optimizer steps, then parameters are broadcast back.
class DataParallel {
public:
    // replicas[0] is the primary model; all replicas must share an architecture.
    DataParallel(std::vector<std::shared_ptr<nn::Module>> replicas, std::vector<double> weights = {});
    // loss_fn(replica_index, begin, end) -> scalar mean loss over samples [begin, end).
    // Returns the weighted mean loss across replicas.
    double forward_backward(int64_t batch, const std::function<Tensor(size_t, int64_t, int64_t)>& loss_fn);
    void reduce_gradients();     // sum replica gradients into the primary
    void broadcast_parameters(); // copy primary parameters to every replica
    const std::vector<int64_t>& last_partition() const { return last_; }
    size_t size() const { return replicas_.size(); }

private:
    std::vector<std::shared_ptr<nn::Module>> replicas_;
    std::vector<double> weights_;
    std::vector<int64_t> last_;
};

}  // namespace dist
}  // namespace bc
