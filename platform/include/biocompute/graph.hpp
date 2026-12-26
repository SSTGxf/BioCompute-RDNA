// BioCompute Runtime — traced tensor execution graphs.
//
// Graph::trace runs a function once and records every top-level operation
// dispatched through the registry. Graph::run replays the recorded ops on new
// inputs; shapes are re-inferred on every replay, so graphs support dynamic
// batch and sequence dimensions as long as recorded attributes (for example
// explicit reshape targets) remain valid. Tensors that were not produced by a
// traced op and are not graph inputs are captured as constants (parameters).
#pragma once

#include "biocompute/ops.hpp"

namespace bc {

class Graph {
public:
    struct Step {
        std::string op;
        std::vector<int> inputs;   // value ids; -1 = undefined tensor
        Attrs attrs;
        std::vector<int> outputs;
    };

    using Fn = std::function<std::vector<Tensor>(const std::vector<Tensor>&)>;

    static Graph trace(const Fn& fn, const std::vector<Tensor>& example_inputs);
    std::vector<Tensor> run(const std::vector<Tensor>& inputs) const;

    const std::vector<Step>& steps() const { return steps_; }
    size_t num_constants() const { return constants_.size(); }
    std::string to_json() const;

private:
    std::vector<Step> steps_;
    std::vector<int> input_ids_;
    std::vector<int> output_ids_;
    std::map<int, Tensor> constants_;
    int num_values_ = 0;
    friend struct GraphTracer;
};

// Internal hook used by the dispatcher.
struct GraphTracer;
GraphTracer* active_tracer();
void tracer_record(GraphTracer* tracer, const std::string& op, const std::vector<Tensor>& inputs,
                   const Attrs& attrs, const std::vector<Tensor>& outputs);

}  // namespace bc
