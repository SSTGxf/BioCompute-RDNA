// BioCompute Autograd — reverse-mode automatic differentiation.
#pragma once

#include "biocompute/ops.hpp"

namespace bc {

struct Edge {
    std::shared_ptr<Node> node;          // producer of the input (non-leaf)
    int output_nr = 0;
    std::shared_ptr<TensorImpl> leaf;    // leaf receiving accumulated gradient
    bool valid() const { return node || leaf; }
};

class Node {
public:
    std::string op;
    Attrs attrs;
    std::vector<Tensor> saved_inputs;
    std::vector<Tensor> saved_outputs;
    std::vector<Shape> input_shapes;
    std::vector<DType> input_dtypes;
    std::vector<Edge> next;              // one per input
    std::vector<bool> needs_input_grad;
    int num_outputs = 1;
    // Weak references let retain_grad() deliver gradients to non-leaf outputs.
    std::vector<std::weak_ptr<TensorImpl>> outputs;
    BackwardFn backward;
    bool released = false;
    uint64_t sequence = 0;

    void release();  // free saved tensors (memory-aware backward)
};

struct BackwardOptions {
    bool retain_graph = false;
};

// Run reverse-mode differentiation from roots with seed gradients.
void run_backward(const std::vector<Tensor>& roots, const std::vector<Tensor>& grads,
                  const BackwardOptions& options = {});

// Returns d(outputs)/d(inputs) without touching .grad fields.
std::vector<Tensor> grad(const std::vector<Tensor>& outputs, const std::vector<Tensor>& inputs,
                         const std::vector<Tensor>& grad_outputs = {}, bool retain_graph = false);

struct GradcheckResult {
    bool passed = true;
    double max_abs_error = 0;
    double max_rel_error = 0;
    std::string report;
};

// Compares analytic gradients with central finite differences. Inputs are
// evaluated in F64 on the CPU reference backend for an independent check.
GradcheckResult gradcheck(const std::function<Tensor(const std::vector<Tensor>&)>& fn,
                          const std::vector<Tensor>& inputs, double eps = 1e-6,
                          double atol = 1e-5, double rtol = 1e-3);

}  // namespace bc
