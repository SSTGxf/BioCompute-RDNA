// Extending BioCompute: register an operation with CPU kernel and gradient,
// then use it inside autograd and verify it numerically.
#include "biocompute/biocompute.hpp"

#include <iostream>

int main() {
    using namespace bc;
    OpSchema s;
    s.name = "example.softplus";
    s.doc = "log(1 + exp(x))";
    s.num_inputs = 1;
    s.kernels[DeviceKind::CPU] = [](const std::vector<Tensor>& in, const Attrs&) {
        return std::vector<Tensor>{log(add_scalar(exp(in[0]), 1.0))};
    };
    s.backward = [](const GradContext& c) { return std::vector<Tensor>{mul(c.grad_outputs[0], sigmoid(c.inputs[0]))}; };
    registry().define(s);
    Tensor x = from_vector<double>({-2, 0.5, 3}, {3});
    x.set_requires_grad(true);
    auto r = gradcheck([](const std::vector<Tensor>& v) { return call1("example.softplus", {v[0]}); }, {x});
    std::cout << "gradcheck " << (r.passed ? "passed" : "FAILED") << " (" << r.report << ")\n";
    // On a Vulkan device the op has no kernel, so the dispatcher falls back to the CPU kernel.
    return r.passed ? 0 : 1;
}
