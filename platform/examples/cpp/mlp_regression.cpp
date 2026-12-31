// The target SDK workflow in C++: Sequential MLP, AdamW, MSE, backward, step.
//   mlp_regression [cpu|gpu:0] [steps]
#include "biocompute/biocompute.hpp"

#include <iostream>

int main(int argc, char** argv) {
    using namespace bc;
    try {
        std::string want = argc > 1 ? argv[1] : (vulkan_available() ? "gpu:0" : "cpu");
        int steps = argc > 2 ? std::atoi(argv[2]) : 5;
        Device device = Device::parse(want);
        manual_seed(0);
        nn::InitOptions init;
        init.device = device;
        auto model = std::make_shared<nn::Sequential>(std::vector<nn::ModulePtr>{
            std::make_shared<nn::Linear>(640, 2560, true, init), std::make_shared<nn::GELU>(),
            std::make_shared<nn::Linear>(2560, 640, true, init)});
        optim::AdamW optimizer(model->parameters(), optim::AdamWOptions{0.001});
        Tensor x = randn({128, 640}, TensorOptions(device));
        Tensor target = randn({128, 640}, TensorOptions(device));
        for (int step = 0; step < steps; ++step) {
            optimizer.zero_grad();
            Tensor output = model->forward(x);
            Tensor loss = mse_loss(output, target);
            loss.backward();
            optimizer.step();
            std::cout << "step " << step << " loss " << loss.item() << "\n";
        }
        std::cout << "device " << device.str() << " (" << get_backend(device)->capabilities().name << ")\n"
                  << get_backend(device)->stats().to_json() << "\n";
        return 0;
    } catch (const Error& e) {
        std::cerr << "error [" << error_code_name(e.code()) << "]: " << e.what() << "\n";
        return 1;
    }
}
