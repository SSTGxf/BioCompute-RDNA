// Test runner: bc_platform_tests <test> [device] | --list
// Exit codes: 0 pass, 1 fail, 77 skip (CTest SKIP_RETURN_CODE).
#include "test_framework.hpp"

int main(int argc, char** argv) {
    using namespace bctest;
    if (argc < 2 || std::string(argv[1]) == "--list") {
        for (const auto& [name, fn] : tests()) std::cout << name << "\n";
        return argc < 2 ? 1 : 0;
    }
    std::string name = argv[1];
    std::string device = argc > 2 ? argv[2] : "cpu:0";
    auto it = tests().find(name);
    if (it == tests().end()) {
        std::cerr << "unknown test " << name << "\n";
        return 1;
    }
    Context ctx;
    ctx.name = name;
    std::cout << "RUN " << name << " on " << device << std::endl;
    try {
        ctx.device = bc::Device::parse(device);
        if (ctx.device.kind == bc::DeviceKind::Vulkan) {
            std::string reason;
            if (!bc::vulkan_available(&reason)) {
                std::cout << "SKIP " << name << " on " << device << ": " << reason << "\n";
                return 77;
            }
            bc::set_fallback_policy(bc::FallbackPolicy::Allow);
        }
        it->second(ctx);
        if (ctx.device.kind == bc::DeviceKind::Vulkan) {
            auto stats = bc::get_backend(ctx.device)->stats();
            std::cout << "device_stats " << stats.to_json() << std::endl;
        }
    } catch (const Skip& s) {
        std::cout << "SKIP " << name << ": " << s.reason << "\n";
        return 77;
    } catch (const std::exception& e) {
        std::cout << "FAIL " << name << " on " << device << ": " << e.what() << std::endl;
        return 1;
    }
    std::cout << "PASS " << name << " on " << device << std::endl;
    return 0;
}
