// Operator interface for future BioLLM (Sinclair, Yamanaka) support on the unified backends.
//
// This release implements GEMM with fused bias and ReLU/GELU (forward) on DX11, Vulkan and CPU.
// Every other operator below is declared so backends can add it without redesigning the
// runtime, and is reported as not implemented until it exists and passes validation. Full
// training on the DX11 backend is NOT claimed.
#pragma once
#include "backend.hpp"

namespace bc {

enum class OpStatus { Implemented, Planned };

struct OpInfo {
    const char* name;
    OpStatus status;
    const char* note;
};

// Static support table for the unified backends in this release (identical for DX11, Vulkan
// and CPU because all three run the same kernel set).
inline const std::vector<OpInfo>& operator_support() {
    static const std::vector<OpInfo> t = {
        {"gemm_fp32", OpStatus::Implemented, "F0-F8 kernels, F9 per-shape selection, CPU-validated"},
        {"gemm_bias_relu_fused", OpStatus::Implemented, "F8 epilogue (any kernel), forward only"},
        {"gemm_bias_gelu_fused", OpStatus::Implemented, "tanh-approximation GELU epilogue, forward only"},
        {"attention", OpStatus::Planned, "causal multi-head attention; interface below"},
        {"softmax", OpStatus::Planned, "row softmax with max subtraction"},
        {"layer_norm", OpStatus::Planned, "affine layer normalization forward/backward"},
        {"gelu_standalone", OpStatus::Planned, "elementwise forward/backward"},
        {"embedding", OpStatus::Planned, "token embedding gather / scatter-add gradient"},
        {"backpropagation", OpStatus::Planned, "GEMM transposed variants (A^T B, A B^T) and activation gradients"},
        {"gradient_accumulation", OpStatus::Planned, "in-place accumulate into persistent gradient buffers"},
        {"adamw", OpStatus::Planned, "fused AdamW step on device"},
        {"activation_checkpointing", OpStatus::Planned, "recompute policy using the memory engine budget"},
        {"cpu_optimizer_offload", OpStatus::Planned, "optimizer state in host memory via HostOffload"},
    };
    return t;
}

struct AttentionArgs {
    BufferHandle q, k, v, out;
    uint32_t batch = 0, heads = 0, seq = 0, head_dim = 0;
    bool causal = true;
    float scale = 0.f;  // 0 -> 1/sqrt(head_dim)
};
struct NormArgs { BufferHandle x, gamma, beta, y, mean, rstd; uint32_t rows = 0, cols = 0; float eps = 1e-5f; };
struct AdamWArgs {
    BufferHandle param, grad, m, v;
    uint64_t count = 0;
    float lr = 0, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0;
    uint64_t step = 0;
};

// Extension interface a backend implements once the operators exist. Not implemented by any
// backend in DX11 v0.1; callers must check operator_support() first.
class TransformerOps {
public:
    virtual ~TransformerOps() = default;
    virtual void attention(const AttentionArgs&) = 0;
    virtual void softmax(BufferHandle x, BufferHandle y, uint32_t rows, uint32_t cols) = 0;
    virtual void layer_norm(const NormArgs&) = 0;
    virtual void layer_norm_backward(const NormArgs&, BufferHandle dy, BufferHandle dx, BufferHandle dgamma, BufferHandle dbeta) = 0;
    virtual void gelu_backward(BufferHandle x, BufferHandle dy, BufferHandle dx, uint64_t count) = 0;
    virtual void embedding(BufferHandle table, BufferHandle ids, BufferHandle out, uint32_t tokens, uint32_t width) = 0;
    virtual void embedding_backward(BufferHandle dout, BufferHandle ids, BufferHandle dtable, uint32_t tokens, uint32_t width) = 0;
    // C = op(A) * op(B) with transposes, for backpropagation.
    virtual void gemm_transposed(const GemmArgs&, bool transpose_a, bool transpose_b, bool accumulate) = 0;
    virtual void accumulate(BufferHandle dst, BufferHandle src, uint64_t count, float scale) = 0;
    virtual void adamw(const AdamWArgs&) = 0;
};

}  // namespace bc
