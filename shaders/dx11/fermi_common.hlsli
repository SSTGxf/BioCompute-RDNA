// BioCompute DX11 "Project Fermi" GEMM common definitions. HLSL Shader Model 5.0 (cs_5_0).
//
// C[M x N] = act(A[M x K] * B[K x N] + bias[N]), FP32, row-major, arbitrary dimensions.
// Raw (ByteAddress) buffers so the vectorized kernels can use Load4 on 16-byte-aligned rows.
//
// The same source is compiled two ways:
//   * fxc / D3DCompile cs_5_0 for Direct3D 11 (the shipping path), and
//   * glslang -D (HLSL front end) to SPIR-V with BC_VK defined, only so the kernel logic can be
//     executed on software Vulkan in Linux CI. BC_VK never ships to Direct3D.
#ifndef BC_FERMI_COMMON
#define BC_FERMI_COMMON
#ifdef BC_VK
#define BC_BIND(n) [[vk::binding(n, 0)]]
#else
#define BC_BIND(n)
#endif

BC_BIND(0) ByteAddressBuffer gA : register(t0);
BC_BIND(1) ByteAddressBuffer gB : register(t1);
BC_BIND(2) ByteAddressBuffer gBias : register(t2);
BC_BIND(3) RWByteAddressBuffer gC : register(u0);

BC_BIND(4) cbuffer GemmParams : register(b0)
{
    uint gM;        // rows of A and C
    uint gN;        // columns of B and C
    uint gK;        // inner dimension
    uint gRowBase;  // first C row of this dispatch (chunked dispatch for TDR safety)
    uint gAct;      // 0 none, 1 ReLU, 2 GELU (tanh approximation)
    uint gHasBias;  // 1: add bias[col]
    uint gVecA;     // 1: K % 4 == 0, rows of A may be read with Load4
    uint gVecB;     // 1: N % 4 == 0, rows of B may be read with Load4
};

// Real branches, not "?:": HLSL evaluates both operands of the conditional operator, so a
// ternary-guarded load still reads out of bounds (harmless on D3D11 raw buffers, which return 0,
// but a crash on Vulkan without robustness; found as an intermittent lavapipe segfault).
float bc_load_a(uint r, uint k)
{
    float v = 0.0f;
    [branch] if (r < gM && k < gK)
        v = asfloat(gA.Load((r * gK + k) << 2));
    return v;
}
float bc_load_b(uint k, uint c)
{
    float v = 0.0f;
    [branch] if (k < gK && c < gN)
        v = asfloat(gB.Load((k * gN + c) << 2));
    return v;
}
// Four consecutive A elements of row r starting at k (k % 4 == 0). Vector path only when the
// whole quad is in range and rows are 16-byte aligned; otherwise guarded scalar loads.
float4 bc_load_a4(uint r, uint k)
{
    if (gVecA != 0 && r < gM && k + 3 < gK)
        return asfloat(gA.Load4((r * gK + k) << 2));
    return float4(bc_load_a(r, k), bc_load_a(r, k + 1), bc_load_a(r, k + 2), bc_load_a(r, k + 3));
}
float4 bc_load_b4(uint k, uint c)
{
    if (gVecB != 0 && k < gK && c + 3 < gN)
        return asfloat(gB.Load4((k * gN + c) << 2));
    return float4(bc_load_b(k, c), bc_load_b(k, c + 1), bc_load_b(k, c + 2), bc_load_b(k, c + 3));
}
float bc_epilogue(float v, uint c)
{
    if (gHasBias != 0)
        v += asfloat(gBias.Load(c << 2));
    if (gAct == 1)
        v = max(v, 0.0f);
    else if (gAct == 2)
    {
        // tanh(u) = 1 - 2/(exp(2u)+1): saturates to +-1 instead of inf/inf = NaN. fxc lowers the
        // tanh intrinsic to an exp ratio that overflows for |u| > ~44 (found on WARP in CI).
        float u = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -20.0f, 20.0f);
        v = 0.5f * v * (2.0f - 2.0f / (exp(2.0f * u) + 1.0f));
    }
    return v;
}
void bc_store_c(uint r, uint c, float v)
{
    if (r < gM && c < gN)
        gC.Store((r * gN + c) << 2, asuint(bc_epilogue(v, c)));
}
#endif
