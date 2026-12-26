// Shared helpers for BioCompute Platform kernels (GLSL 450, Vulkan 1.1).
// The hash and dropout functions must stay bit-identical to core.hpp.
uint bc_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
bool bc_dropout_keep(uint seed, uint index, float p) {
    uint h = bc_hash(seed ^ bc_hash(index + 0x9e3779b9u));
    float u = float(h >> 8) * (1.0 / 16777216.0);
    return u >= p;
}
// Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), adequate for FP32.
float bc_erf(float x) {
    float s = sign(x); x = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * x);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
    return s * y;
}
float bc_tanh(float x) {
    x = clamp(x, -15.0, 15.0);
    float e = exp(2.0 * x);
    return (e - 1.0) / (e + 1.0);
}
float bc_sigmoid(float x) { return 1.0 / (1.0 + exp(-clamp(x, -80.0, 80.0))); }
const float BC_INV_SQRT2 = 0.70710678118654752;
const float BC_INV_SQRT2PI = 0.39894228040143268;
const float BC_SQRT2_OVER_PI = 0.79788456080286536;
// Linear invocation index for 2D dispatch grids (x up to 65535 groups).
uint bc_linear_index(uint local_size) {
    return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * local_size;
}
uint bc_group_index() { return gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x; }
