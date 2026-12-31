// Vulkan implementations of BioCompute operations. Each kernel validates its
// preconditions and throws Unsupported when it cannot run, which makes the
// dispatcher fall back to the CPU reference (counted in backend stats).
#include "vulkan_backend.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace bc {
namespace detail {
namespace {

constexpr int kMaxRank = 6;
using u32 = uint32_t;

const Buffer* B(const Tensor& t) { return t.defined() ? t.storage()->buffer.get() : nullptr; }

u32 U(int64_t v, const char* what) {
    if (v < 0 || v > int64_t(std::numeric_limits<u32>::max()))
        fail(ErrorCode::Unsupported, std::string("Vulkan kernel limit exceeded: ") + what);
    return u32(v);
}

void require_f32(const Tensor& t, const char* op) {
    if (t.defined() && t.dtype() != DType::F32)
        fail(ErrorCode::Unsupported, std::string(op) + ": Vulkan kernel supports float32 only, got " + dtype_name(t.dtype()));
}

// Contiguous with zero offset (kernels that index from element 0).
Tensor dense0(const Tensor& t) {
    if (!t.defined()) return t;
    if (t.is_contiguous() && t.offset() == 0) return t;
    NoGradGuard ng;
    return t.clone();
}

Tensor out_on(const Tensor& like, const Shape& shape, DType dt) {
    return empty(shape, TensorOptions(like.device()).with_dtype(dt));
}

struct Layout {
    Shape shape;
    std::vector<Shape> strides;
};

// Drop size-1 dimensions and merge dimensions that are contiguous for every
// operand, so most tensors reach the kernels with rank 1 or 2.
Layout coalesce(const Shape& shape, const std::vector<Shape>& strides) {
    Layout l;
    l.strides.resize(strides.size());
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 1) continue;
        bool merge = !l.shape.empty();
        for (size_t k = 0; k < strides.size() && merge; ++k)
            merge = l.strides[k].back() == strides[k][d] * shape[d];
        if (merge) {
            l.shape.back() *= shape[d];
            for (size_t k = 0; k < strides.size(); ++k) l.strides[k].back() = strides[k][d];
        } else {
            l.shape.push_back(shape[d]);
            for (size_t k = 0; k < strides.size(); ++k) l.strides[k].push_back(strides[k][d]);
        }
    }
    if (l.shape.empty()) {
        l.shape = {1};
        for (auto& s : l.strides) s = {0};
    }
    if (l.shape.size() > size_t(kMaxRank))
        fail(ErrorCode::Unsupported, "Vulkan elementwise kernels support at most 6 non-contiguous dimensions");
    return l;
}

void launch(VulkanBackend& be, const char* kernel, const std::vector<const Buffer*>& bufs, const void* push,
            size_t bytes, uint64_t threads, uint32_t local = 256) {
    u32 gx, gy;
    VulkanBackend::grid((threads + local - 1) / local, &gx, &gy);
    be.dispatch(kernel, bufs, push, bytes, gx, gy, 1);
}

void launch_groups(VulkanBackend& be, const char* kernel, const std::vector<const Buffer*>& bufs, const void* push,
                   size_t bytes, uint64_t groups) {
    u32 gx, gy;
    VulkanBackend::grid(groups, &gx, &gy);
    be.dispatch(kernel, bufs, push, bytes, gx, gy, 1);
}

struct UnaryPush {
    u32 rank, n, op, seed;
    u32 shape[6], si[6], so[6];
    u32 offi, offo;
    float a, b;
};
static_assert(sizeof(UnaryPush) <= kVkPushBytes, "push constants");

struct BinaryPush {
    u32 rank_op, n;
    u32 shape[6], sa[6], sb[6], so[6];
    u32 offa, offb, offo;
    float a, b;
};
static_assert(sizeof(BinaryPush) <= kVkPushBytes, "push constants");

int unary_code(const std::string& fn) {
    static const std::map<std::string, int> codes = {
        {"identity", 0}, {"neg", 1}, {"exp", 2}, {"log", 3}, {"sqrt", 4}, {"rsqrt", 5}, {"tanh", 6},
        {"sigmoid", 7}, {"relu", 8}, {"gelu", 9}, {"gelu_tanh", 10}, {"silu", 11}, {"abs", 12},
        {"square", 13}, {"add_scalar", 14}, {"mul_scalar", 15}, {"pow_scalar", 16}, {"clamp", 17},
        {"dropout", 18}};
    auto it = codes.find(fn);
    if (it == codes.end()) fail(ErrorCode::InvalidArgument, "unknown unary fn '" + fn + "'");
    return it->second;
}

int binary_code(const std::string& fn) {
    static const std::map<std::string, int> codes = {
        {"add", 0}, {"sub", 1}, {"mul", 2}, {"div", 3}, {"maximum", 4}, {"minimum", 5},
        {"relu_grad", 10}, {"gelu_grad", 11}, {"gelu_tanh_grad", 12}, {"silu_grad", 13}, {"abs_grad", 14},
        {"clamp_grad", 15}, {"tanh_grad", 16}, {"sigmoid_grad", 17}, {"mask_ge", 18}, {"mask_lt", 19}};
    auto it = codes.find(fn);
    if (it == codes.end()) fail(ErrorCode::InvalidArgument, "unknown binary fn '" + fn + "'");
    return it->second;
}

// y[out strides] = op(x[in strides]) over `shape`; in may alias out.
void unary_launch(const Tensor& x, const Shape& in_strides, int64_t in_off, const Tensor& out,
                  const Shape& out_strides, int64_t out_off, const Shape& shape, int op, float a, float b, u32 seed) {
    int64_t n = numel(shape);
    if (!n) return;
    Layout l = coalesce(shape, {in_strides, out_strides});
    UnaryPush p{};
    p.rank = u32(l.shape.size());
    p.n = U(n, "element count");
    p.op = u32(op);
    p.seed = seed;
    for (size_t d = 0; d < l.shape.size(); ++d) {
        p.shape[d] = U(l.shape[d], "shape");
        p.si[d] = U(l.strides[0][d], "stride");
        p.so[d] = U(l.strides[1][d], "stride");
    }
    p.offi = U(in_off, "offset");
    p.offo = U(out_off, "offset");
    p.a = a;
    p.b = b;
    launch(vk_backend(out), "bc_unary", {B(x), B(out)}, &p, sizeof(p), uint64_t(n));
}

void binary_launch(const Tensor& x, const Shape& sx, const Tensor& y, const Shape& sy, const Tensor& out,
                   const Shape& so, int64_t out_off, const Shape& shape, int op, float a, float b) {
    int64_t n = numel(shape);
    if (!n) return;
    Layout l = coalesce(shape, {sx, sy, so});
    BinaryPush p{};
    p.rank_op = u32(l.shape.size()) | (u32(op) << 8);
    p.n = U(n, "element count");
    for (size_t d = 0; d < l.shape.size(); ++d) {
        p.shape[d] = U(l.shape[d], "shape");
        p.sa[d] = U(l.strides[0][d], "stride");
        p.sb[d] = U(l.strides[1][d], "stride");
        p.so[d] = U(l.strides[2][d], "stride");
    }
    p.offa = U(x.offset(), "offset");
    p.offb = U(y.offset(), "offset");
    p.offo = U(out_off, "offset");
    p.a = a;
    p.b = b;
    launch(vk_backend(out), "bc_binary", {B(x), B(y), B(out)}, &p, sizeof(p), uint64_t(n));
}

bool is_word(DType t) { return dtype_size(t) == 4; }

std::vector<Tensor> vk_unary(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& x = in[0];
    require_f32(x, "unary");
    int op = unary_code(at.get_string("fn"));
    Tensor out = out_on(x, x.shape(), DType::F32);
    unary_launch(x, x.strides(), x.offset(), out, out.strides(), 0, x.shape(), op, float(at.get_float("a", 0)),
                 float(at.get_float("b", 0)), u32(at.get_int("seed", 0)));
    return {out};
}

std::vector<Tensor> vk_binary(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &y = in[1];
    require_f32(x, "binary");
    require_f32(y, "binary");
    Shape shape = broadcast_shapes(x.shape(), y.shape());
    Tensor out = out_on(x, shape, DType::F32);
    binary_launch(x, broadcast_strides(x, shape), y, broadcast_strides(y, shape), out, out.strides(), 0, shape,
                  binary_code(at.get_string("fn")), float(at.get_float("a", 0)), float(at.get_float("b", 0)));
    return {out};
}

std::vector<Tensor> vk_contiguous(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    if (!is_word(x.dtype())) fail(ErrorCode::Unsupported, "Vulkan strided copy supports 4-byte element types only");
    Tensor out = out_on(x, x.shape(), x.dtype());
    if (x.is_contiguous()) {
        if (x.numel())
            x.backend().copy(*x.storage()->buffer, size_t(x.offset()) * 4, *out.storage()->buffer, 0, x.nbytes());
        return {out};
    }
    unary_launch(x, x.strides(), x.offset(), out, out.strides(), 0, x.shape(), 0, 0, 0, 0);
    return {out};
}

std::vector<Tensor> vk_cast(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor x = in[0];
    DType to = DType(at.get_int("dtype"));
    struct { u32 n, mode, offi; } p{};
    int mode = -1;
    if (x.dtype() == DType::F32 && to == DType::F16) mode = 0;
    else if (x.dtype() == DType::F16 && to == DType::F32) mode = 1;
    else if (x.dtype() == DType::I32 && to == DType::F32) mode = 2;
    else if (x.dtype() == DType::F32 && to == DType::I32) mode = 3;
    if (mode < 0)
        fail(ErrorCode::Unsupported, std::string("Vulkan cast ") + dtype_name(x.dtype()) + " -> " + dtype_name(to));
    if (!x.is_contiguous()) {
        if (!is_word(x.dtype())) fail(ErrorCode::Unsupported, "Vulkan cast of a strided float16 tensor");
        x = x.contiguous();
    }
    Tensor out = out_on(x, x.shape(), to);
    int64_t n = x.numel();
    if (!n) return {out};
    p.n = U(n, "element count");
    p.mode = u32(mode);
    p.offi = U(x.offset(), "offset");
    launch(vk_backend(out), "bc_cast", {B(x), B(out)}, &p, sizeof(p), mode == 0 ? uint64_t((n + 1) / 2) : uint64_t(n));
    return {out};
}

std::vector<Tensor> vk_copy_(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &dst = in[0], &src = in[1];
    if (!is_word(dst.dtype()) || dst.dtype() != src.dtype())
        fail(ErrorCode::Unsupported, "Vulkan copy_ supports matching 4-byte element types only");
    unary_launch(src, broadcast_strides(src, dst.shape()), src.offset(), dst, dst.strides(), dst.offset(), dst.shape(),
                 0, 0, 0, 0);
    return {};
}

std::vector<Tensor> vk_fill_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& dst = in[0];
    double v = at.get_float("value");
    if (dst.is_contiguous() && is_word(dst.dtype())) {
        u32 pattern;
        if (dst.dtype() == DType::F32) {
            float f = float(v);
            std::memcpy(&pattern, &f, 4);
        } else {
            int32_t i = int32_t(v);
            std::memcpy(&pattern, &i, 4);
        }
        if (dst.numel()) dst.backend().fill(*dst.storage()->buffer, size_t(dst.offset()) * 4, dst.nbytes(), pattern);
        return {};
    }
    require_f32(dst, "fill_");
    unary_launch(dst, dst.strides(), dst.offset(), dst, dst.strides(), dst.offset(), dst.shape(), 19, float(v), 0, 0);
    return {};
}

std::vector<Tensor> vk_add_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &dst = in[0], &src = in[1];
    require_f32(dst, "add_");
    require_f32(src, "add_");
    binary_launch(dst, dst.strides(), src, broadcast_strides(src, dst.shape()), dst, dst.strides(), dst.offset(),
                  dst.shape(), 20, float(at.get_float("alpha", 1.0)), 0);
    return {};
}

std::vector<Tensor> vk_scale_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& dst = in[0];
    require_f32(dst, "scale_");
    unary_launch(dst, dst.strides(), dst.offset(), dst, dst.strides(), dst.offset(), dst.shape(), 15,
                 float(at.get_float("factor")), 0, 0);
    return {};
}

std::vector<Tensor> vk_matmul(const std::vector<Tensor>& in, const Attrs&) {
    Tensor a = in[0], b = in[1];
    require_f32(a, "matmul");
    require_f32(b, "matmul");
    int64_t r = a.dim();
    BC_CHECK(r >= 2 && b.dim() == r, ShapeMismatch, "matmul kernel expects equal-rank inputs");
    int64_t abs_ = 0, bbs = 0;
    if (!batch_collapsible(a, &abs_)) { a = a.contiguous(); batch_collapsible(a, &abs_); }
    if (!batch_collapsible(b, &bbs)) { b = b.contiguous(); batch_collapsible(b, &bbs); }
    int64_t M = a.shape()[size_t(r - 2)], K = a.shape()[size_t(r - 1)], N = b.shape()[size_t(r - 1)];
    Shape out_shape(a.shape().begin(), a.shape().end() - 2);
    int64_t batch = numel(out_shape);
    out_shape.push_back(M);
    out_shape.push_back(N);
    Tensor out = out_on(a, out_shape, DType::F32);
    if (!out.numel()) return {out};
    if (K == 0) {
        fill_(out, 0.0);
        return {out};
    }
    struct { u32 M, N, K, batch, aoff, abs_, ars, acs, boff, bbs, brs, bcs; } p{};
    p.M = U(M, "M"); p.N = U(N, "N"); p.K = U(K, "K"); p.batch = U(batch, "batch");
    p.aoff = U(a.offset(), "offset"); p.abs_ = U(abs_, "stride");
    p.ars = U(a.strides()[size_t(r - 2)], "stride"); p.acs = U(a.strides()[size_t(r - 1)], "stride");
    p.boff = U(b.offset(), "offset"); p.bbs = U(bbs, "stride");
    p.brs = U(b.strides()[size_t(r - 2)], "stride"); p.bcs = U(b.strides()[size_t(r - 1)], "stride");
    BC_CHECK(batch <= 65535, Unsupported, "Vulkan matmul batch exceeds 65535");
    vk_backend(out).dispatch("bc_matmul", {B(a), B(b), B(out)}, &p, sizeof(p), u32((N + 31) / 32), u32((M + 31) / 32),
                             u32(batch));
    return {out};
}

std::pair<int64_t, int64_t> rows_cols(const Tensor& x) {
    int64_t cols = x.dim() ? x.shape().back() : 1;
    return {cols ? x.numel() / cols : 0, cols};
}

// mode: 0 sum, 1 max, 2 nonfinite, 3 argmax
Tensor reduce_rows(const Tensor& x0, u32 mode) {
    Tensor x = dense0(x0);
    require_f32(x, "reduction");
    auto [rows, cols] = rows_cols(x);
    struct { u32 rows, cols, mode, chunks, chunk_cols; } p{};
    p.rows = U(rows, "rows");
    p.cols = U(cols, "cols");
    p.mode = mode;
    bool split = mode != 3 && rows < 64 && cols > 32768;
    u32 chunk_cols = split ? 16384u : U(std::max<int64_t>(cols, 1), "cols");
    u32 chunks = split ? u32((cols + chunk_cols - 1) / chunk_cols) : 1u;
    p.chunks = chunks;
    p.chunk_cols = chunk_cols;
    DType out_dtype = mode == 3 ? DType::I32 : DType::F32;
    Tensor out = out_on(x, {rows * int64_t(chunks)}, out_dtype);
    if (!rows) return out;
    launch_groups(vk_backend(out), "bc_reduce", {B(x), B(out)}, &p, sizeof(p), uint64_t(rows) * chunks);
    if (chunks > 1) out = reduce_rows(out.reshape({rows, int64_t(chunks)}), mode == 1 ? 1u : 0u);
    return out;
}

std::vector<Tensor> vk_sum_last(const std::vector<Tensor>& in, const Attrs&) { return {reduce_rows(in[0], 0)}; }
std::vector<Tensor> vk_max_last(const std::vector<Tensor>& in, const Attrs&) { return {reduce_rows(in[0], 1)}; }
std::vector<Tensor> vk_argmax_last(const std::vector<Tensor>& in, const Attrs&) { return {reduce_rows(in[0], 3)}; }
std::vector<Tensor> vk_nonfinite(const std::vector<Tensor>& in, const Attrs&) {
    Tensor x = in[0];
    return {reduce_rows(x.reshape({1, x.numel()}), 2).reshape({1})};
}

std::vector<Tensor> softmax_family(const Tensor& x0, const Tensor& g0, u32 mode) {
    Tensor x = dense0(x0), g = dense0(g0);
    require_f32(x, "softmax");
    require_f32(g, "softmax");
    auto [rows, cols] = rows_cols(x);
    Tensor out = out_on(x, x.shape(), DType::F32);
    struct { u32 rows, cols, mode; } p{U(rows, "rows"), U(cols, "cols"), mode};
    if (rows) launch_groups(vk_backend(out), "bc_softmax", {B(x), B(g), B(out)}, &p, sizeof(p), uint64_t(rows));
    return {out};
}

struct NormPush {
    u32 rows, cols, mode, has_w, has_b;
    float eps;
};

std::vector<Tensor> vk_layer_norm(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor x = dense0(in[0]), w = dense0(in[1]), b = dense0(in[2]);
    for (const auto& t : {x, w, b}) require_f32(t, "layer_norm");
    auto [rows, cols] = rows_cols(x);
    Tensor y = out_on(x, x.shape(), DType::F32), mean = out_on(x, {rows}, DType::F32), rstd = out_on(x, {rows}, DType::F32);
    NormPush p{U(rows, "rows"), U(cols, "cols"), 0, w.defined(), b.defined(), float(at.get_float("eps", 1e-5))};
    if (rows)
        launch_groups(vk_backend(y), "bc_norm", {B(x), B(w), B(b), B(y), B(mean), B(rstd)}, &p, sizeof(p), uint64_t(rows));
    return {y, mean, rstd};
}

std::vector<Tensor> vk_layer_norm_backward(const std::vector<Tensor>& in, const Attrs&) {
    Tensor g = dense0(in[0]), x = dense0(in[1]), mean = dense0(in[2]), rstd = dense0(in[3]), w = dense0(in[4]);
    for (const auto& t : {g, x, mean, rstd, w}) require_f32(t, "layer_norm_backward");
    auto [rows, cols] = rows_cols(x);
    Tensor dx = out_on(x, x.shape(), DType::F32), dw = out_on(x, {cols}, DType::F32), db = out_on(x, {cols}, DType::F32);
    auto& be = vk_backend(dx);
    NormPush p{U(rows, "rows"), U(cols, "cols"), 2, w.defined(), 1, 0};
    if (rows) launch_groups(be, "bc_norm", {B(x), B(w), nullptr, B(dx), B(mean), B(rstd), B(g)}, &p, sizeof(p), uint64_t(rows));
    NormPush q{U(rows, "rows"), U(cols, "cols"), 4, w.defined(), 1, 0};
    launch(be, "bc_norm", {B(x), B(w), B(db), nullptr, B(mean), B(rstd), B(g), B(dw)}, &q, sizeof(q), uint64_t(cols));
    return {dx, dw, db};
}

std::vector<Tensor> vk_rms_norm(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor x = dense0(in[0]), w = dense0(in[1]);
    for (const auto& t : {x, w}) require_f32(t, "rms_norm");
    auto [rows, cols] = rows_cols(x);
    Tensor y = out_on(x, x.shape(), DType::F32), rstd = out_on(x, {rows}, DType::F32);
    NormPush p{U(rows, "rows"), U(cols, "cols"), 1, w.defined(), 0, float(at.get_float("eps", 1e-6))};
    if (rows)
        launch_groups(vk_backend(y), "bc_norm", {B(x), B(w), nullptr, B(y), nullptr, B(rstd)}, &p, sizeof(p), uint64_t(rows));
    return {y, rstd};
}

std::vector<Tensor> vk_rms_norm_backward(const std::vector<Tensor>& in, const Attrs&) {
    Tensor g = dense0(in[0]), x = dense0(in[1]), rstd = dense0(in[2]), w = dense0(in[3]);
    for (const auto& t : {g, x, rstd, w}) require_f32(t, "rms_norm_backward");
    auto [rows, cols] = rows_cols(x);
    Tensor dx = out_on(x, x.shape(), DType::F32), dw = out_on(x, {cols}, DType::F32);
    auto& be = vk_backend(dx);
    NormPush p{U(rows, "rows"), U(cols, "cols"), 3, w.defined(), 0, 0};
    if (rows) launch_groups(be, "bc_norm", {B(x), B(w), nullptr, B(dx), nullptr, B(rstd), B(g)}, &p, sizeof(p), uint64_t(rows));
    NormPush q{U(rows, "rows"), U(cols, "cols"), 5, w.defined(), 0, 0};
    launch(be, "bc_norm", {B(x), B(w), nullptr, nullptr, nullptr, B(rstd), B(g), B(dw)}, &q, sizeof(q), uint64_t(cols));
    return {dx, dw};
}

struct EmbPush {
    u32 n, dim, vocab, mode, idx_off;
};

std::vector<Tensor> vk_embedding(const std::vector<Tensor>& in, const Attrs&) {
    Tensor w = dense0(in[0]);
    const Tensor& idx = in[1];
    require_f32(w, "embedding");
    BC_CHECK(idx.dtype() == DType::I32 && w.dim() == 2, InvalidArgument, "embedding expects f32 [V,D] and int32 indices");
    Shape out_shape = idx.shape();
    out_shape.push_back(w.shape()[1]);
    Tensor out = out_on(w, out_shape, DType::F32);
    EmbPush p{U(idx.numel(), "tokens"), U(w.shape()[1], "dim"), U(w.shape()[0], "vocab"), 0, U(idx.offset(), "offset")};
    if (out.numel()) launch(vk_backend(out), "bc_embedding", {B(w), B(idx), B(out)}, &p, sizeof(p), uint64_t(out.numel()));
    return {out};
}

std::vector<Tensor> vk_embedding_backward(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor g = dense0(in[0]);
    const Tensor& idx = in[1];
    require_f32(g, "embedding_backward");
    int64_t V = at.get_int("num_weights"), D = g.shape().back();
    Tensor out = out_on(g, {V, D}, DType::F32);
    EmbPush p{U(idx.numel(), "tokens"), U(D, "dim"), U(V, "vocab"), 1, U(idx.offset(), "offset")};
    uint64_t threads = uint64_t(V) * uint64_t((D + 31) / 32);
    if (out.numel()) launch(vk_backend(out), "bc_embedding", {nullptr, B(idx), B(out), B(g)}, &p, sizeof(p), threads);
    return {out};
}

struct XentPush {
    u32 rows, cols, mode, t_off;
    int32_t ignore_index;
};

std::vector<Tensor> vk_cross_entropy(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor x = dense0(in[0]);
    const Tensor& t = in[1];
    require_f32(x, "cross_entropy");
    auto [rows, cols] = rows_cols(x);
    Tensor loss = out_on(x, {rows}, DType::F32), valid = out_on(x, {rows}, DType::F32);
    XentPush p{U(rows, "rows"), U(cols, "cols"), 0, U(t.offset(), "offset"), int32_t(at.get_int("ignore_index", -100))};
    if (rows)
        launch_groups(vk_backend(loss), "bc_xent", {B(x), B(t), nullptr, B(loss), B(valid)}, &p, sizeof(p), uint64_t(rows));
    return {loss, valid};
}

std::vector<Tensor> vk_cross_entropy_backward(const std::vector<Tensor>& in, const Attrs& at) {
    Tensor x = dense0(in[0]), g = dense0(in[2]);
    const Tensor& t = in[1];
    require_f32(x, "cross_entropy_backward");
    require_f32(g, "cross_entropy_backward");
    auto [rows, cols] = rows_cols(x);
    Tensor out = out_on(x, x.shape(), DType::F32);
    XentPush p{U(rows, "rows"), U(cols, "cols"), 1, U(t.offset(), "offset"), int32_t(at.get_int("ignore_index", -100))};
    if (rows) launch_groups(vk_backend(out), "bc_xent", {B(x), B(t), B(g), B(out)}, &p, sizeof(p), uint64_t(rows));
    return {out};
}

struct OptPush {
    u32 n, mode, flags, pad;
    float lr, b1, b2, eps, wd, bc1, bc2, extra;
};

void require_owned(const Tensor& t, const char* op) {
    if (t.defined() && (!t.is_contiguous() || t.offset() != 0 || t.dtype() != DType::F32))
        fail(ErrorCode::Unsupported, std::string(op) + ": Vulkan kernel needs dense float32 state tensors");
}

std::vector<Tensor> vk_adamw(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &p = in[0], &m = in[2], &v = in[3];
    Tensor g = dense0(in[1]);
    for (const auto& t : {p, m, v}) require_owned(t, "adamw_");
    require_f32(g, "adamw_");
    OptPush q{U(p.numel(), "elements"), 0, 0, 0,
              float(at.get_float("lr")), float(at.get_float("beta1")), float(at.get_float("beta2")),
              float(at.get_float("eps")), float(at.get_float("weight_decay")), float(at.get_float("bc1")),
              float(at.get_float("bc2")), 0};
    if (p.numel()) launch(vk_backend(p), "bc_optim", {B(p), B(g), B(m), B(v)}, &q, sizeof(q), uint64_t(p.numel()));
    return {};
}

std::vector<Tensor> vk_sgd(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &p = in[0], &buf = in[2];
    Tensor g = dense0(in[1]);
    require_owned(p, "sgd_");
    require_owned(buf, "sgd_");
    require_f32(g, "sgd_");
    double mom = at.get_float("momentum", 0);
    BC_CHECK(mom == 0 || buf.defined(), InvalidArgument, "sgd_ with momentum needs a momentum buffer");
    u32 flags = (at.get_int("nesterov", 0) ? 1u : 0u) | (at.get_int("first", 0) ? 2u : 0u) | (mom != 0 ? 4u : 0u);
    OptPush q{U(p.numel(), "elements"), 1, flags, 0, float(at.get_float("lr")), float(mom),
              float(at.get_float("dampening", 0)), 0, float(at.get_float("weight_decay", 0)), 0, 0, 0};
    if (p.numel()) launch(vk_backend(p), "bc_optim", {B(p), B(g), B(buf)}, &q, sizeof(q), uint64_t(p.numel()));
    return {};
}

std::vector<Tensor> vk_clip_scale(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& t = in[0];
    Tensor total = dense0(in[1]);
    require_owned(t, "clip_scale_");
    require_f32(total, "clip_scale_");
    OptPush q{U(t.numel(), "elements"), 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, float(at.get_float("max_norm"))};
    if (t.numel()) launch(vk_backend(t), "bc_optim", {B(t), B(total)}, &q, sizeof(q), uint64_t(t.numel()));
    return {};
}

}  // namespace

void register_vulkan_kernels() {
    auto& R = raw_registry();
    auto K = [&](const char* op, KernelFn fn) { R.set_kernel(op, DeviceKind::Vulkan, std::move(fn)); };
    K("unary", vk_unary);
    K("binary", vk_binary);
    K("contiguous", vk_contiguous);
    K("cast", vk_cast);
    K("copy_", vk_copy_);
    K("fill_", vk_fill_);
    K("add_", vk_add_);
    K("scale_", vk_scale_);
    K("matmul", vk_matmul);
    K("sum_last", vk_sum_last);
    K("max_last", vk_max_last);
    K("argmax_last", vk_argmax_last);
    K("nonfinite_count", vk_nonfinite);
    K("softmax_last", [](const std::vector<Tensor>& in, const Attrs&) { return softmax_family(in[0], Tensor(), 0); });
    K("log_softmax_last", [](const std::vector<Tensor>& in, const Attrs&) { return softmax_family(in[0], Tensor(), 1); });
    K("softmax_backward", [](const std::vector<Tensor>& in, const Attrs&) { return softmax_family(in[0], in[1], 2); });
    K("log_softmax_backward", [](const std::vector<Tensor>& in, const Attrs&) { return softmax_family(in[0], in[1], 3); });
    K("layer_norm", vk_layer_norm);
    K("layer_norm_backward", vk_layer_norm_backward);
    K("rms_norm", vk_rms_norm);
    K("rms_norm_backward", vk_rms_norm_backward);
    K("embedding", vk_embedding);
    K("embedding_backward", vk_embedding_backward);
    K("cross_entropy_rows", vk_cross_entropy);
    K("cross_entropy_backward", vk_cross_entropy_backward);
    K("adamw_", vk_adamw);
    K("sgd_", vk_sgd);
    K("clip_scale_", vk_clip_scale);
    // quantize_int8_rows / linear_int8: no Vulkan kernel yet (CPU fallback).
}

}  // namespace detail
}  // namespace bc
