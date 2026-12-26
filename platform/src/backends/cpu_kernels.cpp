// CPU reference kernels. These define the numerical contract every device
// backend is validated against.
#include "../internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace bc {
namespace detail {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kSqrt2OverPi = 0.79788456080286535588;

template <class F> auto with_float(DType dt, const char* op, F&& f) {
    if (dt == DType::F32) return f(float{});
    if (dt == DType::F64) return f(double{});
    fail(ErrorCode::Unsupported, std::string(op) + ": CPU kernel does not support dtype " + dtype_name(dt));
}

// Odometer-style strided loop over [begin, end) of `shape` for K operands.
template <size_t K, class F>
void strided_loop(const Shape& shape, const std::array<const int64_t*, K>& strides,
                  const std::array<int64_t, K>& base, int64_t begin, int64_t end, F&& fn) {
    size_t r = shape.size();
    std::vector<int64_t> idx(r, 0);
    std::array<int64_t, K> off = base;
    int64_t rem = begin;
    for (size_t d = r; d-- > 0;) {
        int64_t n = shape[d];
        idx[d] = n ? rem % n : 0;
        rem = n ? rem / n : 0;
        for (size_t k = 0; k < K; ++k) off[k] += idx[d] * strides[k][d];
    }
    for (int64_t i = begin; i < end; ++i) {
        fn(i, off);
        for (size_t d = r; d-- > 0;) {
            ++idx[d];
            for (size_t k = 0; k < K; ++k) off[k] += strides[k][d];
            if (idx[d] < shape[d]) break;
            for (size_t k = 0; k < K; ++k) off[k] -= strides[k][d] * shape[d];
            idx[d] = 0;
        }
    }
}

template <class T> T load(const void* base, DType dt, int64_t i) {
    const char* p = static_cast<const char*>(base);
    switch (dt) {
        case DType::F32: return T(reinterpret_cast<const float*>(p)[i]);
        case DType::F64: return T(reinterpret_cast<const double*>(p)[i]);
        case DType::F16: return T(half_to_float(reinterpret_cast<const uint16_t*>(p)[i]));
        case DType::I32: return T(reinterpret_cast<const int32_t*>(p)[i]);
        case DType::I8: return T(reinterpret_cast<const int8_t*>(p)[i]);
    }
    return T(0);
}

void store(void* base, DType dt, int64_t i, double v) {
    char* p = static_cast<char*>(base);
    switch (dt) {
        case DType::F32: reinterpret_cast<float*>(p)[i] = float(v); break;
        case DType::F64: reinterpret_cast<double*>(p)[i] = v; break;
        case DType::F16: reinterpret_cast<uint16_t*>(p)[i] = float_to_half(float(v)); break;
        case DType::I32: reinterpret_cast<int32_t*>(p)[i] = int32_t(v); break;
        case DType::I8: reinterpret_cast<int8_t*>(p)[i] = int8_t(v); break;
    }
}

void* storage_base(const Tensor& t) {
    return static_cast<CpuBuffer*>(t.storage()->buffer.get())->data;
}

Tensor out_like(const Shape& shape, DType dt) { return empty(shape, TensorOptions(kernel_device()).with_dtype(dt)); }

// Contiguous copy / cast of a strided tensor.
Tensor strided_copy(const Tensor& x, DType out_dtype) {
    Tensor out = out_like(x.shape(), out_dtype);
    int64_t n = x.numel();
    if (!n) return out;
    void* src = storage_base(x);
    void* dst = cpu_ptr(out);
    size_t es = dtype_size(x.dtype());
    if (x.is_contiguous() && out_dtype == x.dtype()) {
        std::memcpy(dst, static_cast<char*>(src) + x.offset() * int64_t(es), size_t(n) * es);
        return out;
    }
    Shape st = x.strides();
    parallel_for(n, 1 << 15, [&](int64_t b, int64_t e) {
        strided_loop<1>(x.shape(), {st.data()}, {x.offset()}, b, e, [&](int64_t i, const std::array<int64_t, 1>& o) {
            if (out_dtype == x.dtype())
                std::memcpy(static_cast<char*>(dst) + i * int64_t(es), static_cast<char*>(src) + o[0] * int64_t(es), es);
            else
                store(dst, out_dtype, i, load<double>(src, x.dtype(), o[0]));
        });
    });
    return out;
}

template <class T> T unary_fn(int code, T x, double a, double b) {
    switch (code) {
        case 0: return x;
        case 1: return -x;
        case 2: return std::exp(x);
        case 3: return std::log(x);
        case 4: return std::sqrt(x);
        case 5: return T(1) / std::sqrt(x);
        case 6: return std::tanh(x);
        case 7: return T(1) / (T(1) + std::exp(-x));
        case 8: return x > T(0) ? x : T(0);
        case 9: return T(0.5) * x * (T(1) + std::erf(x * T(kInvSqrt2)));
        case 10: return T(0.5) * x * (T(1) + std::tanh(T(kSqrt2OverPi) * (x + T(0.044715) * x * x * x)));
        case 11: return x / (T(1) + std::exp(-x));
        case 12: return std::abs(x);
        case 13: return x * x;
        case 14: return x + T(a);
        case 15: return x * T(a);
        case 16: return std::pow(x, T(a));
        case 17: return std::min(std::max(x, T(a)), T(b));
    }
    return x;
}

int unary_code(const std::string& fn) {
    static const std::map<std::string, int> codes = {
        {"identity", 0}, {"neg", 1}, {"exp", 2}, {"log", 3}, {"sqrt", 4}, {"rsqrt", 5}, {"tanh", 6},
        {"sigmoid", 7}, {"relu", 8}, {"gelu", 9}, {"gelu_tanh", 10}, {"silu", 11}, {"abs", 12},
        {"square", 13}, {"add_scalar", 14}, {"mul_scalar", 15}, {"pow_scalar", 16}, {"clamp", 17},
        {"dropout", 18}};
    auto it = codes.find(fn);
    BC_CHECK(it != codes.end(), InvalidArgument, "unknown unary fn '" + fn + "'");
    return it->second;
}

template <class T> T binary_fn(int code, T x, T y, double a, double b) {
    switch (code) {
        case 0: return x + y;
        case 1: return x - y;
        case 2: return x * y;
        case 3: return x / y;
        case 4: return std::max(x, y);
        case 5: return std::min(x, y);
        case 10: return y > T(0) ? x : T(0);  // relu_grad(g, x)
        case 11: {                             // gelu_grad(g, x)
            T cdf = T(0.5) * (T(1) + std::erf(y * T(kInvSqrt2)));
            T pdf = T(kInvSqrt2Pi) * std::exp(T(-0.5) * y * y);
            return x * (cdf + y * pdf);
        }
        case 12: {  // gelu_tanh_grad(g, x)
            T inner = T(kSqrt2OverPi) * (y + T(0.044715) * y * y * y);
            T t = std::tanh(inner);
            T d = T(kSqrt2OverPi) * (T(1) + T(3 * 0.044715) * y * y);
            return x * (T(0.5) * (T(1) + t) + T(0.5) * y * (T(1) - t * t) * d);
        }
        case 13: {  // silu_grad(g, x)
            T s = T(1) / (T(1) + std::exp(-y));
            return x * s * (T(1) + y * (T(1) - s));
        }
        case 14: return y > T(0) ? x : (y < T(0) ? -x : T(0));            // abs_grad(g, x)
        case 15: return (y >= T(a) && y <= T(b)) ? x : T(0);              // clamp_grad(g, x)
        case 16: return x * (T(1) - y * y);                                 // tanh_grad(g, y)
        case 17: return x * y * (T(1) - y);                                 // sigmoid_grad(g, y)
        case 18: return x >= y ? T(1) : T(0);                               // mask_ge
        case 19: return x < y ? T(1) : T(0);                                // mask_lt
    }
    return x;
}

int binary_code(const std::string& fn) {
    static const std::map<std::string, int> codes = {
        {"add", 0}, {"sub", 1}, {"mul", 2}, {"div", 3}, {"maximum", 4}, {"minimum", 5},
        {"relu_grad", 10}, {"gelu_grad", 11}, {"gelu_tanh_grad", 12}, {"silu_grad", 13}, {"abs_grad", 14},
        {"clamp_grad", 15}, {"tanh_grad", 16}, {"sigmoid_grad", 17}, {"mask_ge", 18}, {"mask_lt", 19}};
    auto it = codes.find(fn);
    BC_CHECK(it != codes.end(), InvalidArgument, "unknown binary fn '" + fn + "'");
    return it->second;
}

std::vector<Tensor> k_unary(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& x = in[0];
    int code = unary_code(at.get_string("fn"));
    double a = at.get_float("a", 0), b = at.get_float("b", 0);
    uint32_t seed = uint32_t(at.get_int("seed", 0));
    return with_float(x.dtype(), "unary", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(x.shape(), x.dtype());
        T* o = cpu_data<T>(out);
        const T* base = static_cast<const T*>(storage_base(x));
        Shape st = x.strides();
        float p = float(a);
        T scale = T(1) / (T(1) - T(a));
        parallel_for(x.numel(), 1 << 14, [&](int64_t s, int64_t e) {
            strided_loop<1>(x.shape(), {st.data()}, {x.offset()}, s, e, [&](int64_t i, const std::array<int64_t, 1>& off) {
                T v = base[off[0]];
                if (code == 18) o[i] = dropout_keep(seed, uint32_t(i), p) ? v * scale : T(0);
                else o[i] = unary_fn<T>(code, v, a, b);
            });
        });
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_binary(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &y = in[1];
    BC_CHECK(x.dtype() == y.dtype(), DTypeMismatch,
             std::string("binary op dtype mismatch: ") + dtype_name(x.dtype()) + " vs " + dtype_name(y.dtype()));
    int code = binary_code(at.get_string("fn"));
    double a = at.get_float("a", 0), b = at.get_float("b", 0);
    Shape shape = broadcast_shapes(x.shape(), y.shape());
    return with_float(x.dtype(), "binary", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(shape, x.dtype());
        T* o = cpu_data<T>(out);
        const T* xb = static_cast<const T*>(storage_base(x));
        const T* yb = static_cast<const T*>(storage_base(y));
        Shape sx = broadcast_strides(x, shape), sy = broadcast_strides(y, shape);
        parallel_for(numel(shape), 1 << 14, [&](int64_t s, int64_t e) {
            strided_loop<2>(shape, {sx.data(), sy.data()}, {x.offset(), y.offset()}, s, e,
                            [&](int64_t i, const std::array<int64_t, 2>& off) {
                                o[i] = binary_fn<T>(code, xb[off[0]], yb[off[1]], a, b);
                            });
        });
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_contiguous(const std::vector<Tensor>& in, const Attrs&) {
    return {strided_copy(in[0], in[0].dtype())};
}

std::vector<Tensor> k_cast(const std::vector<Tensor>& in, const Attrs& at) {
    return {strided_copy(in[0], DType(at.get_int("dtype")))};
}

std::vector<Tensor> k_copy_(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &dst = in[0], &src = in[1];
    BC_CHECK(dst.dtype() == src.dtype(), DTypeMismatch, "copy_: dtype mismatch");
    size_t es = dtype_size(dst.dtype());
    char* d = static_cast<char*>(storage_base(dst));
    const char* s = static_cast<const char*>(storage_base(src));
    Shape sd = dst.strides(), ss = broadcast_strides(src, dst.shape());
    parallel_for(dst.numel(), 1 << 15, [&](int64_t b, int64_t e) {
        strided_loop<2>(dst.shape(), {sd.data(), ss.data()}, {dst.offset(), src.offset()}, b, e,
                        [&](int64_t, const std::array<int64_t, 2>& o) {
                            std::memcpy(d + o[0] * int64_t(es), s + o[1] * int64_t(es), es);
                        });
    });
    return {};
}

std::vector<Tensor> k_fill_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& dst = in[0];
    double v = at.get_float("value");
    void* d = storage_base(dst);
    Shape sd = dst.strides();
    strided_loop<1>(dst.shape(), {sd.data()}, {dst.offset()}, 0, dst.numel(),
                    [&](int64_t, const std::array<int64_t, 1>& o) { store(d, dst.dtype(), o[0], v); });
    return {};
}

std::vector<Tensor> k_add_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &dst = in[0], &src = in[1];
    BC_CHECK(dst.dtype() == src.dtype(), DTypeMismatch, "add_: dtype mismatch");
    double alpha = at.get_float("alpha", 1.0);
    with_float(dst.dtype(), "add_", [&](auto tag) {
        using T = decltype(tag);
        T* d = static_cast<T*>(storage_base(dst));
        const T* s = static_cast<const T*>(storage_base(src));
        Shape sd = dst.strides(), ss = broadcast_strides(src, dst.shape());
        strided_loop<2>(dst.shape(), {sd.data(), ss.data()}, {dst.offset(), src.offset()}, 0, dst.numel(),
                        [&](int64_t, const std::array<int64_t, 2>& o) { d[o[0]] += T(alpha) * s[o[1]]; });
        return 0;
    });
    return {};
}

std::vector<Tensor> k_scale_(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor& dst = in[0];
    double f = at.get_float("factor");
    with_float(dst.dtype(), "scale_", [&](auto tag) {
        using T = decltype(tag);
        T* d = static_cast<T*>(storage_base(dst));
        Shape sd = dst.strides();
        strided_loop<1>(dst.shape(), {sd.data()}, {dst.offset()}, 0, dst.numel(),
                        [&](int64_t, const std::array<int64_t, 1>& o) { d[o[0]] *= T(f); });
        return 0;
    });
    return {};
}

std::vector<Tensor> k_matmul(const std::vector<Tensor>& in, const Attrs&) {
    Tensor a = in[0], b = in[1];
    BC_CHECK(a.dtype() == b.dtype(), DTypeMismatch, "matmul dtype mismatch");
    BC_CHECK(a.dim() >= 2 && a.dim() == b.dim(), ShapeMismatch, "matmul kernel expects equal-rank inputs");
    int64_t r = a.dim();
    for (int64_t i = 0; i < r - 2; ++i)
        BC_CHECK(a.shape()[size_t(i)] == b.shape()[size_t(i)], ShapeMismatch, "matmul kernel expects equal batch shapes");
    int64_t abs_ = 0, bbs = 0;
    if (!batch_collapsible(a, &abs_)) { a = a.contiguous(); batch_collapsible(a, &abs_); }
    if (!batch_collapsible(b, &bbs)) { b = b.contiguous(); batch_collapsible(b, &bbs); }
    int64_t M = a.shape()[size_t(r - 2)], K = a.shape()[size_t(r - 1)], N = b.shape()[size_t(r - 1)];
    BC_CHECK(b.shape()[size_t(r - 2)] == K, ShapeMismatch, "matmul inner dimension mismatch");
    Shape out_shape(a.shape().begin(), a.shape().end() - 2);
    int64_t batch = numel(out_shape);
    out_shape.push_back(M);
    out_shape.push_back(N);
    return with_float(a.dtype(), "matmul", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(out_shape, a.dtype());
        T* c = cpu_data<T>(out);
        const T* A = static_cast<const T*>(storage_base(a));
        const T* B = static_cast<const T*>(storage_base(b));
        int64_t ars = a.strides()[size_t(r - 2)], acs = a.strides()[size_t(r - 1)];
        int64_t brs = b.strides()[size_t(r - 2)], bcs = b.strides()[size_t(r - 1)];
        int64_t aoff = a.offset(), boff = b.offset();
        bool dot_form = bcs != 1 && brs == 1 && acs == 1;
        std::vector<T> packed;
        if (bcs != 1 && !dot_form) {
            // Pack each batch of B as dense [K, N] for an axpy-friendly loop.
            packed.resize(size_t(batch * K * N));
            for (int64_t bi = 0; bi < batch; ++bi)
                for (int64_t k = 0; k < K; ++k)
                    for (int64_t j = 0; j < N; ++j)
                        packed[size_t((bi * K + k) * N + j)] = B[boff + bi * bbs + k * brs + j * bcs];
        }
        parallel_for(batch * M, std::max<int64_t>(1, 4096 / std::max<int64_t>(N * K / 64, 1)), [&](int64_t s, int64_t e) {
            std::vector<double> acc(static_cast<size_t>(N));
            for (int64_t row = s; row < e; ++row) {
                int64_t bi = row / M, i = row % M;
                const T* arow = A + aoff + bi * abs_ + i * ars;
                T* crow = c + row * N;
                if (dot_form) {
                    for (int64_t j = 0; j < N; ++j) {
                        const T* bcol = B + boff + bi * bbs + j * bcs;
                        double sum = 0;
                        for (int64_t k = 0; k < K; ++k) sum += double(arow[k]) * double(bcol[k]);
                        crow[j] = T(sum);
                    }
                    continue;
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t k = 0; k < K; ++k) {
                    double av = double(arow[k * acs]);
                    if (av == 0) continue;
                    const T* brow = packed.empty() ? B + boff + bi * bbs + k * brs : packed.data() + (bi * K + k) * N;
                    for (int64_t j = 0; j < N; ++j) acc[size_t(j)] += av * double(brow[j]);
                }
                for (int64_t j = 0; j < N; ++j) crow[j] = T(acc[size_t(j)]);
            }
        });
        return std::vector<Tensor>{out};
    });
}

std::pair<int64_t, int64_t> rows_cols(const Tensor& x) {
    int64_t cols = x.dim() ? x.shape().back() : 1;
    return {cols ? x.numel() / cols : 0, cols};
}

std::vector<Tensor> k_sum_last(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "sum_last", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like({rows}, x.dtype());
        const T* p = cpu_data<T>(x);
        T* o = cpu_data<T>(out);
        parallel_for(rows, 64, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                double acc = 0;
                for (int64_t c = 0; c < cols; ++c) acc += double(p[r * cols + c]);
                o[r] = T(acc);
            }
        });
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_max_last(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "max_last", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like({rows}, x.dtype());
        const T* p = cpu_data<T>(x);
        T* o = cpu_data<T>(out);
        for (int64_t r = 0; r < rows; ++r) {
            T m = -std::numeric_limits<T>::infinity();
            for (int64_t c = 0; c < cols; ++c) m = std::max(m, p[r * cols + c]);
            o[r] = m;
        }
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_argmax_last(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "argmax_last", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like({rows}, DType::I32);
        const T* p = cpu_data<T>(x);
        int32_t* o = cpu_data<int32_t>(out);
        for (int64_t r = 0; r < rows; ++r) {
            int64_t best = 0;
            for (int64_t c = 1; c < cols; ++c)
                if (p[r * cols + c] > p[r * cols + best]) best = c;
            o[r] = int32_t(best);
        }
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_nonfinite(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    return with_float(x.dtype(), "nonfinite_count", [&](auto tag) {
        using T = decltype(tag);
        const T* p = cpu_data<T>(x);
        double count = 0;
        for (int64_t i = 0; i < x.numel(); ++i) count += std::isfinite(p[i]) ? 0 : 1;
        Tensor out = out_like({1}, DType::F32);
        *cpu_data<float>(out) = float(count);
        return std::vector<Tensor>{out};
    });
}

template <bool LOG> std::vector<Tensor> k_softmax(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& x = in[0];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "softmax", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(x.shape(), x.dtype());
        const T* p = cpu_data<T>(x);
        T* o = cpu_data<T>(out);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                const T* xr = p + r * cols;
                T* yr = o + r * cols;
                T m = -std::numeric_limits<T>::infinity();
                for (int64_t c = 0; c < cols; ++c) m = std::max(m, xr[c]);
                double z = 0;
                for (int64_t c = 0; c < cols; ++c) z += std::exp(double(xr[c] - m));
                double lz = std::log(z);
                for (int64_t c = 0; c < cols; ++c)
                    yr[c] = LOG ? T(double(xr[c] - m) - lz) : T(std::exp(double(xr[c] - m)) / z);
            }
        });
        return std::vector<Tensor>{out};
    });
}

template <bool LOG> std::vector<Tensor> k_softmax_backward(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &y = in[0], &g = in[1];
    auto [rows, cols] = rows_cols(y);
    return with_float(y.dtype(), "softmax_backward", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(y.shape(), y.dtype());
        const T* yp = cpu_data<T>(y);
        const T* gp = cpu_data<T>(g);
        T* o = cpu_data<T>(out);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                double dot = 0;
                for (int64_t c = 0; c < cols; ++c)
                    dot += LOG ? double(gp[r * cols + c]) : double(gp[r * cols + c]) * double(yp[r * cols + c]);
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t i = r * cols + c;
                    o[i] = LOG ? T(double(gp[i]) - std::exp(double(yp[i])) * dot) : T(double(yp[i]) * (double(gp[i]) - dot));
                }
            }
        });
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_layer_norm(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &w = in[1], &b = in[2];
    auto [rows, cols] = rows_cols(x);
    double eps = at.get_float("eps", 1e-5);
    if (w.defined()) BC_CHECK(w.numel() == cols, ShapeMismatch, "layer_norm weight size mismatch");
    if (b.defined()) BC_CHECK(b.numel() == cols, ShapeMismatch, "layer_norm bias size mismatch");
    return with_float(x.dtype(), "layer_norm", [&](auto tag) {
        using T = decltype(tag);
        Tensor y = out_like(x.shape(), x.dtype()), mean = out_like({rows}, x.dtype()), rstd = out_like({rows}, x.dtype());
        const T* xp = cpu_data<T>(x);
        const T* wp = w.defined() ? cpu_data<T>(w) : nullptr;
        const T* bp = b.defined() ? cpu_data<T>(b) : nullptr;
        T *yp = cpu_data<T>(y), *mp = cpu_data<T>(mean), *rp = cpu_data<T>(rstd);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                const T* xr = xp + r * cols;
                double mu = 0, var = 0;
                for (int64_t c = 0; c < cols; ++c) mu += double(xr[c]);
                mu /= double(cols);
                for (int64_t c = 0; c < cols; ++c) var += (double(xr[c]) - mu) * (double(xr[c]) - mu);
                var /= double(cols);
                double rs = 1.0 / std::sqrt(var + eps);
                mp[r] = T(mu);
                rp[r] = T(rs);
                for (int64_t c = 0; c < cols; ++c) {
                    double v = (double(xr[c]) - mu) * rs;
                    if (wp) v *= double(wp[c]);
                    if (bp) v += double(bp[c]);
                    yp[r * cols + c] = T(v);
                }
            }
        });
        return std::vector<Tensor>{y, mean, rstd};
    });
}

std::vector<Tensor> k_layer_norm_backward(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &g = in[0], &x = in[1], &mean = in[2], &rstd = in[3], &w = in[4];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "layer_norm_backward", [&](auto tag) {
        using T = decltype(tag);
        Tensor dx = out_like(x.shape(), x.dtype()), dw = out_like({cols}, x.dtype()), db = out_like({cols}, x.dtype());
        const T *gp = cpu_data<T>(g), *xp = cpu_data<T>(x), *mp = cpu_data<T>(mean), *rp = cpu_data<T>(rstd);
        const T* wp = w.defined() ? cpu_data<T>(w) : nullptr;
        T *dxp = cpu_data<T>(dx), *dwp = cpu_data<T>(dw), *dbp = cpu_data<T>(db);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                double s1 = 0, s2 = 0;
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t i = r * cols + c;
                    double xh = (double(xp[i]) - double(mp[r])) * double(rp[r]);
                    double gh = double(gp[i]) * (wp ? double(wp[c]) : 1.0);
                    s1 += gh;
                    s2 += gh * xh;
                }
                s1 /= double(cols);
                s2 /= double(cols);
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t i = r * cols + c;
                    double xh = (double(xp[i]) - double(mp[r])) * double(rp[r]);
                    double gh = double(gp[i]) * (wp ? double(wp[c]) : 1.0);
                    dxp[i] = T(double(rp[r]) * (gh - s1 - xh * s2));
                }
            }
        });
        parallel_for(cols, 64, [&](int64_t s, int64_t e) {
            for (int64_t c = s; c < e; ++c) {
                double aw = 0, ab = 0;
                for (int64_t r = 0; r < rows; ++r) {
                    int64_t i = r * cols + c;
                    double xh = (double(xp[i]) - double(mp[r])) * double(rp[r]);
                    aw += double(gp[i]) * xh;
                    ab += double(gp[i]);
                }
                dwp[c] = T(aw);
                dbp[c] = T(ab);
            }
        });
        return std::vector<Tensor>{dx, dw, db};
    });
}

std::vector<Tensor> k_rms_norm(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &w = in[1];
    auto [rows, cols] = rows_cols(x);
    double eps = at.get_float("eps", 1e-6);
    return with_float(x.dtype(), "rms_norm", [&](auto tag) {
        using T = decltype(tag);
        Tensor y = out_like(x.shape(), x.dtype()), rstd = out_like({rows}, x.dtype());
        const T* xp = cpu_data<T>(x);
        const T* wp = w.defined() ? cpu_data<T>(w) : nullptr;
        T *yp = cpu_data<T>(y), *rp = cpu_data<T>(rstd);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                double ms = 0;
                for (int64_t c = 0; c < cols; ++c) ms += double(xp[r * cols + c]) * double(xp[r * cols + c]);
                double rs = 1.0 / std::sqrt(ms / double(cols) + eps);
                rp[r] = T(rs);
                for (int64_t c = 0; c < cols; ++c)
                    yp[r * cols + c] = T(double(xp[r * cols + c]) * rs * (wp ? double(wp[c]) : 1.0));
            }
        });
        return std::vector<Tensor>{y, rstd};
    });
}

std::vector<Tensor> k_rms_norm_backward(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &g = in[0], &x = in[1], &rstd = in[2], &w = in[3];
    auto [rows, cols] = rows_cols(x);
    return with_float(x.dtype(), "rms_norm_backward", [&](auto tag) {
        using T = decltype(tag);
        Tensor dx = out_like(x.shape(), x.dtype()), dw = out_like({cols}, x.dtype());
        const T *gp = cpu_data<T>(g), *xp = cpu_data<T>(x), *rp = cpu_data<T>(rstd);
        const T* wp = w.defined() ? cpu_data<T>(w) : nullptr;
        T *dxp = cpu_data<T>(dx), *dwp = cpu_data<T>(dw);
        parallel_for(rows, 16, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                double dot = 0;
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t i = r * cols + c;
                    dot += double(gp[i]) * (wp ? double(wp[c]) : 1.0) * double(xp[i]) * double(rp[r]);
                }
                dot /= double(cols);
                for (int64_t c = 0; c < cols; ++c) {
                    int64_t i = r * cols + c;
                    double xh = double(xp[i]) * double(rp[r]);
                    double gh = double(gp[i]) * (wp ? double(wp[c]) : 1.0);
                    dxp[i] = T(double(rp[r]) * (gh - xh * dot));
                }
            }
        });
        for (int64_t c = 0; c < cols; ++c) {
            double acc = 0;
            for (int64_t r = 0; r < rows; ++r) acc += double(gp[r * cols + c]) * double(xp[r * cols + c]) * double(rp[r]);
            dwp[c] = T(acc);
        }
        return std::vector<Tensor>{dx, dw};
    });
}

std::vector<Tensor> k_embedding(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &w = in[0], &idx = in[1];
    BC_CHECK(w.dim() == 2, ShapeMismatch, "embedding weight must be [num_embeddings, dim]");
    BC_CHECK(idx.dtype() == DType::I32, DTypeMismatch, "embedding indices must be int32");
    int64_t V = w.shape()[0], D = w.shape()[1], n = idx.numel();
    Shape out_shape = idx.shape();
    out_shape.push_back(D);
    const int32_t* ip = cpu_data<int32_t>(idx);
    for (int64_t i = 0; i < n; ++i)
        BC_CHECK(ip[i] >= 0 && ip[i] < V, InvalidArgument,
                 "embedding index " + std::to_string(ip[i]) + " out of range [0, " + std::to_string(V) + ")");
    Tensor out = out_like(out_shape, w.dtype());
    size_t row = size_t(D) * dtype_size(w.dtype());
    const char* wp = static_cast<const char*>(cpu_ptr(w));
    char* op = static_cast<char*>(cpu_ptr(out));
    for (int64_t i = 0; i < n; ++i) std::memcpy(op + size_t(i) * row, wp + size_t(ip[i]) * row, row);
    return {out};
}

std::vector<Tensor> k_embedding_backward(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &g = in[0], &idx = in[1];
    int64_t V = at.get_int("num_weights");
    int64_t D = g.shape().back(), n = idx.numel();
    return with_float(g.dtype(), "embedding_backward", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = zeros({V, D}, TensorOptions(kernel_device()).with_dtype(g.dtype()));
        const T* gp = cpu_data<T>(g);
        const int32_t* ip = cpu_data<int32_t>(idx);
        T* o = cpu_data<T>(out);
        for (int64_t i = 0; i < n; ++i) {
            BC_CHECK(ip[i] >= 0 && ip[i] < V, InvalidArgument, "embedding_backward index out of range");
            T* row = o + int64_t(ip[i]) * D;
            for (int64_t d = 0; d < D; ++d) row[d] += gp[i * D + d];
        }
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_cross_entropy(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &t = in[1];
    BC_CHECK(x.dim() == 2 && t.dim() == 1 && t.shape()[0] == x.shape()[0], ShapeMismatch,
             "cross_entropy_rows expects logits [N,C] and targets [N]");
    int64_t N = x.shape()[0], C = x.shape()[1];
    int64_t ignore = at.get_int("ignore_index", -100);
    return with_float(x.dtype(), "cross_entropy", [&](auto tag) {
        using T = decltype(tag);
        Tensor loss = out_like({N}, x.dtype()), valid = out_like({N}, x.dtype());
        const T* xp = cpu_data<T>(x);
        const int32_t* tp = cpu_data<int32_t>(t);
        T *lp = cpu_data<T>(loss), *vp = cpu_data<T>(valid);
        for (int64_t r = 0; r < N; ++r) {
            int64_t target = tp[r];
            if (target == ignore) { lp[r] = 0; vp[r] = 0; continue; }
            BC_CHECK(target >= 0 && target < C, InvalidArgument,
                     "cross_entropy target " + std::to_string(target) + " out of range [0, " + std::to_string(C) + ")");
            const T* row = xp + r * C;
            double m = -std::numeric_limits<double>::infinity();
            for (int64_t c = 0; c < C; ++c) m = std::max(m, double(row[c]));
            double z = 0;
            for (int64_t c = 0; c < C; ++c) z += std::exp(double(row[c]) - m);
            lp[r] = T(std::log(z) + m - double(row[target]));
            vp[r] = 1;
        }
        return std::vector<Tensor>{loss, valid};
    });
}

std::vector<Tensor> k_cross_entropy_backward(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &x = in[0], &t = in[1], &g = in[2];
    int64_t N = x.shape()[0], C = x.shape()[1];
    int64_t ignore = at.get_int("ignore_index", -100);
    return with_float(x.dtype(), "cross_entropy_backward", [&](auto tag) {
        using T = decltype(tag);
        Tensor out = out_like(x.shape(), x.dtype());
        const T *xp = cpu_data<T>(x), *gp = cpu_data<T>(g);
        const int32_t* tp = cpu_data<int32_t>(t);
        T* o = cpu_data<T>(out);
        parallel_for(N, 8, [&](int64_t s, int64_t e) {
            for (int64_t r = s; r < e; ++r) {
                T* orow = o + r * C;
                if (tp[r] == ignore) { std::fill(orow, orow + C, T(0)); continue; }
                const T* row = xp + r * C;
                double m = -std::numeric_limits<double>::infinity();
                for (int64_t c = 0; c < C; ++c) m = std::max(m, double(row[c]));
                double z = 0;
                for (int64_t c = 0; c < C; ++c) z += std::exp(double(row[c]) - m);
                for (int64_t c = 0; c < C; ++c)
                    orow[c] = T(double(gp[r]) * (std::exp(double(row[c]) - m) / z - (c == tp[r] ? 1.0 : 0.0)));
            }
        });
        return std::vector<Tensor>{out};
    });
}

std::vector<Tensor> k_adamw(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &p = in[0], &g = in[1], &m = in[2], &v = in[3];
    double lr = at.get_float("lr"), b1 = at.get_float("beta1"), b2 = at.get_float("beta2");
    double eps = at.get_float("eps"), wd = at.get_float("weight_decay");
    double bc1 = at.get_float("bc1"), bc2 = at.get_float("bc2");
    with_float(p.dtype(), "adamw_", [&](auto tag) {
        using T = decltype(tag);
        T *pp = cpu_data<T>(p), *mp = cpu_data<T>(m), *vp = cpu_data<T>(v);
        const T* gp = cpu_data<T>(g);
        parallel_for(p.numel(), 1 << 14, [&](int64_t s, int64_t e) {
            for (int64_t i = s; i < e; ++i) {
                double gi = double(gp[i]);
                double pi = double(pp[i]) * (1.0 - lr * wd);
                double mi = b1 * double(mp[i]) + (1 - b1) * gi;
                double vi = b2 * double(vp[i]) + (1 - b2) * gi * gi;
                pi -= lr * (mi / bc1) / (std::sqrt(vi / bc2) + eps);
                pp[i] = T(pi);
                mp[i] = T(mi);
                vp[i] = T(vi);
            }
        });
        return 0;
    });
    return {};
}

std::vector<Tensor> k_sgd(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &p = in[0], &g = in[1], &buf = in[2];
    double lr = at.get_float("lr"), mom = at.get_float("momentum", 0), damp = at.get_float("dampening", 0);
    double wd = at.get_float("weight_decay", 0);
    bool nesterov = at.get_int("nesterov", 0) != 0, first = at.get_int("first", 0) != 0;
    BC_CHECK(mom == 0 || buf.defined(), InvalidArgument, "sgd_ with momentum needs a momentum buffer");
    with_float(p.dtype(), "sgd_", [&](auto tag) {
        using T = decltype(tag);
        T* pp = cpu_data<T>(p);
        const T* gp = cpu_data<T>(g);
        T* bp = buf.defined() ? cpu_data<T>(buf) : nullptr;
        for (int64_t i = 0; i < p.numel(); ++i) {
            double d = double(gp[i]) + wd * double(pp[i]);
            if (mom != 0) {
                double b = first ? d : mom * double(bp[i]) + (1 - damp) * d;
                bp[i] = T(b);
                d = nesterov ? d + mom * b : b;
            }
            pp[i] = T(double(pp[i]) - lr * d);
        }
        return 0;
    });
    return {};
}

std::vector<Tensor> k_clip_scale(const std::vector<Tensor>& in, const Attrs& at) {
    const Tensor &t = in[0], &total = in[1];
    double max_norm = at.get_float("max_norm");
    double norm = std::sqrt(total.to_vector<double>()[0]);
    double f = std::min(1.0, max_norm / (norm + 1e-6));
    with_float(t.dtype(), "clip_scale_", [&](auto tag) {
        using T = decltype(tag);
        T* p = cpu_data<T>(t);
        for (int64_t i = 0; i < t.numel(); ++i) p[i] = T(double(p[i]) * f);
        return 0;
    });
    return {};
}

std::vector<Tensor> k_quantize_int8(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor& w = in[0];
    BC_CHECK(w.dim() == 2, ShapeMismatch, "quantize_int8_rows expects [N,K]");
    int64_t N = w.shape()[0], K = w.shape()[1];
    return with_float(w.dtype(), "quantize_int8_rows", [&](auto tag) {
        using T = decltype(tag);
        Tensor q = out_like({N, K}, DType::I8), scale = out_like({N}, DType::F32);
        const T* wp = cpu_data<T>(w);
        int8_t* qp = cpu_data<int8_t>(q);
        float* sp = cpu_data<float>(scale);
        for (int64_t n = 0; n < N; ++n) {
            double mx = 0;
            for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::abs(double(wp[n * K + k])));
            double s = mx > 0 ? mx / 127.0 : 1.0;
            sp[n] = float(s);
            for (int64_t k = 0; k < K; ++k) {
                double qv = std::nearbyint(double(wp[n * K + k]) / double(float(s)));
                qp[n * K + k] = int8_t(std::clamp(qv, -127.0, 127.0));
            }
        }
        return std::vector<Tensor>{q, scale};
    });
}

std::vector<Tensor> k_linear_int8(const std::vector<Tensor>& in, const Attrs&) {
    const Tensor &x = in[0], &q = in[1], &scale = in[2], &bias = in[3];
    BC_CHECK(x.dtype() == DType::F32 && q.dtype() == DType::I8 && scale.dtype() == DType::F32, DTypeMismatch,
             "linear_int8 expects f32 input, int8 weight and f32 scale");
    BC_CHECK(x.dim() == 2 && q.dim() == 2 && x.shape()[1] == q.shape()[1], ShapeMismatch, "linear_int8 shape mismatch");
    int64_t M = x.shape()[0], K = x.shape()[1], N = q.shape()[0];
    Tensor out = out_like({M, N}, DType::F32);
    const float* xp = cpu_data<float>(x);
    const int8_t* qp = cpu_data<int8_t>(q);
    const float* sp = cpu_data<float>(scale);
    const float* bp = bias.defined() ? cpu_data<float>(bias) : nullptr;
    float* o = cpu_data<float>(out);
    parallel_for(M, 1, [&](int64_t s, int64_t e) {
        for (int64_t i = s; i < e; ++i)
            for (int64_t n = 0; n < N; ++n) {
                float acc = 0;
                const int8_t* row = qp + n * K;
                const float* xr = xp + i * K;
                for (int64_t k = 0; k < K; ++k) acc += xr[k] * float(row[k]);
                o[i * N + n] = acc * sp[n] + (bp ? bp[n] : 0.f);
            }
    });
    return {out};
}

}  // namespace

void register_cpu_kernels() {
    auto& R = raw_registry();
    auto K = [&](const char* op, KernelFn fn) { R.set_kernel(op, DeviceKind::CPU, std::move(fn)); };
    K("contiguous", k_contiguous);
    K("cast", k_cast);
    K("copy_", k_copy_);
    K("fill_", k_fill_);
    K("add_", k_add_);
    K("scale_", k_scale_);
    K("unary", k_unary);
    K("binary", k_binary);
    K("matmul", k_matmul);
    K("sum_last", k_sum_last);
    K("max_last", k_max_last);
    K("argmax_last", k_argmax_last);
    K("nonfinite_count", k_nonfinite);
    K("softmax_last", k_softmax<false>);
    K("log_softmax_last", k_softmax<true>);
    K("softmax_backward", k_softmax_backward<false>);
    K("log_softmax_backward", k_softmax_backward<true>);
    K("layer_norm", k_layer_norm);
    K("layer_norm_backward", k_layer_norm_backward);
    K("rms_norm", k_rms_norm);
    K("rms_norm_backward", k_rms_norm_backward);
    K("embedding", k_embedding);
    K("embedding_backward", k_embedding_backward);
    K("cross_entropy_rows", k_cross_entropy);
    K("cross_entropy_backward", k_cross_entropy_backward);
    K("adamw_", k_adamw);
    K("sgd_", k_sgd);
    K("clip_scale_", k_clip_scale);
    K("quantize_int8_rows", k_quantize_int8);
    K("linear_int8", k_linear_int8);
}

}  // namespace detail
}  // namespace bc
