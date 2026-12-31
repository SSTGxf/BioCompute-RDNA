// Operation schemas, backward formulas, view kernels and the functional API.
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>

namespace bc {
namespace detail {

StridedIndexer::StridedIndexer(const Shape& s, const std::vector<const Tensor*>& operands) : shape(s) {
    for (const Tensor* t : operands) {
        strides.push_back(broadcast_strides(*t, s));
        offsets.push_back(t->offset());
    }
}

void StridedIndexer::offsets_at(int64_t i, int64_t* offs) const {
    for (size_t k = 0; k < strides.size(); ++k) offs[k] = offsets[k];
    for (size_t d = shape.size(); d-- > 0;) {
        int64_t n = shape[d];
        int64_t idx = n ? i % n : 0;
        i = n ? i / n : 0;
        for (size_t k = 0; k < strides.size(); ++k) offs[k] += idx * strides[k][d];
    }
}

Shape broadcast_strides(const Tensor& t, const Shape& shape) {
    const Shape& ts = t.shape();
    BC_CHECK(ts.size() <= shape.size(), ShapeMismatch, "cannot broadcast " + shape_str(ts) + " to " + shape_str(shape));
    Shape out(shape.size(), 0);
    size_t lead = shape.size() - ts.size();
    for (size_t i = 0; i < ts.size(); ++i) {
        BC_CHECK(ts[i] == shape[lead + i] || ts[i] == 1, ShapeMismatch,
                 "cannot broadcast " + shape_str(ts) + " to " + shape_str(shape));
        out[lead + i] = ts[i] == 1 && shape[lead + i] != 1 ? 0 : t.strides()[i];
    }
    return out;
}

bool batch_collapsible(const Tensor& t, int64_t* batch_stride) {
    int64_t r = t.dim();
    std::vector<int64_t> dims;
    for (int64_t d = 0; d < r - 2; ++d)
        if (t.shape()[size_t(d)] != 1) dims.push_back(d);
    if (dims.empty()) {
        *batch_stride = 0;
        return true;
    }
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        auto a = size_t(dims[i]), b = size_t(dims[i + 1]);
        if (t.strides()[a] != t.strides()[b] * t.shape()[b]) return false;
    }
    *batch_stride = t.strides()[size_t(dims.back())];
    return true;
}

namespace {

Tensor G(const GradContext& c, size_t i) { return i < c.grad_outputs.size() ? c.grad_outputs[i] : Tensor(); }

Tensor view_of(const Tensor& x, Shape shape, Shape strides, int64_t offset) {
    return make_tensor(x.storage(), std::move(shape), std::move(strides), offset, x.dtype());
}

Tensor unary(const Tensor& x, const std::string& fn, double a = 0, double b = 0) {
    Attrs at;
    at.s("fn", fn);
    if (a != 0) at.f("a", a);
    if (b != 0) at.f("b", b);
    return call1("unary", {x}, at);
}

int float_rank(DType t) { return t == DType::F16 ? 1 : t == DType::F32 ? 2 : t == DType::F64 ? 3 : 0; }

Tensor binary(const Tensor& x0, const Tensor& y0, const std::string& fn, double a = 0, double b = 0) {
    // Type promotion between floating dtypes (f16 < f32 < f64).
    Tensor x = x0, y = y0;
    if (x.dtype() != y.dtype() && float_rank(x.dtype()) && float_rank(y.dtype())) {
        if (float_rank(x.dtype()) < float_rank(y.dtype())) x = x.to(y.dtype());
        else y = y.to(x.dtype());
    }
    Attrs at;
    at.s("fn", fn);
    if (a != 0) at.f("a", a);
    if (b != 0) at.f("b", b);
    return call1("binary", {x, y}, at);
}

void define_views() {
    auto& R = raw_registry();
    {
        OpSchema s;
        s.name = "view";
        s.doc = "Reinterpret a contiguous tensor with a new shape (no copy).";
        s.num_inputs = 1;
        s.save_inputs = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            const Tensor& x = in[0];
            Shape shape = a.get_ints("shape");
            int64_t known = 1;
            int infer = -1;
            for (size_t i = 0; i < shape.size(); ++i) {
                if (shape[i] == -1) infer = int(i);
                else known *= shape[i];
            }
            if (infer >= 0) shape[size_t(infer)] = known ? x.numel() / known : 0;
            BC_CHECK(numel(shape) == x.numel(), ShapeMismatch,
                     "view: cannot view " + shape_str(x.shape()) + " as " + shape_str(shape));
            BC_CHECK(x.is_contiguous(), InvalidArgument, "view requires a contiguous tensor; use reshape()");
            return std::vector<Tensor>{view_of(x, shape, contiguous_strides(shape), x.offset())};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "permute";
        s.doc = "Reorder dimensions (strided view).";
        s.num_inputs = 1;
        s.save_inputs = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            const Tensor& x = in[0];
            auto dims = a.get_ints("dims");
            BC_CHECK(int64_t(dims.size()) == x.dim(), InvalidArgument, "permute needs one entry per dimension");
            Shape shape, strides;
            std::vector<bool> used(dims.size(), false);
            for (auto d : dims) {
                d = normalize_dim(d, x.dim());
                BC_CHECK(!used[size_t(d)], InvalidArgument, "permute dimensions must be unique");
                used[size_t(d)] = true;
                shape.push_back(x.shape()[size_t(d)]);
                strides.push_back(x.strides()[size_t(d)]);
            }
            return std::vector<Tensor>{view_of(x, shape, strides, x.offset())};
        };
        s.backward = [](const GradContext& c) {
            auto dims = c.attrs.get_ints("dims");
            std::vector<int64_t> inv(dims.size());
            for (size_t i = 0; i < dims.size(); ++i) inv[size_t(normalize_dim(dims[i], int64_t(dims.size())))] = int64_t(i);
            return std::vector<Tensor>{G(c, 0).permute(inv)};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "slice";
        s.doc = "Strided slice along one dimension (view). Negative bounds count from the end.";
        s.num_inputs = 1;
        s.save_inputs = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            const Tensor& x = in[0];
            int64_t d = normalize_dim(a.get_int("dim"), x.dim());
            int64_t n = x.shape()[size_t(d)];
            int64_t start = a.get_int("start"), end = a.get_int("end"), step = a.get_int("step", 1);
            BC_CHECK(step > 0, InvalidArgument, "slice step must be positive");
            if (start < 0) start += n;
            if (end < 0) end += n;
            start = std::clamp<int64_t>(start, 0, n);
            end = std::clamp<int64_t>(end, start, n);
            Shape shape = x.shape(), strides = x.strides();
            shape[size_t(d)] = (end - start + step - 1) / step;
            strides[size_t(d)] *= step;
            return std::vector<Tensor>{view_of(x, shape, strides, x.offset() + start * x.strides()[size_t(d)])};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "expand";
        s.doc = "Broadcast size-1 dimensions to a larger shape (stride-0 view).";
        s.num_inputs = 1;
        s.save_inputs = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            const Tensor& x = in[0];
            Shape shape = a.get_ints("shape");
            size_t lead = shape.size() - std::min(shape.size(), x.shape().size());
            for (size_t i = 0; i < shape.size(); ++i)
                if (shape[i] == -1) {
                    BC_CHECK(i >= lead, InvalidArgument, "expand: -1 not allowed for new leading dimensions");
                    shape[i] = x.shape()[i - lead];
                }
            Shape strides = broadcast_strides(x, shape);
            return std::vector<Tensor>{view_of(x, shape, strides, x.offset())};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "to_device";
        s.doc = "Copy a tensor to another device (differentiable).";
        s.num_inputs = 1;
        s.float_compute = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            return std::vector<Tensor>{transfer(in[0], Device::parse(a.get_string("device")))};
        };
        s.backward = [](const GradContext& c) { return std::vector<Tensor>{G(c, 0).to(c.inputs[0].device())}; };
        R.define(s);
    }
}

void define_data_ops() {
    auto& R = raw_registry();
    {
        OpSchema s;
        s.name = "contiguous";
        s.doc = "Materialize a dense row-major copy (force=1 always copies).";
        s.num_inputs = 1;
        s.float_compute = false;
        s.save_inputs = false;
        s.backward = [](const GradContext& c) { return std::vector<Tensor>{G(c, 0)}; };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "cast";
        s.doc = "Convert element type (attr dtype: 0=f32,1=f16,2=f64,3=i32,4=i8).";
        s.num_inputs = 1;
        s.float_compute = false;
        s.save_inputs = false;
        s.backward = [](const GradContext& c) { return std::vector<Tensor>{G(c, 0)}; };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "copy_";
        s.doc = "In-place: dst[...] = broadcast(src). Same dtype required.";
        s.num_inputs = 2;
        s.num_outputs = 0;
        s.float_compute = false;
        s.mutated_inputs = {0};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "fill_";
        s.doc = "In-place: fill with a scalar value.";
        s.num_inputs = 1;
        s.num_outputs = 0;
        s.float_compute = false;
        s.mutated_inputs = {0};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "add_";
        s.doc = "In-place: dst += alpha * broadcast(src).";
        s.num_inputs = 2;
        s.num_outputs = 0;
        s.mutated_inputs = {0};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "scale_";
        s.doc = "In-place: dst *= factor.";
        s.num_inputs = 1;
        s.num_outputs = 0;
        s.mutated_inputs = {0};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "slice_backward";
        s.doc = "Scatter a slice gradient into zeros of the input shape.";
        s.num_inputs = 1;
        s.composite = true;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            const Tensor& g = in[0];
            Tensor out = zeros(a.get_ints("input_shape"), TensorOptions(g.device()).with_dtype(g.dtype()));
            Tensor view = out.slice(a.get_int("dim"), a.get_int("start"), a.get_int("end"), a.get_int("step", 1));
            copy_(view, g);
            return std::vector<Tensor>{out};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "cat";
        s.doc = "Concatenate tensors along a dimension.";
        s.num_inputs = -1;
        s.save_inputs = false;
        s.float_compute = false;
        s.generic = [](const std::vector<Tensor>& in, const Attrs& a) {
            BC_CHECK(!in.empty(), InvalidArgument, "cat needs at least one tensor");
            int64_t d = normalize_dim(a.get_int("dim"), in[0].dim());
            Shape shape = in[0].shape();
            int64_t total = 0;
            for (const auto& t : in) {
                BC_CHECK(t.defined() && t.dim() == in[0].dim() && t.dtype() == in[0].dtype(), ShapeMismatch,
                         "cat: tensors must share rank and dtype");
                for (int64_t i = 0; i < t.dim(); ++i)
                    BC_CHECK(i == d || t.shape()[size_t(i)] == shape[size_t(i)], ShapeMismatch,
                             "cat: shapes differ outside the concatenation dimension");
                total += t.shape()[size_t(d)];
            }
            shape[size_t(d)] = total;
            Tensor out = empty(shape, TensorOptions(in[0].device()).with_dtype(in[0].dtype()));
            int64_t pos = 0;
            NoGradGuard ng;
            for (const auto& t : in) {
                int64_t n = t.shape()[size_t(d)];
                if (n) copy_(out.slice(d, pos, pos + n), t);
                pos += n;
            }
            return std::vector<Tensor>{out};
        };
        R.define(s);
    }
}

void define_math_ops() {
    auto& R = raw_registry();
    {
        OpSchema s;
        s.name = "unary";
        s.doc = "Elementwise unary function (attr fn): identity neg exp log sqrt rsqrt tanh sigmoid relu gelu "
                "gelu_tanh silu abs square add_scalar mul_scalar pow_scalar clamp dropout.";
        s.num_inputs = 1;
        s.save_inputs = true;
        s.save_outputs = true;
        s.backward = [](const GradContext& c) {
            const Tensor& x = c.inputs[0];
            const Tensor& y = c.outputs[0];
            Tensor g = G(c, 0);
            std::string fn = c.attrs.get_string("fn");
            double a = c.attrs.get_float("a", 0), b = c.attrs.get_float("b", 0);
            Tensor r;
            if (fn == "identity") r = g;
            else if (fn == "neg") r = neg(g);
            else if (fn == "exp") r = mul(g, y);
            else if (fn == "log") r = div(g, x);
            else if (fn == "sqrt") r = div(mul_scalar(g, 0.5), y);
            else if (fn == "rsqrt") r = mul(mul_scalar(g, -0.5), mul(y, mul(y, y)));
            else if (fn == "tanh") r = binary(g, y, "tanh_grad");
            else if (fn == "sigmoid") r = binary(g, y, "sigmoid_grad");
            else if (fn == "relu") r = binary(g, x, "relu_grad");
            else if (fn == "gelu") r = binary(g, x, "gelu_grad");
            else if (fn == "gelu_tanh") r = binary(g, x, "gelu_tanh_grad");
            else if (fn == "silu") r = binary(g, x, "silu_grad");
            else if (fn == "abs") r = binary(g, x, "abs_grad");
            else if (fn == "square") r = mul(g, mul_scalar(x, 2.0));
            else if (fn == "add_scalar") r = g;
            else if (fn == "mul_scalar") r = mul_scalar(g, a);
            else if (fn == "pow_scalar") r = mul(mul_scalar(g, a), pow_scalar(x, a - 1));
            else if (fn == "clamp") r = binary(g, x, "clamp_grad", a, b);
            else if (fn == "dropout") r = call1("unary", {g}, c.attrs);
            else fail(ErrorCode::Unsupported, "no gradient for unary fn " + fn);
            return std::vector<Tensor>{r};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "binary";
        s.doc = "Broadcasting elementwise binary function (attr fn): add sub mul div maximum minimum and "
                "gradient helpers.";
        s.num_inputs = 2;
        s.backward = [](const GradContext& c) {
            const Tensor& a = c.inputs[0];
            const Tensor& b = c.inputs[1];
            Tensor g = G(c, 0);
            std::string fn = c.attrs.get_string("fn");
            Shape sa = a.shape(), sb = b.shape();
            Tensor ga, gb;
            if (fn == "add") { ga = g; gb = g; }
            else if (fn == "sub") { ga = g; gb = neg(g); }
            else if (fn == "mul") {
                if (c.needs_input_grad[0]) ga = mul(g, b);
                if (c.needs_input_grad[1]) gb = mul(g, a);
            } else if (fn == "div") {
                if (c.needs_input_grad[0]) ga = div(g, b);
                if (c.needs_input_grad[1]) gb = neg(div(mul(g, a), mul(b, b)));
            } else if (fn == "maximum") {
                ga = mul(g, binary(a, b, "mask_ge"));
                gb = mul(g, binary(a, b, "mask_lt"));
            } else if (fn == "minimum") {
                ga = mul(g, binary(b, a, "mask_ge"));
                gb = mul(g, binary(b, a, "mask_lt"));
            } else {
                fail(ErrorCode::Unsupported, "binary fn '" + fn + "' is a non-differentiable helper");
            }
            return std::vector<Tensor>{ga.defined() && c.needs_input_grad[0] ? sum_to(ga, sa) : Tensor(),
                                       gb.defined() && c.needs_input_grad[1] ? sum_to(gb, sb) : Tensor()};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "matmul";
        s.doc = "Batched matrix product of [...,M,K] x [...,K,N] with equal batch shapes (strided inputs allowed).";
        s.num_inputs = 2;
        s.backward = [](const GradContext& c) {
            Tensor g = G(c, 0);
            Tensor ga, gb;
            if (c.needs_input_grad[0]) ga = call1("matmul", {g, c.inputs[1].transpose(-2, -1)});
            if (c.needs_input_grad[1]) gb = call1("matmul", {c.inputs[0].transpose(-2, -1), g});
            return std::vector<Tensor>{ga, gb};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "sum_last";
        s.doc = "Row sums of a [rows, cols] tensor.";
        s.num_inputs = 1;
        s.requires_contiguous = true;
        s.save_inputs = false;
        R.define(s);
    }
    for (const char* name : {"max_last", "argmax_last", "nonfinite_count"}) {
        OpSchema s;
        s.name = name;
        s.doc = std::string(name) + " (no gradient).";
        s.num_inputs = 1;
        s.requires_contiguous = true;
        s.differentiable_outputs = 0;
        R.define(s);
    }
    for (const char* name : {"softmax_last", "log_softmax_last"}) {
        OpSchema s;
        s.name = name;
        s.doc = "Softmax over the last dimension.";
        s.num_inputs = 1;
        s.requires_contiguous = true;
        s.save_inputs = false;
        s.save_outputs = true;
        std::string back = std::string(name) == "softmax_last" ? "softmax_backward" : "log_softmax_backward";
        s.backward = [back](const GradContext& c) {
            return std::vector<Tensor>{call1(back, {c.outputs[0], G(c, 0)})};
        };
        R.define(s);
    }
    for (const char* name : {"softmax_backward", "log_softmax_backward", "layer_norm_backward", "rms_norm_backward",
                             "embedding_backward", "cross_entropy_backward"}) {
        OpSchema s;
        s.name = name;
        s.doc = "Gradient kernel.";
        s.requires_contiguous = true;
        s.num_outputs = std::string(name) == "layer_norm_backward" ? 3 : std::string(name) == "rms_norm_backward" ? 2 : 1;
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "layer_norm";
        s.doc = "Layer normalization over the last dimension; outputs (y, mean, rstd).";
        s.num_inputs = 3;
        s.num_outputs = 3;
        s.requires_contiguous = true;
        s.save_outputs = true;
        s.backward = [](const GradContext& c) {
            auto r = call("layer_norm_backward",
                          {G(c, 0).contiguous(), c.inputs[0], c.outputs[1], c.outputs[2], c.inputs[1]},
                          Attrs().i("has_bias", c.inputs[2].defined()));
            return std::vector<Tensor>{r[0], c.inputs[1].defined() ? r[1] : Tensor(),
                                       c.inputs[2].defined() ? r[2] : Tensor()};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "rms_norm";
        s.doc = "RMS normalization over the last dimension; outputs (y, rstd).";
        s.num_inputs = 2;
        s.num_outputs = 2;
        s.requires_contiguous = true;
        s.save_outputs = true;
        s.backward = [](const GradContext& c) {
            auto r = call("rms_norm_backward", {G(c, 0).contiguous(), c.inputs[0], c.outputs[1], c.inputs[1]});
            return std::vector<Tensor>{r[0], c.inputs[1].defined() ? r[1] : Tensor()};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "embedding";
        s.doc = "Gather rows of weight [V,D] by int32 indices.";
        s.num_inputs = 2;
        s.requires_contiguous = true;
        s.backward = [](const GradContext& c) {
            const Tensor& w = c.inputs[0];
            Tensor gw = call1("embedding_backward", {G(c, 0).contiguous(), c.inputs[1]},
                              Attrs().i("num_weights", w.shape()[0]));
            return std::vector<Tensor>{gw, Tensor()};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "cross_entropy_rows";
        s.doc = "Per-row cross entropy of logits [N,C] with int32 targets; outputs (loss, valid).";
        s.num_inputs = 2;
        s.num_outputs = 2;
        s.requires_contiguous = true;
        s.backward = [](const GradContext& c) {
            return std::vector<Tensor>{call1("cross_entropy_backward", {c.inputs[0], c.inputs[1], G(c, 0).contiguous()},
                                             c.attrs),
                                       Tensor()};
        };
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "adamw_";
        s.doc = "Fused in-place AdamW update of (param, grad, exp_avg, exp_avg_sq).";
        s.num_inputs = 4;
        s.num_outputs = 0;
        s.requires_contiguous = true;
        s.mutated_inputs = {0, 2, 3};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "sgd_";
        s.doc = "Fused in-place SGD update of (param, grad, momentum_buffer).";
        s.num_inputs = 3;
        s.num_outputs = 0;
        s.requires_contiguous = true;
        s.mutated_inputs = {0, 2};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "clip_scale_";
        s.doc = "In-place gradient clipping scale computed on device from a total squared norm.";
        s.num_inputs = 2;
        s.num_outputs = 0;
        s.requires_contiguous = true;
        s.mutated_inputs = {0};
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "quantize_int8_rows";
        s.doc = "Symmetric per-row INT8 quantization of a [N,K] weight; outputs (int8 weight, f32 scale).";
        s.num_inputs = 1;
        s.num_outputs = 2;
        s.requires_contiguous = true;
        s.differentiable_outputs = 0;
        R.define(s);
    }
    {
        OpSchema s;
        s.name = "linear_int8";
        s.doc = "y = x [M,K] @ dequant(wq [N,K] int8, scale [N])^T + bias (inference only).";
        s.num_inputs = 4;
        s.requires_contiguous = true;
        R.define(s);
    }
}

}  // namespace

// Backward formulas that need input shapes are attached here; saved input
// aliases share storage, so they carry shape metadata without copying data.
void register_core_ops() {
    define_views();
    define_data_ops();
    define_math_ops();
    // slice: record input shape in attrs by routing through a generic wrapper.
    auto& R = raw_registry();
    OpSchema slice = R.find("slice");
    slice.save_inputs = true;
    slice.backward = [](const GradContext& c) {
        Attrs a = c.attrs;
        a.ints("input_shape", c.inputs[0].shape());
        return std::vector<Tensor>{call1("slice_backward", {G(c, 0)}, a)};
    };
    R.define(slice);
    OpSchema view = R.find("view");
    view.save_inputs = true;
    view.backward = [](const GradContext& c) { return std::vector<Tensor>{G(c, 0).reshape(c.inputs[0].shape())}; };
    R.define(view);
    OpSchema expand = R.find("expand");
    expand.save_inputs = true;
    expand.backward = [](const GradContext& c) { return std::vector<Tensor>{sum_to(G(c, 0), c.inputs[0].shape())}; };
    R.define(expand);
    OpSchema sl = R.find("sum_last");
    sl.save_inputs = true;
    sl.backward = [](const GradContext& c) {
        const Tensor& x = c.inputs[0];
        Tensor g = G(c, 0).reshape({x.shape()[0], 1});
        return std::vector<Tensor>{g.expand(x.shape())};
    };
    R.define(sl);
    OpSchema cat = R.find("cat");
    cat.save_inputs = true;
    cat.backward = [](const GradContext& c) {
        int64_t d = normalize_dim(c.attrs.get_int("dim"), c.inputs[0].dim());
        std::vector<Tensor> out;
        int64_t pos = 0;
        for (const auto& t : c.inputs) {
            int64_t n = t.shape()[size_t(d)];
            out.push_back(G(c, 0).slice(d, pos, pos + n));
            pos += n;
        }
        return out;
    };
    R.define(cat);
}

void ensure_ops_registered() {
    static std::once_flag once;
    std::call_once(once, [] {
        register_core_ops();
        register_cpu_kernels();
        register_vulkan_kernels();
    });
}

}  // namespace detail

// ---- functional API ------------------------------------------------------------
using detail::binary;
using detail::unary;

Tensor add(const Tensor& a, const Tensor& b) { return binary(a, b, "add"); }
Tensor sub(const Tensor& a, const Tensor& b) { return binary(a, b, "sub"); }
Tensor mul(const Tensor& a, const Tensor& b) { return binary(a, b, "mul"); }
Tensor div(const Tensor& a, const Tensor& b) { return binary(a, b, "div"); }
Tensor add_scalar(const Tensor& a, double v) { return v == 0 ? a : unary(a, "add_scalar", v); }
Tensor mul_scalar(const Tensor& a, double v) { return unary(a, "mul_scalar", v); }
Tensor pow_scalar(const Tensor& a, double p) { return unary(a, "pow_scalar", p); }
Tensor clamp(const Tensor& a, double lo, double hi) { return unary(a, "clamp", lo, hi); }
Tensor neg(const Tensor& a) { return unary(a, "neg"); }
Tensor exp(const Tensor& a) { return unary(a, "exp"); }
Tensor log(const Tensor& a) { return unary(a, "log"); }
Tensor sqrt(const Tensor& a) { return unary(a, "sqrt"); }
Tensor rsqrt(const Tensor& a) { return unary(a, "rsqrt"); }
Tensor tanh(const Tensor& a) { return unary(a, "tanh"); }
Tensor sigmoid(const Tensor& a) { return unary(a, "sigmoid"); }
Tensor abs(const Tensor& a) { return unary(a, "abs"); }
Tensor square(const Tensor& a) { return unary(a, "square"); }
Tensor relu(const Tensor& a) { return unary(a, "relu"); }
Tensor gelu(const Tensor& a, bool tanh_approx) { return unary(a, tanh_approx ? "gelu_tanh" : "gelu"); }
Tensor silu(const Tensor& a) { return unary(a, "silu"); }

Tensor matmul(const Tensor& a0, const Tensor& b0) {
    BC_CHECK(a0.dim() >= 1 && b0.dim() >= 1, InvalidArgument, "matmul needs tensors of rank >= 1");
    Tensor a = a0.dim() == 1 ? a0.unsqueeze(0) : a0;
    Tensor b = b0.dim() == 1 ? b0.unsqueeze(-1) : b0;
    int64_t M = a.shape()[size_t(a.dim() - 2)], K = a.shape()[size_t(a.dim() - 1)];
    int64_t K2 = b.shape()[size_t(b.dim() - 2)], N = b.shape()[size_t(b.dim() - 1)];
    BC_CHECK(K == K2, ShapeMismatch, "matmul: inner dimensions differ: " + shape_str(a0.shape()) + " @ " + shape_str(b0.shape()));
    Shape ba(a.shape().begin(), a.shape().end() - 2), bb(b.shape().begin(), b.shape().end() - 2);
    Shape batch = broadcast_shapes(ba, bb);
    Shape sa = batch, sb = batch;
    sa.push_back(M); sa.push_back(K);
    sb.push_back(K); sb.push_back(N);
    if (a.shape() != sa) a = a.expand(sa);
    if (b.shape() != sb) b = b.expand(sb);
    Tensor y = call1("matmul", {a, b});
    if (a0.dim() == 1) y = y.squeeze(-2);
    if (b0.dim() == 1) y = y.squeeze(-1);
    return y;
}

Tensor linear(const Tensor& x, const Tensor& w, const Tensor& b) {
    BC_CHECK(w.dim() == 2, ShapeMismatch, "linear weight must be [out_features, in_features]");
    int64_t K = w.shape()[1], N = w.shape()[0];
    BC_CHECK(x.dim() >= 1 && x.shape().back() == K, ShapeMismatch,
             "linear: input " + shape_str(x.shape()) + " does not end with in_features=" + std::to_string(K));
    Shape out_shape = x.shape();
    out_shape.back() = N;
    Tensor y = call1("matmul", {x.reshape({-1, K}), w.t()});
    if (b.defined()) y = add(y, b);
    return y.reshape(out_shape);
}

Tensor sum(const Tensor& a, std::vector<int64_t> dims, bool keepdim) {
    BC_CHECK(is_floating(a.dtype()), DTypeMismatch, "sum requires a floating tensor");
    int64_t r = a.dim();
    if (r == 0) return mul_scalar(a, 1.0);
    if (dims.empty())
        for (int64_t i = 0; i < r; ++i) dims.push_back(i);
    std::vector<bool> red(size_t(r), false);
    for (auto d : dims) red[size_t(normalize_dim(d, r))] = true;
    std::vector<int64_t> perm, keep_shape;
    Shape out_shape;
    int64_t rows = 1, cols = 1;
    for (int64_t i = 0; i < r; ++i)
        if (!red[size_t(i)]) { perm.push_back(i); rows *= a.shape()[size_t(i)]; keep_shape.push_back(a.shape()[size_t(i)]); }
    for (int64_t i = 0; i < r; ++i)
        if (red[size_t(i)]) { perm.push_back(i); cols *= a.shape()[size_t(i)]; }
    for (int64_t i = 0; i < r; ++i) {
        if (!red[size_t(i)]) out_shape.push_back(a.shape()[size_t(i)]);
        else if (keepdim) out_shape.push_back(1);
    }
    bool identity = true;
    for (size_t i = 0; i < perm.size(); ++i) identity &= perm[i] == int64_t(i);
    Tensor x = identity ? a : a.permute(perm);
    Tensor y = call1("sum_last", {x.reshape({rows, cols})});
    return y.reshape(out_shape);
}

Tensor mean(const Tensor& a, std::vector<int64_t> dims, bool keepdim) {
    int64_t r = a.dim();
    int64_t count = 1;
    if (dims.empty()) count = a.numel();
    else {
        std::vector<bool> seen(size_t(std::max<int64_t>(r, 1)), false);
        for (auto d : dims) {
            auto nd = size_t(normalize_dim(d, r));
            if (!seen[nd]) count *= a.shape()[nd];
            seen[nd] = true;
        }
    }
    return mul_scalar(sum(a, dims, keepdim), count ? 1.0 / double(count) : std::nan(""));
}

Tensor sum_to(const Tensor& g, const Shape& shape) {
    if (g.shape() == shape) return g;
    int64_t lead = g.dim() - int64_t(shape.size());
    BC_CHECK(lead >= 0, ShapeMismatch, "sum_to: cannot reduce " + shape_str(g.shape()) + " to " + shape_str(shape));
    std::vector<int64_t> dims;
    for (int64_t i = 0; i < g.dim(); ++i) {
        if (i < lead) dims.push_back(i);
        else if (shape[size_t(i - lead)] == 1 && g.shape()[size_t(i)] != 1) dims.push_back(i);
    }
    Tensor r = dims.empty() ? g : sum(g, dims, true);
    return r.reshape(shape);
}

namespace {
Tensor last_dim_rows(const Tensor& a, int64_t dim, Shape* kept) {
    int64_t r = a.dim();
    dim = normalize_dim(dim, r);
    Tensor x = dim == r - 1 ? a : a.transpose(dim, r - 1);
    *kept = x.shape();
    kept->pop_back();
    return x.reshape({-1, a.shape()[size_t(dim)]});
}
}  // namespace

Tensor max_values(const Tensor& a, int64_t dim, bool keepdim) {
    Shape kept;
    int64_t r = a.dim();
    int64_t d = normalize_dim(dim, r);
    Tensor y = call1("max_last", {last_dim_rows(a, d, &kept)});
    if (d != r - 1) {
        // kept is in transposed order; restore by moving the last kept dim back.
        Shape s = a.shape();
        s[size_t(d)] = 1;
        Tensor t = y.reshape(kept).unsqueeze(-1).transpose(d, r - 1);
        return keepdim ? t.contiguous().reshape(s) : t.contiguous().squeeze(d);
    }
    if (keepdim) kept.push_back(1);
    return y.reshape(kept);
}

Tensor argmax(const Tensor& a, int64_t dim) {
    Shape kept;
    int64_t d = normalize_dim(dim, a.dim());
    BC_CHECK(d == a.dim() - 1, Unsupported, "argmax currently supports the last dimension only");
    Tensor y = call1("argmax_last", {last_dim_rows(a, d, &kept)});
    return y.reshape(kept);
}

Tensor softmax(const Tensor& a, int64_t dim) {
    int64_t r = a.dim();
    dim = normalize_dim(dim, r);
    if (dim == r - 1) return call1("softmax_last", {a});
    return call1("softmax_last", {a.transpose(dim, r - 1)}).transpose(dim, r - 1);
}

Tensor log_softmax(const Tensor& a, int64_t dim) {
    int64_t r = a.dim();
    dim = normalize_dim(dim, r);
    if (dim == r - 1) return call1("log_softmax_last", {a});
    return call1("log_softmax_last", {a.transpose(dim, r - 1)}).transpose(dim, r - 1);
}

Tensor cat(const std::vector<Tensor>& tensors, int64_t dim) { return call1("cat", tensors, Attrs().i("dim", dim)); }

Tensor layer_norm(const Tensor& x, const Tensor& w, const Tensor& b, double eps) {
    return call("layer_norm", {x, w, b}, Attrs().f("eps", eps))[0];
}

Tensor rms_norm(const Tensor& x, const Tensor& w, double eps) {
    return call("rms_norm", {x, w}, Attrs().f("eps", eps))[0];
}

Tensor embedding(const Tensor& indices, const Tensor& weight) {
    BC_CHECK(indices.dtype() == DType::I32, DTypeMismatch, "embedding indices must be int32");
    return call1("embedding", {weight, indices});
}

Tensor dropout(const Tensor& x, double p, bool training, Rng* rng) {
    BC_CHECK(p >= 0 && p < 1, InvalidArgument, "dropout probability must be in [0, 1)");
    if (!training || p == 0) return x;
    Rng& r = rng ? *rng : default_rng();
    uint32_t seed = r.next_u32();
    return call1("unary", {x}, Attrs().s("fn", "dropout").f("a", p).i("seed", int64_t(seed)));
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets, int64_t ignore_index) {
    BC_CHECK(targets.dtype() == DType::I32, DTypeMismatch, "cross_entropy targets must be int32");
    Tensor l = logits.reshape({-1, logits.shape().back()});
    Tensor t = targets.reshape({-1});
    BC_CHECK(l.shape()[0] == t.shape()[0], ShapeMismatch, "cross_entropy: logits rows and targets differ");
    auto outs = call("cross_entropy_rows", {l, t}, Attrs().i("ignore_index", ignore_index));
    Tensor count = clamp(sum(outs[1]), 1.0, std::numeric_limits<double>::infinity());
    return div(sum(outs[0]), count);
}

Tensor mse_loss(const Tensor& input, const Tensor& target) { return mean(square(sub(input, target))); }

Tensor causal_mask(int64_t queries, int64_t keys, const Device& device) {
    static std::mutex m;
    static std::map<std::tuple<int64_t, int64_t, Device>, Tensor> cache;
    std::lock_guard<std::mutex> lock(m);
    auto key = std::make_tuple(queries, keys, device);
    auto it = cache.find(key);
    if (it != cache.end() && it->second.storage()->backend->healthy()) return it->second;
    std::vector<float> v(static_cast<size_t>(queries * keys));
    int64_t shift = keys - queries;
    for (int64_t i = 0; i < queries; ++i)
        for (int64_t j = 0; j < keys; ++j)
            v[size_t(i * keys + j)] = j > i + shift ? -std::numeric_limits<float>::infinity() : 0.f;
    Tensor t = from_vector(v, {queries, keys}, TensorOptions(device));
    if (cache.size() > 64) cache.clear();
    cache[key] = t;
    return t;
}

Tensor scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal,
                                    const Tensor& attn_mask, double dropout_p, bool training, Rng* rng) {
    BC_CHECK(q.dim() >= 2 && k.dim() == q.dim() && v.dim() == q.dim(), ShapeMismatch,
             "attention expects q, k, v of equal rank");
    int64_t d = q.shape().back();
    int64_t tq = q.shape()[size_t(q.dim() - 2)], tk = k.shape()[size_t(k.dim() - 2)];
    Tensor scores = mul_scalar(matmul(q, k.transpose(-2, -1)), 1.0 / std::sqrt(double(d)));
    if (causal) {
        Tensor mask = causal_mask(tq, tk, q.device());
        scores = add(scores, mask.dtype() == scores.dtype() ? mask : mask.to(scores.dtype()));
    }
    if (attn_mask.defined()) scores = add(scores, attn_mask);
    Tensor p = softmax(scores, -1);
    p = dropout(p, dropout_p, training, rng);
    return matmul(p, v);
}

Tensor nonfinite_count(const Tensor& a) { return call1("nonfinite_count", {a.reshape({1, -1})}).reshape({1}); }

void copy_(const Tensor& dst, const Tensor& src0) {
    Tensor src = src0;
    if (src.device() != dst.device()) src = detail::transfer(src, dst.device());
    if (src.dtype() != dst.dtype()) src = src.to(dst.dtype());
    call("copy_", {dst, src});
}
void fill_(const Tensor& dst, double value) { call("fill_", {dst}, Attrs().f("value", value)); }
void add_(const Tensor& dst, const Tensor& src, double alpha) { call("add_", {dst, src}, Attrs().f("alpha", alpha)); }
void scale_(const Tensor& dst, double factor) { call("scale_", {dst}, Attrs().f("factor", factor)); }

}  // namespace bc
