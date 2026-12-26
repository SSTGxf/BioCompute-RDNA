// Stable C ABI over the C++ platform (used by the Python SDK and other hosts).
#include "biocompute/biocompute.h"

#include "biocompute/checkpoint.hpp"
#include "biocompute/distributed.hpp"
#include "internal.hpp"

#include <cstring>
#include <limits>

struct bc_tensor_s {
    bc::Tensor t;
};
struct bc_checkpoint_s {
    std::unique_ptr<bc::CheckpointReader> reader;
    std::string header;
};

namespace {
using namespace bc;

thread_local std::string g_error;
thread_local int g_code = 0;
thread_local std::string g_text;

template <class F> int guarded(F&& f) {
    try {
        g_error.clear();
        g_code = 0;
        f();
        return 0;
    } catch (const Error& e) {
        g_error = e.what();
        g_code = int(e.code());
    } catch (const std::bad_alloc&) {
        g_error = "host out of memory";
        g_code = int(ErrorCode::OutOfMemory);
    } catch (const std::exception& e) {
        g_error = e.what();
        g_code = int(ErrorCode::Internal);
    } catch (...) {
        g_error = "unknown native exception";
        g_code = int(ErrorCode::Internal);
    }
    return g_code ? g_code : int(ErrorCode::Internal);
}

const char* text(std::string s) {
    g_text = std::move(s);
    return g_text.c_str();
}

const Tensor& T(bc_tensor h) {
    BC_CHECK(h != nullptr, InvalidArgument, "null tensor handle");
    return h->t;
}

bc_tensor wrap(const Tensor& t) { return t.defined() ? new bc_tensor_s{t} : nullptr; }

Shape shape_of(const int64_t* shape, int rank) {
    BC_CHECK(rank >= 0 && rank <= BC_MAX_RANK && (rank == 0 || shape), InvalidArgument, "invalid shape");
    return Shape(shape, shape + rank);
}

DType dtype_of(int d) {
    BC_CHECK(d >= 0 && d <= 4, InvalidArgument, "invalid dtype code " + std::to_string(d));
    return DType(d);
}

Device device_of(const char* d) { return d && *d ? Device::parse(d) : default_device(); }

std::vector<int64_t> ints(const Attrs& a, const char* k) { return a.get_ints(k); }

using Fn = std::function<std::vector<Tensor>(const std::vector<Tensor>&, const Attrs&)>;

const std::map<std::string, Fn>& functions() {
    static const std::map<std::string, Fn> f = [] {
        std::map<std::string, Fn> m;
        auto one = [](auto fn) { return Fn([fn](const std::vector<Tensor>& in, const Attrs& a) { return std::vector<Tensor>{fn(in, a)}; }); };
        m["add"] = one([](auto& in, auto&) { return add(in[0], in[1]); });
        m["sub"] = one([](auto& in, auto&) { return sub(in[0], in[1]); });
        m["mul"] = one([](auto& in, auto&) { return mul(in[0], in[1]); });
        m["div"] = one([](auto& in, auto&) { return div(in[0], in[1]); });
        m["add_scalar"] = one([](auto& in, auto& a) { return add_scalar(in[0], a.get_float("value")); });
        m["mul_scalar"] = one([](auto& in, auto& a) { return mul_scalar(in[0], a.get_float("value")); });
        m["pow_scalar"] = one([](auto& in, auto& a) { return pow_scalar(in[0], a.get_float("value")); });
        m["clamp"] = one([](auto& in, auto& a) {
            return clamp(in[0], a.get_float("min", -std::numeric_limits<double>::infinity()),
                         a.get_float("max", std::numeric_limits<double>::infinity()));
        });
        m["neg"] = one([](auto& in, auto&) { return neg(in[0]); });
        m["exp"] = one([](auto& in, auto&) { return exp(in[0]); });
        m["log"] = one([](auto& in, auto&) { return log(in[0]); });
        m["sqrt"] = one([](auto& in, auto&) { return sqrt(in[0]); });
        m["rsqrt"] = one([](auto& in, auto&) { return rsqrt(in[0]); });
        m["tanh"] = one([](auto& in, auto&) { return tanh(in[0]); });
        m["sigmoid"] = one([](auto& in, auto&) { return sigmoid(in[0]); });
        m["abs"] = one([](auto& in, auto&) { return abs(in[0]); });
        m["square"] = one([](auto& in, auto&) { return square(in[0]); });
        m["relu"] = one([](auto& in, auto&) { return relu(in[0]); });
        m["gelu"] = one([](auto& in, auto& a) { return gelu(in[0], a.get_string("approximate", "none") == "tanh"); });
        m["silu"] = one([](auto& in, auto&) { return silu(in[0]); });
        m["matmul"] = one([](auto& in, auto&) { return matmul(in[0], in[1]); });
        m["linear"] = one([](auto& in, auto&) { return linear(in[0], in[1], in.size() > 2 ? in[2] : Tensor()); });
        m["sum"] = one([](auto& in, auto& a) {
            return sum(in[0], a.has("dims") ? ints(a, "dims") : std::vector<int64_t>{}, a.get_int("keepdim", 0) != 0);
        });
        m["mean"] = one([](auto& in, auto& a) {
            return mean(in[0], a.has("dims") ? ints(a, "dims") : std::vector<int64_t>{}, a.get_int("keepdim", 0) != 0);
        });
        m["sum_to"] = one([](auto& in, auto& a) { return sum_to(in[0], ints(a, "shape")); });
        m["max"] = one([](auto& in, auto& a) { return max_values(in[0], a.get_int("dim", -1), a.get_int("keepdim", 0) != 0); });
        m["argmax"] = one([](auto& in, auto& a) { return argmax(in[0], a.get_int("dim", -1)); });
        m["softmax"] = one([](auto& in, auto& a) { return softmax(in[0], a.get_int("dim", -1)); });
        m["log_softmax"] = one([](auto& in, auto& a) { return log_softmax(in[0], a.get_int("dim", -1)); });
        m["reshape"] = one([](auto& in, auto& a) { return in[0].reshape(ints(a, "shape")); });
        m["permute"] = one([](auto& in, auto& a) { return in[0].permute(ints(a, "dims")); });
        m["transpose"] = one([](auto& in, auto& a) { return in[0].transpose(a.get_int("dim0"), a.get_int("dim1")); });
        m["slice"] = one([](auto& in, auto& a) {
            return in[0].slice(a.get_int("dim"), a.get_int("start"), a.get_int("end"), a.get_int("step", 1));
        });
        m["select"] = one([](auto& in, auto& a) { return in[0].select(a.get_int("dim"), a.get_int("index")); });
        m["unsqueeze"] = one([](auto& in, auto& a) { return in[0].unsqueeze(a.get_int("dim")); });
        m["squeeze"] = one([](auto& in, auto& a) { return in[0].squeeze(a.get_int("dim")); });
        m["expand"] = one([](auto& in, auto& a) { return in[0].expand(ints(a, "shape")); });
        m["flatten"] = one([](auto& in, auto& a) { return in[0].flatten(a.get_int("start", 0), a.get_int("end", -1)); });
        m["contiguous"] = one([](auto& in, auto&) { return in[0].contiguous(); });
        m["clone"] = one([](auto& in, auto&) { return in[0].clone(); });
        m["cat"] = one([](auto& in, auto& a) { return cat(in, a.get_int("dim", 0)); });
        m["layer_norm"] = one([](auto& in, auto& a) {
            return layer_norm(in[0], in.size() > 1 ? in[1] : Tensor(), in.size() > 2 ? in[2] : Tensor(), a.get_float("eps", 1e-5));
        });
        m["rms_norm"] = one([](auto& in, auto& a) { return rms_norm(in[0], in.size() > 1 ? in[1] : Tensor(), a.get_float("eps", 1e-6)); });
        m["embedding"] = one([](auto& in, auto&) { return embedding(in[0], in[1]); });
        m["dropout"] = one([](auto& in, auto& a) { return dropout(in[0], a.get_float("p"), a.get_int("training", 1) != 0); });
        m["cross_entropy"] = one([](auto& in, auto& a) { return cross_entropy(in[0], in[1], a.get_int("ignore_index", -100)); });
        m["mse_loss"] = one([](auto& in, auto&) { return mse_loss(in[0], in[1]); });
        m["scaled_dot_product_attention"] = one([](auto& in, auto& a) {
            return scaled_dot_product_attention(in[0], in[1], in[2], a.get_int("causal", 0) != 0,
                                                in.size() > 3 ? in[3] : Tensor(), a.get_float("dropout_p", 0),
                                                a.get_int("training", 0) != 0);
        });
        m["nonfinite_count"] = one([](auto& in, auto&) { return nonfinite_count(in[0]); });
        m["copy_"] = Fn([](const std::vector<Tensor>& in, const Attrs&) { copy_(in[0], in[1]); return std::vector<Tensor>{}; });
        m["fill_"] = Fn([](const std::vector<Tensor>& in, const Attrs& a) { fill_(in[0], a.get_float("value")); return std::vector<Tensor>{}; });
        m["add_"] = Fn([](const std::vector<Tensor>& in, const Attrs& a) { add_(in[0], in[1], a.get_float("alpha", 1.0)); return std::vector<Tensor>{}; });
        m["scale_"] = Fn([](const std::vector<Tensor>& in, const Attrs& a) { scale_(in[0], a.get_float("factor")); return std::vector<Tensor>{}; });
        return m;
    }();
    return f;
}

}  // namespace

extern "C" {

int bc_abi_version(void) { return BIOCOMPUTE_ABI_VERSION; }
const char* bc_version(void) { return BIOCOMPUTE_VERSION_STRING; }
const char* bc_last_error(void) { return g_error.c_str(); }
int bc_last_error_code(void) { return g_code; }
int bc_manual_seed(uint64_t seed) { return guarded([&] { manual_seed(seed); }); }
const char* bc_rng_state(void) { return text(default_rng().state()); }
int bc_set_rng_state(const char* s) {
    return guarded([&] {
        BC_CHECK(s != nullptr, InvalidArgument, "null RNG state");
        default_rng().set_state(s);
    });
}
int bc_set_fallback_policy(int p) {
    return guarded([&] {
        BC_CHECK(p >= 0 && p <= 2, InvalidArgument, "fallback policy must be 0, 1 or 2");
        set_fallback_policy(FallbackPolicy(p));
    });
}
int bc_grad_enabled(void) { return grad_enabled() ? 1 : 0; }
int bc_set_grad_enabled(int e) {
    int prev = grad_enabled() ? 1 : 0;
    set_grad_enabled(e != 0);
    return prev;
}
const char* bc_ops_json(void) {
    std::string s;
    guarded([&] {
        detail::ensure_ops_registered();
        s = registry().to_json();
    });
    return text(s);
}
const char* bc_functions_json(void) {
    std::string s = "[";
    bool first = true;
    for (const auto& [k, v] : functions()) {
        s += (first ? "\"" : ",\"") + k + "\"";
        first = false;
    }
    return text(s + "]");
}

const char* bc_devices_json(void) {
    std::string s = "{}";
    guarded([&] { s = devices_json(); });
    return text(s);
}
int bc_set_default_device(const char* d) { return guarded([&] { set_default_device(device_of(d)); }); }
const char* bc_device_stats_json(const char* d) {
    std::string s = "{}";
    guarded([&] { s = get_backend(device_of(d))->stats().to_json(); });
    return text(s);
}
int bc_device_reset_stats(const char* d) { return guarded([&] { get_backend(device_of(d))->reset_stats(); }); }
int bc_device_synchronize(const char* d) { return guarded([&] { get_backend(device_of(d))->synchronize(); }); }
int bc_device_reset(const char* d) { return guarded([&] { reset_device(device_of(d)); }); }
int bc_device_set_memory_limit(const char* d, uint64_t b) { return guarded([&] { get_backend(device_of(d))->set_memory_limit(b); }); }
int bc_device_release_cached(const char* d) { return guarded([&] { get_backend(device_of(d))->release_cached(); }); }
const char* bc_transfer_probe_json(const char* d, uint64_t bytes) {
    std::string s = "{}";
    guarded([&] { s = dist::probe_transfer(device_of(d), bytes ? size_t(bytes) : size_t(16) << 20).to_json(); });
    return text(s);
}

int bc_tensor_empty(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(empty(shape_of(shape, rank), TensorOptions(device_of(device)).with_dtype(dtype_of(dtype))));
    });
}
int bc_tensor_full(const int64_t* shape, int rank, double v, int dtype, const char* device, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(full(shape_of(shape, rank), v, TensorOptions(device_of(device)).with_dtype(dtype_of(dtype))));
    });
}
int bc_tensor_randn(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(randn(shape_of(shape, rank), TensorOptions(device_of(device)).with_dtype(dtype_of(dtype))));
    });
}
int bc_tensor_rand(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(rand(shape_of(shape, rank), TensorOptions(device_of(device)).with_dtype(dtype_of(dtype))));
    });
}
int bc_tensor_from_buffer(const void* data, int src_dtype, const int64_t* shape, int rank, int dtype, const char* device,
                          bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out && (data || numel(shape_of(shape, rank)) == 0), InvalidArgument, "null data or output");
        *out = wrap(from_data(data, shape_of(shape, rank), dtype_of(src_dtype),
                              TensorOptions(device_of(device)).with_dtype(dtype_of(dtype))));
    });
}
void bc_tensor_free(bc_tensor t) { delete t; }

int bc_tensor_info(bc_tensor h, int* rank, int64_t* shape, int64_t* strides, int64_t* offset, int* dtype,
                   int* requires_grad, int* is_leaf) {
    return guarded([&] {
        const Tensor& t = T(h);
        BC_CHECK(t.dim() <= BC_MAX_RANK, Unsupported, "tensor rank exceeds C ABI limit");
        if (rank) *rank = int(t.dim());
        for (int64_t i = 0; i < t.dim(); ++i) {
            if (shape) shape[i] = t.shape()[size_t(i)];
            if (strides) strides[i] = t.strides()[size_t(i)];
        }
        if (offset) *offset = t.offset();
        if (dtype) *dtype = int(t.dtype());
        if (requires_grad) *requires_grad = t.requires_grad();
        if (is_leaf) *is_leaf = t.is_leaf();
    });
}
const char* bc_tensor_device(bc_tensor h) {
    std::string s;
    guarded([&] { s = T(h).device().str(); });
    return text(s);
}
uint64_t bc_tensor_id(bc_tensor h) { return h && h->t.defined() ? uint64_t(reinterpret_cast<uintptr_t>(h->t.impl().get())) : 0; }

int bc_tensor_read(bc_tensor h, void* dst, size_t bytes) {
    return guarded([&] {
        const Tensor& t = T(h);
        BC_CHECK(bytes == t.nbytes() && (dst || !bytes), InvalidArgument,
                 "bc_tensor_read expects " + std::to_string(t.nbytes()) + " bytes");
        auto data = t.to_bytes();
        if (bytes) std::memcpy(dst, data.data(), bytes);
    });
}
int bc_tensor_write(bc_tensor h, const void* src, size_t bytes) {
    return guarded([&] {
        Tensor t = T(h);
        t.copy_from_host(src, bytes);
    });
}
int bc_tensor_set_requires_grad(bc_tensor h, int v) { return guarded([&] { Tensor(T(h)).set_requires_grad(v != 0); }); }
int bc_tensor_grad(bc_tensor h, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(T(h).grad());
    });
}
int bc_tensor_set_grad(bc_tensor h, bc_tensor g) {
    return guarded([&] { Tensor(T(h)).set_grad(g ? g->t : Tensor()); });
}
int bc_tensor_retain_grad(bc_tensor h) { return guarded([&] { Tensor(T(h)).retain_grad(); }); }
int bc_tensor_backward(bc_tensor h, bc_tensor g, int retain) {
    return guarded([&] { T(h).backward(g ? g->t : Tensor(), retain != 0); });
}
int bc_tensor_detach(bc_tensor h, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        *out = wrap(T(h).detach());
    });
}
int bc_tensor_to(bc_tensor h, const char* device, int dtype, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(out, InvalidArgument, "null output");
        Tensor t = T(h);
        if (device && *device) t = t.to(Device::parse(device));
        if (dtype >= 0) t = t.to(dtype_of(dtype));
        *out = wrap(t);
    });
}
int bc_tensor_assign(bc_tensor dst, bc_tensor src) {
    return guarded([&] {
        auto d = T(dst).impl();
        const Tensor& s = T(src);
        BC_CHECK(d->shape == s.shape(), ShapeMismatch, "bc_tensor_assign: shapes differ");
        Tensor data = s.detach();
        d->storage = data.storage();
        d->strides = data.strides();
        d->offset = data.offset();
        d->dtype = data.dtype();
        if (d->meta) d->meta->grad = nullptr;
    });
}

int bc_call(const char* name, const bc_tensor* inputs, int n, const char* attrs, bc_tensor* outputs, int max_out,
            int* n_out) {
    return guarded([&] {
        BC_CHECK(name && n >= 0 && (n == 0 || inputs), InvalidArgument, "invalid bc_call arguments");
        std::vector<Tensor> in;
        for (int i = 0; i < n; ++i) in.push_back(inputs[i] ? inputs[i]->t : Tensor());
        Attrs a = attrs && *attrs ? Attrs::parse(attrs) : Attrs();
        std::vector<Tensor> res;
        auto it = functions().find(name);
        if (it != functions().end()) res = it->second(in, a);
        else res = call(name, in, a);
        BC_CHECK(int(res.size()) <= max_out || res.empty(), InvalidArgument,
                 std::string(name) + " produced " + std::to_string(res.size()) + " outputs; buffer holds " +
                     std::to_string(max_out));
        for (size_t i = 0; i < res.size(); ++i) outputs[i] = wrap(res[i]);
        if (n_out) *n_out = int(res.size());
    });
}

int bc_checkpoint_save(const char* path, const char* const* names, const bc_tensor* tensors, int n, const char* meta) {
    return guarded([&] {
        BC_CHECK(path && n >= 0 && (n == 0 || (names && tensors)), InvalidArgument, "invalid checkpoint arguments");
        NamedTensors list;
        for (int i = 0; i < n; ++i) list.emplace_back(names[i], T(tensors[i]));
        save_checkpoint(path, list, meta && *meta ? Json::parse(meta) : Json::object());
    });
}
int bc_checkpoint_open(const char* path, bc_checkpoint* out) {
    return guarded([&] {
        BC_CHECK(path && out, InvalidArgument, "invalid arguments");
        auto c = std::make_unique<bc_checkpoint_s>();
        c->reader = std::make_unique<CheckpointReader>(path);
        c->header = c->reader->header().dump();
        *out = c.release();
    });
}
void bc_checkpoint_close(bc_checkpoint c) { delete c; }
const char* bc_checkpoint_header_json(bc_checkpoint c) { return c ? c->header.c_str() : ""; }
int bc_checkpoint_load(bc_checkpoint c, const char* name, const char* device, bc_tensor* out) {
    return guarded([&] {
        BC_CHECK(c && name && out, InvalidArgument, "invalid arguments");
        *out = wrap(c->reader->load(name, device_of(device)));
    });
}

}  // extern "C"
