#include "internal.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

namespace bc {

namespace {
const TensorImpl& checked(const std::shared_ptr<TensorImpl>& impl) {
    BC_CHECK(impl != nullptr, InvalidArgument, "operation on an undefined tensor");
    return *impl;
}

template <class T> T load_as(const uint8_t* p, DType dt) {
    switch (dt) {
        case DType::F32: { float v; std::memcpy(&v, p, 4); return T(v); }
        case DType::F64: { double v; std::memcpy(&v, p, 8); return T(v); }
        case DType::F16: { uint16_t v; std::memcpy(&v, p, 2); return T(half_to_float(v)); }
        case DType::I32: { int32_t v; std::memcpy(&v, p, 4); return T(v); }
        case DType::I8: { int8_t v; std::memcpy(&v, p, 1); return T(v); }
    }
    return T(0);
}

void store_from_double(uint8_t* p, DType dt, double v) {
    switch (dt) {
        case DType::F32: { float f = float(v); std::memcpy(p, &f, 4); break; }
        case DType::F64: std::memcpy(p, &v, 8); break;
        case DType::F16: { uint16_t h = float_to_half(float(v)); std::memcpy(p, &h, 2); break; }
        case DType::I32: { int32_t i = int32_t(v); std::memcpy(p, &i, 4); break; }
        case DType::I8: { int8_t i = int8_t(v); std::memcpy(p, &i, 1); break; }
    }
}

void convert_host(const void* src, DType sd, void* dst, DType dd, size_t n) {
    if (sd == dd) {
        std::memcpy(dst, src, n * dtype_size(sd));
        return;
    }
    auto s = static_cast<const uint8_t*>(src);
    auto d = static_cast<uint8_t*>(dst);
    size_t ss = dtype_size(sd), ds = dtype_size(dd);
    for (size_t i = 0; i < n; ++i) store_from_double(d + i * ds, dd, load_as<double>(s + i * ss, sd));
}
}  // namespace

// ---- RNG ---------------------------------------------------------------------
std::string Rng::state() const {
    std::ostringstream o;
    o << seed_ << " " << engine_;
    return o.str();
}

void Rng::set_state(const std::string& state) {
    std::istringstream in(state);
    in >> seed_ >> engine_;
    BC_CHECK(!in.fail(), InvalidArgument, "invalid RNG state string");
    normal_.reset();
}

Rng& default_rng() {
    static Rng rng(0x5eedULL);
    return rng;
}
void manual_seed(uint64_t seed) { default_rng().seed(seed); }

// ---- accessors -----------------------------------------------------------
const Shape& Tensor::shape() const { return checked(impl_).shape; }
const Shape& Tensor::strides() const { return checked(impl_).strides; }
int64_t Tensor::offset() const { return checked(impl_).offset; }
int64_t Tensor::size(int64_t d) const { return shape()[size_t(normalize_dim(d, dim()))]; }
int64_t Tensor::numel() const { return bc::numel(shape()); }
DType Tensor::dtype() const { return checked(impl_).dtype; }
Device Tensor::device() const { return checked(impl_).storage->backend->device(); }
Backend& Tensor::backend() const { return *checked(impl_).storage->backend; }
const std::shared_ptr<Storage>& Tensor::storage() const { return checked(impl_).storage; }

bool Tensor::is_contiguous() const {
    const auto& t = checked(impl_);
    int64_t expected = 1;
    for (size_t i = t.shape.size(); i-- > 0;) {
        if (t.shape[i] == 1) continue;
        if (t.strides[i] != expected) return false;
        expected *= t.shape[i];
    }
    return true;
}

std::string Tensor::str() const {
    if (!impl_) return "Tensor(undefined)";
    std::ostringstream o;
    o << "Tensor(shape=" << shape_str(shape()) << ", dtype=" << dtype_name(dtype()) << ", device=" << device().str();
    if (requires_grad()) o << ", requires_grad=true";
    o << ")";
    return o.str();
}

// ---- host data -----------------------------------------------------------------
std::vector<uint8_t> Tensor::to_bytes() const {
    Tensor c = contiguous();
    std::vector<uint8_t> out(c.nbytes());
    if (!out.empty())
        c.backend().read(*c.storage()->buffer, size_t(c.offset()) * dtype_size(c.dtype()), out.data(), out.size());
    return out;
}

template <class T> std::vector<T> Tensor::to_vector() const {
    auto bytes = to_bytes();
    size_t n = size_t(numel());
    std::vector<T> out(n);
    size_t es = dtype_size(dtype());
    for (size_t i = 0; i < n; ++i) out[i] = load_as<T>(bytes.data() + i * es, dtype());
    return out;
}
template std::vector<float> Tensor::to_vector<float>() const;
template std::vector<double> Tensor::to_vector<double>() const;
template std::vector<int32_t> Tensor::to_vector<int32_t>() const;
template std::vector<int64_t> Tensor::to_vector<int64_t>() const;

double Tensor::item() const {
    BC_CHECK(numel() == 1, InvalidArgument, "item() requires a single-element tensor, got " + shape_str(shape()));
    return to_vector<double>()[0];
}

void Tensor::copy_from_host(const void* data, size_t bytes) {
    BC_CHECK(bytes == nbytes(), InvalidArgument,
             "copy_from_host expected " + std::to_string(nbytes()) + " bytes, got " + std::to_string(bytes));
    if (is_contiguous()) {
        if (bytes) backend().write(*storage()->buffer, size_t(offset()) * dtype_size(dtype()), data, bytes);
        ++storage()->version;
        return;
    }
    Tensor tmp = from_data(data, shape(), dtype(), TensorOptions(device()).with_dtype(dtype()));
    NoGradGuard ng;
    copy_(*this, tmp);
}

// ---- autograd surface ------------------------------------------------------------
bool Tensor::requires_grad() const {
    const auto& t = checked(impl_);
    return t.meta && t.meta->requires_grad;
}

Tensor& Tensor::set_requires_grad(bool value) {
    auto& t = *impl_;
    BC_CHECK(!value || is_floating(t.dtype), DTypeMismatch, "only floating tensors can require gradients");
    if (!t.meta) t.meta = std::make_shared<AutogradMeta>();
    BC_CHECK(!t.meta->grad_fn || value, InvalidArgument,
             "cannot clear requires_grad on a non-leaf tensor; use detach()");
    t.meta->requires_grad = value;
    return *this;
}

Tensor Tensor::grad() const {
    const auto& t = checked(impl_);
    if (!t.meta || !t.meta->grad) return Tensor();
    return Tensor(t.meta->grad);
}

void Tensor::set_grad(const Tensor& g) {
    auto& t = *impl_;
    if (!t.meta) t.meta = std::make_shared<AutogradMeta>();
    if (g.defined()) {
        BC_CHECK(g.shape() == t.shape, ShapeMismatch, "gradient shape " + shape_str(g.shape()) +
                                                         " does not match tensor shape " + shape_str(t.shape));
    }
    t.meta->grad = g.defined() ? g.impl() : nullptr;
}

void Tensor::zero_grad() {
    if (impl_ && impl_->meta) impl_->meta->grad = nullptr;
}

bool Tensor::is_leaf() const {
    const auto& t = checked(impl_);
    return !t.meta || !t.meta->grad_fn;
}

std::shared_ptr<Node> Tensor::grad_fn() const {
    const auto& t = checked(impl_);
    return t.meta ? t.meta->grad_fn : nullptr;
}

void Tensor::retain_grad() {
    BC_CHECK(requires_grad(), InvalidArgument, "retain_grad() on a tensor that does not require grad");
    impl_->meta->retain_grad = true;
}

void Tensor::backward(const Tensor& gradient, bool retain_graph) const {
    BackwardOptions o;
    o.retain_graph = retain_graph;
    run_backward({*this}, {gradient}, o);
}

Tensor Tensor::detach() const { return detail::alias(*this); }

// ---- conversion ----------------------------------------------------------------
Tensor Tensor::to(const Device& target) const {
    if (device() == target) return *this;
    return call1("to_device", {*this}, Attrs().s("device", target.str()));
}

Tensor Tensor::to(DType target) const {
    if (dtype() == target) return *this;
    return call1("cast", {*this}, Attrs().i("dtype", int64_t(target)));
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    return call1("contiguous", {*this});
}

Tensor Tensor::clone() const { return call1("contiguous", {*this}, Attrs().i("force", 1)); }

// ---- views -----------------------------------------------------------------------
Tensor Tensor::view(const Shape& s) const { return call1("view", {*this}, Attrs().ints("shape", s)); }

Tensor Tensor::reshape(const Shape& s) const {
    // Resolve -1 here so contiguity checks see the final shape.
    Shape target = s;
    int64_t known = 1, infer = -1;
    for (size_t i = 0; i < target.size(); ++i) {
        if (target[i] == -1) {
            BC_CHECK(infer < 0, InvalidArgument, "reshape allows at most one -1");
            infer = int64_t(i);
        } else {
            known *= target[i];
        }
    }
    if (infer >= 0) {
        BC_CHECK(known > 0 && numel() % known == 0, ShapeMismatch,
                 "cannot reshape " + shape_str(shape()) + " to " + shape_str(s));
        target[size_t(infer)] = numel() / known;
    }
    BC_CHECK(bc::numel(target) == numel(), ShapeMismatch, "cannot reshape " + shape_str(shape()) + " to " + shape_str(s));
    if (target == shape()) return *this;
    if (is_contiguous()) return view(target);
    return contiguous().view(target);
}

Tensor Tensor::flatten(int64_t start, int64_t end) const {
    int64_t r = dim();
    if (r == 0) return reshape({1});
    start = normalize_dim(start, r);
    end = normalize_dim(end, r);
    Shape s;
    for (int64_t i = 0; i < start; ++i) s.push_back(shape()[size_t(i)]);
    int64_t prod = 1;
    for (int64_t i = start; i <= end; ++i) prod *= shape()[size_t(i)];
    s.push_back(prod);
    for (int64_t i = end + 1; i < r; ++i) s.push_back(shape()[size_t(i)]);
    return reshape(s);
}

Tensor Tensor::permute(const std::vector<int64_t>& dims) const {
    return call1("permute", {*this}, Attrs().ints("dims", dims));
}

Tensor Tensor::transpose(int64_t a, int64_t b) const {
    int64_t r = dim();
    a = normalize_dim(a, r);
    b = normalize_dim(b, r);
    if (a == b) return *this;
    std::vector<int64_t> p(static_cast<size_t>(r));
    for (int64_t i = 0; i < r; ++i) p[size_t(i)] = i;
    std::swap(p[size_t(a)], p[size_t(b)]);
    return permute(p);
}

Tensor Tensor::slice(int64_t d, int64_t start, int64_t end, int64_t step) const {
    return call1("slice", {*this}, Attrs().i("dim", d).i("start", start).i("end", end).i("step", step));
}

Tensor Tensor::select(int64_t d, int64_t index) const {
    d = normalize_dim(d, dim());
    int64_t n = shape()[size_t(d)];
    if (index < 0) index += n;
    BC_CHECK(index >= 0 && index < n, InvalidArgument, "select index out of range");
    Shape s = shape();
    s.erase(s.begin() + d);
    return slice(d, index, index + 1).reshape(s);
}

Tensor Tensor::unsqueeze(int64_t d) const {
    int64_t r = dim() + 1;
    if (d < 0) d += r;
    BC_CHECK(d >= 0 && d < r, InvalidArgument, "unsqueeze dimension out of range");
    Shape s = shape();
    s.insert(s.begin() + d, 1);
    return reshape(s);
}

Tensor Tensor::squeeze(int64_t d) const {
    d = normalize_dim(d, dim());
    BC_CHECK(shape()[size_t(d)] == 1, ShapeMismatch, "squeeze on a dimension that is not 1");
    Shape s = shape();
    s.erase(s.begin() + d);
    return reshape(s);
}

Tensor Tensor::expand(const Shape& s) const { return call1("expand", {*this}, Attrs().ints("shape", s)); }

Tensor Tensor::operator-() const { return neg(*this); }
Tensor Tensor::matmul(const Tensor& o) const { return bc::matmul(*this, o); }
Tensor Tensor::sum(std::vector<int64_t> dims, bool keepdim) const { return bc::sum(*this, std::move(dims), keepdim); }
Tensor Tensor::mean(std::vector<int64_t> dims, bool keepdim) const { return bc::mean(*this, std::move(dims), keepdim); }

Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }
Tensor operator+(const Tensor& a, double b) { return add_scalar(a, b); }
Tensor operator-(const Tensor& a, double b) { return add_scalar(a, -b); }
Tensor operator*(const Tensor& a, double b) { return mul_scalar(a, b); }
Tensor operator/(const Tensor& a, double b) { return mul_scalar(a, 1.0 / b); }

// ---- factories -------------------------------------------------------------------
Device TensorOptions::resolved_device() const { return device_set ? device : default_device(); }

std::shared_ptr<Storage> allocate_storage(const Device& device, size_t bytes) {
    auto backend = get_backend(device);
    auto s = std::make_shared<Storage>();
    s->backend = backend;
    s->bytes = std::max<size_t>((bytes + 3) / 4 * 4, 4);
    s->buffer = backend->allocate(s->bytes);
    return s;
}

Tensor make_tensor(std::shared_ptr<Storage> storage, Shape shape, Shape strides, int64_t offset, DType dtype) {
    auto impl = std::make_shared<TensorImpl>();
    impl->storage = std::move(storage);
    impl->shape = std::move(shape);
    impl->strides = std::move(strides);
    impl->offset = offset;
    impl->dtype = dtype;
    return Tensor(impl);
}

Tensor empty(const Shape& shape, const TensorOptions& o) {
    for (auto d : shape) BC_CHECK(d >= 0, InvalidArgument, "negative dimension in " + shape_str(shape));
    Device dev = o.resolved_device();
    auto storage = allocate_storage(dev, size_t(bc::numel(shape)) * dtype_size(o.dtype));
    Tensor t = make_tensor(storage, shape, contiguous_strides(shape), 0, o.dtype);
    if (o.requires_grad) t.set_requires_grad(true);
    return t;
}

namespace {
bool fill_pattern(DType dt, double value, uint32_t* pattern) {
    switch (dt) {
        case DType::F32: { float f = float(value); std::memcpy(pattern, &f, 4); return true; }
        case DType::F16: { uint32_t h = float_to_half(float(value)); *pattern = h | (h << 16); return true; }
        case DType::I32: { int32_t i = int32_t(value); std::memcpy(pattern, &i, 4); return true; }
        case DType::I8: { uint32_t b = uint8_t(int8_t(value)); *pattern = b * 0x01010101u; return true; }
        case DType::F64: if (value == 0) { *pattern = 0; return true; } return false;
    }
    return false;
}
}  // namespace

Tensor full(const Shape& shape, double value, const TensorOptions& o) {
    TensorOptions plain = o;
    plain.requires_grad = false;
    Tensor t = empty(shape, plain);
    uint32_t pattern = 0;
    if (fill_pattern(o.dtype, value, &pattern)) {
        t.backend().fill(*t.storage()->buffer, 0, t.storage()->bytes, pattern);
    } else {
        std::vector<uint8_t> host(t.nbytes());
        size_t es = dtype_size(o.dtype);
        for (size_t i = 0; i < host.size() / es; ++i) store_from_double(host.data() + i * es, o.dtype, value);
        t.copy_from_host(host.data(), host.size());
    }
    if (o.requires_grad) t.set_requires_grad(true);
    return t;
}

Tensor zeros(const Shape& shape, const TensorOptions& o) { return full(shape, 0.0, o); }
Tensor ones(const Shape& shape, const TensorOptions& o) { return full(shape, 1.0, o); }
Tensor scalar_tensor(double value, const TensorOptions& o) { return full({}, value, o); }

Tensor from_data(const void* data, const Shape& shape, DType src_dtype, const TensorOptions& opts) {
    TensorOptions o = opts;
    if (!o.dtype_set) o.with_dtype(src_dtype);
    TensorOptions plain = o;
    plain.requires_grad = false;
    Tensor t = empty(shape, plain);
    size_t n = size_t(bc::numel(shape));
    if (n) {
        if (src_dtype == o.dtype) {
            t.copy_from_host(data, t.nbytes());
        } else {
            std::vector<uint8_t> host(t.nbytes());
            convert_host(data, src_dtype, host.data(), o.dtype, n);
            t.copy_from_host(host.data(), host.size());
        }
    }
    if (o.requires_grad) t.set_requires_grad(true);
    return t;
}

template <class T> struct DTypeOf;
template <> struct DTypeOf<float> { static constexpr DType value = DType::F32; };
template <> struct DTypeOf<double> { static constexpr DType value = DType::F64; };
template <> struct DTypeOf<int32_t> { static constexpr DType value = DType::I32; };
template <> struct DTypeOf<int8_t> { static constexpr DType value = DType::I8; };

template <class T> Tensor from_vector(const std::vector<T>& values, const Shape& shape, const TensorOptions& o) {
    BC_CHECK(int64_t(values.size()) == bc::numel(shape), ShapeMismatch,
             "from_vector: " + std::to_string(values.size()) + " values for shape " + shape_str(shape));
    return from_data(values.data(), shape, DTypeOf<T>::value, o);
}
template Tensor from_vector<float>(const std::vector<float>&, const Shape&, const TensorOptions&);
template Tensor from_vector<double>(const std::vector<double>&, const Shape&, const TensorOptions&);
template Tensor from_vector<int32_t>(const std::vector<int32_t>&, const Shape&, const TensorOptions&);
template Tensor from_vector<int8_t>(const std::vector<int8_t>&, const Shape&, const TensorOptions&);

Tensor arange(int64_t start, int64_t end, const TensorOptions& o) {
    BC_CHECK(end >= start, InvalidArgument, "arange requires end >= start");
    std::vector<double> v(static_cast<size_t>(end - start));
    for (size_t i = 0; i < v.size(); ++i) v[i] = double(start + int64_t(i));
    TensorOptions to = o;
    if (!to.dtype_set) to.with_dtype(DType::F32);
    return from_data(v.data(), {end - start}, DType::F64, to);
}

Tensor randn(const Shape& shape, const TensorOptions& o, Rng* rng) {
    Rng& r = rng ? *rng : default_rng();
    std::vector<float> v(static_cast<size_t>(bc::numel(shape)));
    for (auto& x : v) x = r.normal();
    TensorOptions to = o;
    if (!to.dtype_set) to.with_dtype(DType::F32);
    return from_data(v.data(), shape, DType::F32, to);
}

Tensor rand(const Shape& shape, const TensorOptions& o, Rng* rng) {
    Rng& r = rng ? *rng : default_rng();
    std::vector<float> v(static_cast<size_t>(bc::numel(shape)));
    for (auto& x : v) x = r.uniform();
    TensorOptions to = o;
    if (!to.dtype_set) to.with_dtype(DType::F32);
    return from_data(v.data(), shape, DType::F32, to);
}

namespace detail {
Tensor alias(const Tensor& t) {
    if (!t.defined()) return t;
    auto impl = std::make_shared<TensorImpl>(*t.impl());
    impl->meta = nullptr;
    return Tensor(impl);
}
Tensor empty_like(const Tensor& t, DType dtype) { return empty(t.shape(), TensorOptions(t.device()).with_dtype(dtype)); }
Tensor empty_on(const Shape& shape, DType dtype, const Device& device) {
    return empty(shape, TensorOptions(device).with_dtype(dtype));
}
}  // namespace detail

}  // namespace bc
