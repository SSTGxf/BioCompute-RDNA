// BioCompute Tensor — multidimensional strided tensors over device storage.
#pragma once

#include "biocompute/core.hpp"
#include "biocompute/device.hpp"

#include <random>

namespace bc {

class Node;
class Tensor;
struct TensorImpl;

// Device memory shared by tensors and their views.
struct Storage {
    std::shared_ptr<Backend> backend;   // keeps the device context alive
    std::shared_ptr<Buffer> buffer;     // destroyed before backend
    size_t bytes = 0;
    uint64_t version = 0;               // bumped by in-place writes
};

struct AutogradMeta {
    bool requires_grad = false;
    std::shared_ptr<TensorImpl> grad;
    std::shared_ptr<Node> grad_fn;
    int output_nr = 0;
    bool retain_grad = false;
};

struct TensorImpl {
    std::shared_ptr<Storage> storage;
    Shape shape;
    Shape strides;      // in elements
    int64_t offset = 0; // in elements
    DType dtype = DType::F32;
    std::shared_ptr<AutogradMeta> meta;
    std::string name;
};

class Rng {
public:
    explicit Rng(uint64_t seed = 0x5eedULL) : engine_(seed), seed_(seed) {}
    void seed(uint64_t s) { engine_.seed(s); seed_ = s; }
    uint64_t initial_seed() const { return seed_; }
    float normal() { return normal_(engine_); }
    float uniform() { return uniform_(engine_); }
    uint32_t next_u32() { return uint32_t(engine_()); }
    uint64_t next_u64() { return engine_(); }
    std::string state() const;
    void set_state(const std::string& state);
    std::mt19937_64& engine() { return engine_; }

private:
    std::mt19937_64 engine_;
    uint64_t seed_;
    std::normal_distribution<float> normal_{0.f, 1.f};
    std::uniform_real_distribution<float> uniform_{0.f, 1.f};
};

Rng& default_rng();
void manual_seed(uint64_t seed);

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

    bool defined() const { return impl_ != nullptr; }
    const std::shared_ptr<TensorImpl>& impl() const { return impl_; }

    const Shape& shape() const;
    const Shape& strides() const;
    int64_t offset() const;
    int64_t dim() const { return int64_t(shape().size()); }
    int64_t size(int64_t d) const;
    int64_t numel() const;
    DType dtype() const;
    Device device() const;
    Backend& backend() const;
    const std::shared_ptr<Storage>& storage() const;
    bool is_contiguous() const;
    size_t nbytes() const { return size_t(numel()) * dtype_size(dtype()); }
    std::string str() const;   // short description, not data

    // ---- host data -------------------------------------------------------
    // Copies the logical (row-major) contents to the host, converted to T.
    template <class T> std::vector<T> to_vector() const;
    double item() const;
    // Raw contiguous host copy in this tensor's dtype.
    std::vector<uint8_t> to_bytes() const;
    // Overwrite contents from a host buffer of numel() elements of dtype().
    void copy_from_host(const void* data, size_t bytes);

    // ---- autograd ---------------------------------------------------------
    bool requires_grad() const;
    Tensor& set_requires_grad(bool value = true);
    Tensor grad() const;
    void set_grad(const Tensor& g);
    void zero_grad();            // drops the gradient (set to undefined)
    bool is_leaf() const;
    std::shared_ptr<Node> grad_fn() const;
    void retain_grad();
    void backward(const Tensor& gradient = Tensor(), bool retain_graph = false) const;
    Tensor detach() const;       // shares storage, no autograd history

    // ---- conversion -------------------------------------------------------
    Tensor to(const Device& device) const;
    Tensor to(DType dtype) const;
    Tensor to(const std::string& device) const { return to(Device::parse(device)); }
    Tensor contiguous() const;
    Tensor clone() const;

    // ---- views ------------------------------------------------------------
    Tensor reshape(const Shape& shape) const;
    Tensor view(const Shape& shape) const;    // requires compatible strides
    Tensor flatten(int64_t start = 0, int64_t end = -1) const;
    Tensor permute(const std::vector<int64_t>& dims) const;
    Tensor transpose(int64_t a, int64_t b) const;
    Tensor t() const { return transpose(-2, -1); }
    Tensor slice(int64_t dim, int64_t start, int64_t end, int64_t step = 1) const;
    Tensor select(int64_t dim, int64_t index) const;
    Tensor narrow(int64_t dim, int64_t start, int64_t length) const { return slice(dim, start, start + length); }
    Tensor unsqueeze(int64_t dim) const;
    Tensor squeeze(int64_t dim) const;
    Tensor expand(const Shape& shape) const;

    // ---- math (see ops.hpp for the full functional API) ------------------
    Tensor operator-() const;
    Tensor matmul(const Tensor& other) const;
    Tensor sum(std::vector<int64_t> dims = {}, bool keepdim = false) const;
    Tensor mean(std::vector<int64_t> dims = {}, bool keepdim = false) const;

private:
    std::shared_ptr<TensorImpl> impl_;
};

Tensor operator+(const Tensor& a, const Tensor& b);
Tensor operator-(const Tensor& a, const Tensor& b);
Tensor operator*(const Tensor& a, const Tensor& b);
Tensor operator/(const Tensor& a, const Tensor& b);
Tensor operator+(const Tensor& a, double b);
Tensor operator-(const Tensor& a, double b);
Tensor operator*(const Tensor& a, double b);
Tensor operator/(const Tensor& a, double b);
inline Tensor operator+(double a, const Tensor& b) { return b + a; }
inline Tensor operator*(double a, const Tensor& b) { return b * a; }

// ---- factories -------------------------------------------------------------
struct TensorOptions {
    DType dtype = DType::F32;
    Device device = Device();
    bool device_set = false;
    bool dtype_set = false;
    bool requires_grad = false;
    TensorOptions() = default;
    TensorOptions(DType d) : dtype(d), dtype_set(true) {}
    TensorOptions(const Device& dev) : device(dev), device_set(true) {}
    TensorOptions& with_dtype(DType d) { dtype = d; dtype_set = true; return *this; }
    TensorOptions& with_device(const Device& d) { device = d; device_set = true; return *this; }
    TensorOptions& with_grad(bool g = true) { requires_grad = g; return *this; }
    Device resolved_device() const;
};

Tensor empty(const Shape& shape, const TensorOptions& options = {});
Tensor zeros(const Shape& shape, const TensorOptions& options = {});
Tensor ones(const Shape& shape, const TensorOptions& options = {});
Tensor full(const Shape& shape, double value, const TensorOptions& options = {});
Tensor arange(int64_t start, int64_t end, const TensorOptions& options = {});
Tensor randn(const Shape& shape, const TensorOptions& options = {}, Rng* rng = nullptr);
Tensor rand(const Shape& shape, const TensorOptions& options = {}, Rng* rng = nullptr);
Tensor from_data(const void* data, const Shape& shape, DType dtype, const TensorOptions& options = {});
template <class T>
Tensor from_vector(const std::vector<T>& values, const Shape& shape, const TensorOptions& options = {});
Tensor scalar_tensor(double value, const TensorOptions& options = {});

// Internal: build a tensor/view over existing storage.
Tensor make_tensor(std::shared_ptr<Storage> storage, Shape shape, Shape strides, int64_t offset, DType dtype);
std::shared_ptr<Storage> allocate_storage(const Device& device, size_t bytes);

}  // namespace bc
