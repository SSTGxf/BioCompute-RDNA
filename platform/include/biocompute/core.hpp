// BioCompute Platform — core types shared by every module.
// SPDX-License-Identifier: same terms as the BioCompute-RDNA repository.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#define BIOCOMPUTE_VERSION_MAJOR 0
#define BIOCOMPUTE_VERSION_MINOR 9
#define BIOCOMPUTE_VERSION_PATCH 7
#define BIOCOMPUTE_VERSION_STRING "0.9.7-dev"
// Bumped whenever the C ABI in biocompute.h changes incompatibly.
#define BIOCOMPUTE_ABI_VERSION 1
// Native checkpoint container format (see checkpoint.hpp).
#define BIOCOMPUTE_CHECKPOINT_FORMAT 1

namespace bc {

constexpr const char* kVersion = BIOCOMPUTE_VERSION_STRING;
constexpr int kAbiVersion = BIOCOMPUTE_ABI_VERSION;

enum class ErrorCode : int {
    Ok = 0,
    InvalidArgument = 1,
    ShapeMismatch = 2,
    DTypeMismatch = 3,
    DeviceMismatch = 4,
    Unsupported = 5,
    OutOfMemory = 6,
    DeviceLost = 7,
    Io = 8,
    Internal = 9,
    Interrupted = 10,
    VersionMismatch = 11,
};

const char* error_code_name(ErrorCode code);

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}
    ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

[[noreturn]] void fail(ErrorCode code, const std::string& message);

#define BC_CHECK(cond, code, msg)                                   \
    do {                                                            \
        if (!(cond)) ::bc::fail(::bc::ErrorCode::code, (msg));      \
    } while (0)

// Element types. Values are part of the C ABI; append only.
enum class DType : uint8_t { F32 = 0, F16 = 1, F64 = 2, I32 = 3, I8 = 4 };

size_t dtype_size(DType t);
const char* dtype_name(DType t);
DType dtype_from_name(const std::string& name);
bool is_floating(DType t);

using Shape = std::vector<int64_t>;

int64_t numel(const Shape& shape);
Shape contiguous_strides(const Shape& shape);
std::string shape_str(const Shape& shape);
Shape broadcast_shapes(const Shape& a, const Shape& b);
int64_t normalize_dim(int64_t dim, int64_t rank);

uint16_t float_to_half(float value);
float half_to_float(uint16_t value);

// Deterministic counter-based hash shared bit-for-bit by CPU and Vulkan
// dropout kernels, so both backends produce identical masks.
inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
inline bool dropout_keep(uint32_t seed, uint32_t index, float p) {
    uint32_t h = hash_u32(seed ^ hash_u32(index + 0x9e3779b9U));
    float u = float(h >> 8) * (1.0f / 16777216.0f);
    return u >= p;
}

// Operation attributes: small typed key/value map.
using AttrValue = std::variant<int64_t, double, std::vector<int64_t>, std::string>;

class Attrs {
public:
    Attrs() = default;
    Attrs& i(const std::string& key, int64_t v) { values_[key] = v; return *this; }
    Attrs& f(const std::string& key, double v) { values_[key] = v; return *this; }
    Attrs& ints(const std::string& key, std::vector<int64_t> v) { values_[key] = std::move(v); return *this; }
    Attrs& s(const std::string& key, std::string v) { values_[key] = std::move(v); return *this; }

    bool has(const std::string& key) const { return values_.count(key) != 0; }
    int64_t get_int(const std::string& key) const;
    int64_t get_int(const std::string& key, int64_t fallback) const;
    double get_float(const std::string& key) const;
    double get_float(const std::string& key, double fallback) const;
    std::vector<int64_t> get_ints(const std::string& key) const;
    std::string get_string(const std::string& key, const std::string& fallback = "") const;
    const std::map<std::string, AttrValue>& items() const { return values_; }

    // Text form: key=value;key=value. Lists use [1,2,3]; strings use "quotes".
    std::string to_string() const;
    static Attrs parse(const std::string& text);

private:
    std::map<std::string, AttrValue> values_;
};

// Minimal JSON string escaping helper used by diagnostics exporters.
std::string json_escape(const std::string& text);

}  // namespace bc
