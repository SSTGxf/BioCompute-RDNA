#include "biocompute/core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace bc {

const char* error_code_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::Ok: return "ok";
        case ErrorCode::InvalidArgument: return "invalid_argument";
        case ErrorCode::ShapeMismatch: return "shape_mismatch";
        case ErrorCode::DTypeMismatch: return "dtype_mismatch";
        case ErrorCode::DeviceMismatch: return "device_mismatch";
        case ErrorCode::Unsupported: return "unsupported";
        case ErrorCode::OutOfMemory: return "out_of_memory";
        case ErrorCode::DeviceLost: return "device_lost";
        case ErrorCode::Io: return "io";
        case ErrorCode::Internal: return "internal";
        case ErrorCode::Interrupted: return "interrupted";
        case ErrorCode::VersionMismatch: return "version_mismatch";
    }
    return "unknown";
}

void fail(ErrorCode code, const std::string& message) { throw Error(code, message); }

size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::F64: return 8;
        case DType::I32: return 4;
        case DType::I8: return 1;
    }
    fail(ErrorCode::InvalidArgument, "unknown dtype");
}

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "float32";
        case DType::F16: return "float16";
        case DType::F64: return "float64";
        case DType::I32: return "int32";
        case DType::I8: return "int8";
    }
    return "unknown";
}

DType dtype_from_name(const std::string& name) {
    if (name == "float32" || name == "f32" || name == "float") return DType::F32;
    if (name == "float16" || name == "f16" || name == "half") return DType::F16;
    if (name == "float64" || name == "f64" || name == "double") return DType::F64;
    if (name == "int32" || name == "i32" || name == "int") return DType::I32;
    if (name == "int8" || name == "i8") return DType::I8;
    fail(ErrorCode::InvalidArgument, "unknown dtype name: " + name);
}

bool is_floating(DType t) { return t == DType::F32 || t == DType::F16 || t == DType::F64; }

int64_t numel(const Shape& shape) {
    int64_t n = 1;
    for (auto d : shape) {
        BC_CHECK(d >= 0, InvalidArgument, "negative dimension in shape " + shape_str(shape));
        n *= d;
    }
    return n;
}

Shape contiguous_strides(const Shape& shape) {
    Shape s(shape.size());
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        s[i] = acc;
        acc *= std::max<int64_t>(shape[i], 1);
    }
    return s;
}

std::string shape_str(const Shape& shape) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < shape.size(); ++i) o << (i ? ", " : "") << shape[i];
    o << "]";
    return o.str();
}

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    size_t rank = std::max(a.size(), b.size());
    Shape out(rank);
    for (size_t i = 0; i < rank; ++i) {
        int64_t da = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        int64_t db = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        BC_CHECK(da == db || da == 1 || db == 1, ShapeMismatch,
                 "shapes " + shape_str(a) + " and " + shape_str(b) + " are not broadcastable");
        out[i] = da == 1 ? db : da;
    }
    return out;
}

int64_t normalize_dim(int64_t dim, int64_t rank) {
    int64_t r = std::max<int64_t>(rank, 1);
    if (dim < 0) dim += r;
    BC_CHECK(dim >= 0 && dim < r, InvalidArgument,
             "dimension " + std::to_string(dim) + " out of range for rank " + std::to_string(rank));
    return dim;
}

uint16_t float_to_half(float value) {
    uint32_t x;
    std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007fffffu;
    int32_t exp = int32_t((x >> 23) & 0xff);
    if (exp == 0xff) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int32_t e = exp - 127 + 15;
    if (e >= 0x1f) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return uint16_t(sign | half);
    }
    uint32_t half = sign | (uint32_t(e) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;  // round to nearest even
    return uint16_t(half);
}

float half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -1;
            do { ++e; mant <<= 1; } while (!(mant & 0x400u));
            out = sign | (uint32_t(127 - 15 - e) << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// ---- Attrs -----------------------------------------------------------------
namespace {
const AttrValue& lookup(const std::map<std::string, AttrValue>& m, const std::string& key) {
    auto it = m.find(key);
    BC_CHECK(it != m.end(), InvalidArgument, "missing attribute '" + key + "'");
    return it->second;
}
}  // namespace

int64_t Attrs::get_int(const std::string& key) const {
    const auto& v = lookup(values_, key);
    if (auto p = std::get_if<int64_t>(&v)) return *p;
    if (auto p = std::get_if<double>(&v)) {
        BC_CHECK(std::floor(*p) == *p, InvalidArgument, "attribute '" + key + "' is not an integer");
        return int64_t(*p);
    }
    fail(ErrorCode::InvalidArgument, "attribute '" + key + "' is not an integer");
}

int64_t Attrs::get_int(const std::string& key, int64_t fallback) const {
    return has(key) ? get_int(key) : fallback;
}

double Attrs::get_float(const std::string& key) const {
    const auto& v = lookup(values_, key);
    if (auto p = std::get_if<double>(&v)) return *p;
    if (auto p = std::get_if<int64_t>(&v)) return double(*p);
    fail(ErrorCode::InvalidArgument, "attribute '" + key + "' is not numeric");
}

double Attrs::get_float(const std::string& key, double fallback) const {
    return has(key) ? get_float(key) : fallback;
}

std::vector<int64_t> Attrs::get_ints(const std::string& key) const {
    const auto& v = lookup(values_, key);
    if (auto p = std::get_if<std::vector<int64_t>>(&v)) return *p;
    if (auto p = std::get_if<int64_t>(&v)) return {*p};
    fail(ErrorCode::InvalidArgument, "attribute '" + key + "' is not an integer list");
}

std::string Attrs::get_string(const std::string& key, const std::string& fallback) const {
    auto it = values_.find(key);
    if (it == values_.end()) return fallback;
    if (auto p = std::get_if<std::string>(&it->second)) return *p;
    fail(ErrorCode::InvalidArgument, "attribute '" + key + "' is not a string");
}

std::string Attrs::to_string() const {
    std::ostringstream o;
    o.precision(17);
    bool first = true;
    for (const auto& [k, v] : values_) {
        if (!first) o << ";";
        first = false;
        o << k << "=";
        if (auto p = std::get_if<int64_t>(&v)) o << *p;
        else if (auto p = std::get_if<double>(&v)) {
            if (std::isfinite(*p) && std::floor(*p) == *p && std::abs(*p) < 1e15) o << *p << ".0";
            else o << *p;
        } else if (auto p = std::get_if<std::vector<int64_t>>(&v)) {
            o << "[";
            for (size_t i = 0; i < p->size(); ++i) o << (i ? "," : "") << (*p)[i];
            o << "]";
        } else {
            o << "\"" << std::get<std::string>(v) << "\"";
        }
    }
    return o.str();
}

Attrs Attrs::parse(const std::string& text) {
    Attrs a;
    size_t i = 0;
    auto skip = [&] { while (i < text.size() && (text[i] == ' ' || text[i] == ';' || text[i] == ',')) ++i; };
    while (true) {
        skip();
        if (i >= text.size()) break;
        size_t eq = text.find('=', i);
        BC_CHECK(eq != std::string::npos, InvalidArgument, "malformed attribute text: " + text);
        std::string key = text.substr(i, eq - i);
        while (!key.empty() && key.back() == ' ') key.pop_back();
        i = eq + 1;
        while (i < text.size() && text[i] == ' ') ++i;
        BC_CHECK(i < text.size(), InvalidArgument, "missing value for attribute " + key);
        if (text[i] == '"') {
            size_t end = text.find('"', i + 1);
            BC_CHECK(end != std::string::npos, InvalidArgument, "unterminated string attribute " + key);
            a.s(key, text.substr(i + 1, end - i - 1));
            i = end + 1;
        } else if (text[i] == '[') {
            size_t end = text.find(']', i);
            BC_CHECK(end != std::string::npos, InvalidArgument, "unterminated list attribute " + key);
            std::vector<int64_t> list;
            std::string body = text.substr(i + 1, end - i - 1);
            std::stringstream ss(body);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (item.find_first_not_of(' ') == std::string::npos) continue;
                list.push_back(std::stoll(item));
            }
            a.ints(key, list);
            i = end + 1;
        } else {
            size_t end = i;
            while (end < text.size() && text[end] != ';' && text[end] != ',') ++end;
            std::string tok = text.substr(i, end - i);
            while (!tok.empty() && tok.back() == ' ') tok.pop_back();
            bool is_float = tok.find_first_of(".eEn") != std::string::npos &&
                            tok.find_first_not_of("0123456789+-") != std::string::npos;
            if (tok == "true") a.i(key, 1);
            else if (tok == "false") a.i(key, 0);
            else if (is_float) a.f(key, std::stod(tok));
            else {
                size_t used = 0;
                long long v = std::stoll(tok, &used);
                BC_CHECK(used == tok.size(), InvalidArgument, "bad attribute value '" + tok + "'");
                a.i(key, v);
            }
            i = end;
        }
    }
    return a;
}

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += char(c);
                }
        }
    }
    return out;
}

}  // namespace bc
