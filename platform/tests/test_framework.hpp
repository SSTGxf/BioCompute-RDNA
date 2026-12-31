// Minimal self-registering test framework (no external dependencies).
#pragma once

#include "biocompute/biocompute.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace bctest {

struct Context {
    bc::Device device;
    std::string name;
};

using TestFn = std::function<void(Context&)>;

inline std::map<std::string, TestFn>& tests() {
    static std::map<std::string, TestFn> t;
    return t;
}

struct Register {
    Register(const char* name, TestFn fn) { tests()[name] = std::move(fn); }
};

struct Skip {
    std::string reason;
};

#define BC_TEST(name)                                                       \
    static void name(bctest::Context&);                                     \
    static bctest::Register reg_##name(#name, name);                        \
    static void name(bctest::Context& ctx)

#define EXPECT(cond)                                                                                    \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::ostringstream _o;                                                                      \
            _o << __FILE__ << ":" << __LINE__ << ": expectation failed: " #cond;                         \
            throw std::runtime_error(_o.str());                                                         \
        }                                                                                               \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                          \
    do {                                                                                                \
        double _a = double(a), _b = double(b);                                                          \
        if (!(std::abs(_a - _b) <= (tol))) {                                                            \
            std::ostringstream _o;                                                                      \
            _o << __FILE__ << ":" << __LINE__ << ": " #a " = " << _a << " vs " #b " = " << _b            \
               << " (tol " << (tol) << ")";                                                             \
            throw std::runtime_error(_o.str());                                                         \
        }                                                                                               \
    } while (0)

#define EXPECT_THROWS(expr, errcode)                                                                       \
    do {                                                                                                \
        bool _thrown = false;                                                                           \
        try {                                                                                           \
            (void)(expr);                                                                               \
        } catch (const bc::Error& _e) {                                                                 \
            _thrown = _e.code() == bc::ErrorCode::errcode;                                                 \
            if (!_thrown) throw std::runtime_error(std::string("wrong error code: ") + _e.what());      \
        }                                                                                               \
        if (!_thrown) throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                                               ": expected " #errcode " from " #expr);                     \
    } while (0)

// Max |a-b| / (atol + rtol*|b|) style comparison against a host reference.
inline void expect_close(const std::vector<double>& got, const std::vector<double>& ref, double atol, double rtol,
                         const std::string& what) {
    if (got.size() != ref.size())
        throw std::runtime_error(what + ": size " + std::to_string(got.size()) + " vs " + std::to_string(ref.size()));
    for (size_t i = 0; i < got.size(); ++i) {
        double err = std::abs(got[i] - ref[i]);
        bool both_nan = std::isnan(got[i]) && std::isnan(ref[i]);
        bool same_inf = std::isinf(got[i]) && got[i] == ref[i];
        if (!(both_nan || same_inf || err <= atol + rtol * std::abs(ref[i]))) {
            std::ostringstream o;
            o << what << ": element " << i << " got " << got[i] << " expected " << ref[i] << " (atol " << atol
              << ", rtol " << rtol << ")";
            throw std::runtime_error(o.str());
        }
    }
}

inline void expect_close(const bc::Tensor& got, const std::vector<double>& ref, double atol, double rtol,
                         const std::string& what) {
    expect_close(got.to_vector<double>(), ref, atol, rtol, what);
}

inline void expect_close(const bc::Tensor& got, const bc::Tensor& ref, double atol, double rtol, const std::string& what) {
    if (got.shape() != ref.shape())
        throw std::runtime_error(what + ": shape " + bc::shape_str(got.shape()) + " vs " + bc::shape_str(ref.shape()));
    expect_close(got.to_vector<double>(), ref.to_vector<double>(), atol, rtol, what);
}

inline std::vector<float> random_values(size_t n, uint64_t seed, float lo = -1, float hi = 1) {
    bc::Rng r(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = lo + (hi - lo) * r.uniform();
    return v;
}

inline std::vector<double> to_double(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

}  // namespace bctest
