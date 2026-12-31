// Minimal JSON value for configuration files, checkpoint headers and metrics.
#pragma once

#include "biocompute/core.hpp"

namespace bc {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : type_(Type::Bool), bool_(b) {}
    Json(int v) : type_(Type::Number), num_(double(v)) {}
    Json(int64_t v) : type_(Type::Number), num_(double(v)) {}
    Json(uint64_t v) : type_(Type::Number), num_(double(v)) {}
    Json(double v) : type_(Type::Number), num_(v) {}
    Json(const char* s) : type_(Type::String), str_(s) {}
    Json(std::string s) : type_(Type::String), str_(std::move(s)) {}
    static Json array() { Json j; j.type_ = Type::Array; return j; }
    static Json object() { Json j; j.type_ = Type::Object; return j; }

    static Json parse(const std::string& text);
    std::string dump() const;

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }

    bool as_bool() const;
    double as_number() const;
    int64_t as_int() const;
    const std::string& as_string() const;

    // Arrays
    size_t size() const;
    const Json& operator[](size_t i) const;
    Json& push_back(Json v);
    // Objects (insertion order preserved)
    bool contains(const std::string& key) const;
    const Json& operator[](const std::string& key) const;
    Json& operator[](const std::string& key);
    const std::vector<std::pair<std::string, Json>>& items() const { return obj_; }

    double get(const std::string& key, double fallback) const;
    int64_t get_int(const std::string& key, int64_t fallback) const;
    std::string get(const std::string& key, const std::string& fallback) const;
    bool get_bool(const std::string& key, bool fallback) const;

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0;
    std::string str_;
    std::vector<Json> arr_;
    std::vector<std::pair<std::string, Json>> obj_;
};

}  // namespace bc
