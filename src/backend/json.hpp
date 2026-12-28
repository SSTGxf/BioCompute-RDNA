// Minimal JSON writer for machine-readable results (no dependency).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace bc {

class Json {
public:
    Json& begin_object() { sep(); out_ << '{'; first_.push_back(true); return *this; }
    Json& end_object() { out_ << '}'; first_.pop_back(); return *this; }
    Json& begin_array() { sep(); out_ << '['; first_.push_back(true); return *this; }
    Json& end_array() { out_ << ']'; first_.pop_back(); return *this; }
    Json& key(const std::string& k) { sep(); str(k); out_ << ':'; pendingKey_ = true; return *this; }
    Json& value(const std::string& s) { sep(); str(s); return *this; }
    Json& value(const char* s) { return value(std::string(s)); }
    Json& value(bool b) { sep(); out_ << (b ? "true" : "false"); return *this; }
    Json& value(double d) {
        sep();
        if (!std::isfinite(d)) { out_ << "null"; return *this; }
        char b[40]; std::snprintf(b, sizeof b, "%.9g", d); out_ << b; return *this;
    }
    Json& value(uint64_t v) { sep(); out_ << v; return *this; }
    Json& value(int64_t v) { sep(); out_ << v; return *this; }
    Json& value(uint32_t v) { return value(uint64_t(v)); }
    Json& value(int v) { return value(int64_t(v)); }
    Json& null() { sep(); out_ << "null"; return *this; }
    template <class T> Json& kv(const std::string& k, const T& v) { key(k); return value(v); }
    std::string str() const { return out_.str(); }
private:
    void sep() {
        if (pendingKey_) { pendingKey_ = false; return; }
        if (!first_.empty()) { if (!first_.back()) out_ << ','; first_.back() = false; }
    }
    void str(const std::string& s) {
        out_ << '"';
        for (unsigned char c : s) {
            switch (c) {
            case '"': out_ << "\\\""; break;
            case '\\': out_ << "\\\\"; break;
            case '\n': out_ << "\\n"; break;
            case '\r': out_ << "\\r"; break;
            case '\t': out_ << "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out_ << b; }
                else out_ << c;
            }
        }
        out_ << '"';
    }
    std::ostringstream out_;
    std::vector<bool> first_;
    bool pendingKey_ = false;
};

}  // namespace bc
