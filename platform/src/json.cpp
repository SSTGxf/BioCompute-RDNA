#include "biocompute/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace bc {

namespace {

struct Parser {
    const std::string& s;
    size_t i = 0;

    [[noreturn]] void error(const std::string& what) {
        fail(ErrorCode::InvalidArgument, "JSON parse error at offset " + std::to_string(i) + ": " + what);
    }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    bool match(const char* lit) {
        size_t n = std::char_traits<char>::length(lit);
        if (s.compare(i, n, lit) == 0) {
            i += n;
            return true;
        }
        return false;
    }
    static void utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) { out += char(0xc0 | (cp >> 6)); out += char(0x80 | (cp & 0x3f)); }
        else if (cp < 0x10000) { out += char(0xe0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3f)); out += char(0x80 | (cp & 0x3f)); }
        else { out += char(0xf0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3f)); out += char(0x80 | ((cp >> 6) & 0x3f)); out += char(0x80 | (cp & 0x3f)); }
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) error("truncated \\u escape");
        uint32_t v = uint32_t(std::strtoul(s.substr(i, 4).c_str(), nullptr, 16));
        i += 4;
        return v;
    }
    std::string string() {
        if (s[i] != '"') error("expected string");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) error("truncated escape");
            char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp < 0xdc00 && s.compare(i, 2, "\\u") == 0) {
                        i += 2;
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: error("bad escape");
            }
        }
        if (i >= s.size()) error("unterminated string");
        ++i;
        return out;
    }
    Json value(int depth) {
        if (depth > 256) error("nesting too deep");
        ws();
        if (i >= s.size()) error("unexpected end");
        char c = s[i];
        if (c == '{') {
            ++i;
            Json o = Json::object();
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return o; }
            while (true) {
                ws();
                std::string k = string();
                ws();
                if (i >= s.size() || s[i] != ':') error("expected ':'");
                ++i;
                o[k] = value(depth + 1);
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return o; }
                error("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i;
            Json a = Json::array();
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return a; }
            while (true) {
                a.push_back(value(depth + 1));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return a; }
                error("expected ',' or ']'");
            }
        }
        if (c == '"') return Json(string());
        if (match("true")) return Json(true);
        if (match("false")) return Json(false);
        if (match("null")) return Json();
        if (match("NaN")) return Json(std::nan(""));
        if (match("Infinity")) return Json(HUGE_VAL);
        if (match("-Infinity")) return Json(-HUGE_VAL);
        const char* start = s.c_str() + i;
        char* end = nullptr;
        double v = std::strtod(start, &end);
        if (end == start) error("unexpected character");
        i += size_t(end - start);
        return Json(v);
    }
};

void dump_to(const Json& j, std::ostringstream& o) {
    switch (j.type()) {
        case Json::Type::Null: o << "null"; break;
        case Json::Type::Bool: o << (j.as_bool() ? "true" : "false"); break;
        case Json::Type::Number: {
            double v = j.as_number();
            if (std::isnan(v)) o << "NaN";
            else if (std::isinf(v)) o << (v > 0 ? "Infinity" : "-Infinity");
            else if (std::floor(v) == v && std::abs(v) < 9.007199254740992e15) o << int64_t(v);
            else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.17g", v);
                o << buf;
            }
            break;
        }
        case Json::Type::String: o << "\"" << json_escape(j.as_string()) << "\""; break;
        case Json::Type::Array:
            o << "[";
            for (size_t k = 0; k < j.size(); ++k) {
                if (k) o << ",";
                dump_to(j[k], o);
            }
            o << "]";
            break;
        case Json::Type::Object: {
            o << "{";
            bool first = true;
            for (const auto& [k, v] : j.items()) {
                if (!first) o << ",";
                first = false;
                o << "\"" << json_escape(k) << "\":";
                dump_to(v, o);
            }
            o << "}";
            break;
        }
    }
}

const Json& null_json() {
    static Json n;
    return n;
}

}  // namespace

Json Json::parse(const std::string& text) {
    Parser p{text};
    Json v = p.value(0);
    p.ws();
    if (p.i != text.size()) p.error("trailing characters");
    return v;
}

std::string Json::dump() const {
    std::ostringstream o;
    dump_to(*this, o);
    return o.str();
}

bool Json::as_bool() const {
    BC_CHECK(type_ == Type::Bool, InvalidArgument, "JSON value is not a boolean");
    return bool_;
}
double Json::as_number() const {
    BC_CHECK(type_ == Type::Number, InvalidArgument, "JSON value is not a number");
    return num_;
}
int64_t Json::as_int() const { return int64_t(std::llround(as_number())); }
const std::string& Json::as_string() const {
    BC_CHECK(type_ == Type::String, InvalidArgument, "JSON value is not a string");
    return str_;
}
size_t Json::size() const { return type_ == Type::Array ? arr_.size() : type_ == Type::Object ? obj_.size() : 0; }
const Json& Json::operator[](size_t i) const {
    BC_CHECK(type_ == Type::Array && i < arr_.size(), InvalidArgument, "JSON array index out of range");
    return arr_[i];
}
Json& Json::push_back(Json v) {
    if (type_ == Type::Null) type_ = Type::Array;
    BC_CHECK(type_ == Type::Array, InvalidArgument, "JSON value is not an array");
    arr_.push_back(std::move(v));
    return arr_.back();
}
bool Json::contains(const std::string& key) const {
    if (type_ != Type::Object) return false;
    for (const auto& [k, v] : obj_)
        if (k == key) return true;
    return false;
}
const Json& Json::operator[](const std::string& key) const {
    if (type_ == Type::Object)
        for (const auto& [k, v] : obj_)
            if (k == key) return v;
    return null_json();
}
Json& Json::operator[](const std::string& key) {
    if (type_ == Type::Null) type_ = Type::Object;
    BC_CHECK(type_ == Type::Object, InvalidArgument, "JSON value is not an object");
    for (auto& [k, v] : obj_)
        if (k == key) return v;
    obj_.emplace_back(key, Json());
    return obj_.back().second;
}
double Json::get(const std::string& key, double fallback) const {
    const Json& v = (*this)[key];
    return v.is_number() ? v.num_ : fallback;
}
int64_t Json::get_int(const std::string& key, int64_t fallback) const {
    const Json& v = (*this)[key];
    return v.is_number() ? v.as_int() : fallback;
}
std::string Json::get(const std::string& key, const std::string& fallback) const {
    const Json& v = (*this)[key];
    return v.is_string() ? v.str_ : fallback;
}
bool Json::get_bool(const std::string& key, bool fallback) const {
    const Json& v = (*this)[key];
    if (v.type_ == Type::Bool) return v.bool_;
    if (v.is_number()) return v.num_ != 0;
    return fallback;
}

}  // namespace bc
