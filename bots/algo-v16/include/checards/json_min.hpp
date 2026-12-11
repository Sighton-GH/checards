#pragma once
// =============================================================================
// json_min.hpp — a deliberately tiny JSON reader/escaper (no dependencies).
//
// Only what the TS-engine bridge needs: parse the bridge's one-line replies and
// escape strings when building requests. Strict: rejects trailing garbage,
// unterminated strings, bad escapes and absurd nesting instead of guessing.
// Numbers are stored as double (every number on the wire is a small integer or
// a score well inside double's exact-integer range).
// =============================================================================

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace checards {
namespace json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    bool isNull() const { return type == Type::Null; }
    bool isArray() const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }
    bool isString() const { return type == Type::String; }
    bool isNumber() const { return type == Type::Number; }
    bool isBool() const { return type == Type::Bool; }

    // nullptr if this is not an object or the key is absent. First match wins.
    const Value* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    bool has(const std::string& key) const { return find(key) != nullptr; }

    bool asBool(bool def = false) const { return type == Type::Bool ? b : def; }
    double asNumber(double def = 0.0) const { return type == Type::Number ? num : def; }
    int asInt(int def = 0) const { return type == Type::Number ? static_cast<int>(num) : def; }
    std::string asString(const std::string& def = "") const { return type == Type::String ? str : def; }

    // Convenience lookups with defaults (absent key / wrong type -> default).
    bool getBool(const std::string& key, bool def = false) const { auto* v = find(key); return v ? v->asBool(def) : def; }
    int getInt(const std::string& key, int def = 0) const { auto* v = find(key); return v ? v->asInt(def) : def; }
    double getNumber(const std::string& key, double def = 0.0) const { auto* v = find(key); return v ? v->asNumber(def) : def; }
    std::string getString(const std::string& key, const std::string& def = "") const { auto* v = find(key); return v ? v->asString(def) : def; }

    size_t size() const { return type == Type::Array ? arr.size() : (type == Type::Object ? obj.size() : 0); }
    const Value& operator[](size_t i) const { return arr[i]; }
};

namespace detail {

struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    explicit Parser(const std::string& text) : s(text) {}

    bool fail(const char* msg) {
        if (err.empty()) err = std::string(msg) + " at offset " + std::to_string(i);
        return false;
    }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }
    bool eat(char c) { if (i < s.size() && s[i] == c) { i++; return true; } return false; }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out.push_back(static_cast<char>(cp));
        else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool hex4(unsigned& out) {
        if (i + 4 > s.size()) return fail("truncated \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else return fail("bad hex digit in \\u escape");
        }
        out = v;
        return true;
    }

    bool parseString(std::string& out) {
        if (!eat('"')) return fail("expected '\"'");
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("raw control character in string");
            if (c != '\\') { out.push_back(c); continue; }
            if (i >= s.size()) return fail("dangling backslash");
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) { // high surrogate: needs a following low surrogate
                        if (i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            unsigned lo = 0;
                            if (!hex4(lo)) return false;
                            if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else return fail("lone high surrogate");
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) return fail("lone low surrogate");
                    appendUtf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    bool parseValue(Value& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (i >= s.size()) return fail("unexpected end of input");
        char c = s[i];
        if (c == '{') {
            i++;
            v.type = Value::Type::Object;
            ws();
            if (eat('}')) return true;
            while (true) {
                ws();
                std::string key;
                if (!parseString(key)) return false;
                ws();
                if (!eat(':')) return fail("expected ':'");
                Value child;
                if (!parseValue(child, depth + 1)) return false;
                v.obj.emplace_back(std::move(key), std::move(child));
                ws();
                if (eat(',')) continue;
                if (eat('}')) return true;
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            i++;
            v.type = Value::Type::Array;
            ws();
            if (eat(']')) return true;
            while (true) {
                Value child;
                if (!parseValue(child, depth + 1)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (eat(',')) continue;
                if (eat(']')) return true;
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Value::Type::String; return parseString(v.str); }
        if (s.compare(i, 4, "true") == 0) { i += 4; v.type = Value::Type::Bool; v.b = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; v.type = Value::Type::Bool; v.b = false; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; v.type = Value::Type::Null; return true; }
        // number
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* begin = s.c_str() + i;
            char* end = nullptr;
            double d = std::strtod(begin, &end);
            if (end == begin) return fail("bad number");
            i += static_cast<size_t>(end - begin);
            v.type = Value::Type::Number;
            v.num = d;
            return true;
        }
        return fail("unexpected character");
    }
};

} // namespace detail

// Parses a complete JSON document. Returns false (and fills *err) on any error,
// including trailing non-whitespace after the value.
inline bool parse(const std::string& text, Value& out, std::string* err = nullptr) {
    detail::Parser p(text);
    out = Value{};
    bool ok = p.parseValue(out, 0);
    if (ok) {
        p.ws();
        if (p.i != text.size()) { ok = false; p.fail("trailing characters after JSON value"); }
    }
    if (!ok && err) *err = p.err;
    return ok;
}

// Returns `s` as a quoted JSON string literal.
inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static const char* hexd = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hexd[c >> 4]);
                    out.push_back(hexd[c & 0xF]);
                } else out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

} // namespace json
} // namespace checards
