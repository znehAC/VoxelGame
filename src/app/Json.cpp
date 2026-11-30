// ara-engine: minimal strict JSON value, parser and compact writer

#include "app/Json.h"

#include "core/Base.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace ara::json {

Value Value::makeNull() { return {}; }

Value Value::makeBool(bool value) {
    Value v;
    v.type = Type::Bool;
    v.boolean = value;
    return v;
}

Value Value::makeNumber(std::string literal) {
    Value v;
    v.type = Type::Number;
    v.text = std::move(literal);
    return v;
}

Value Value::makeString(std::string value) {
    Value v;
    v.type = Type::String;
    v.text = std::move(value);
    return v;
}

Value Value::makeArray() {
    Value v;
    v.type = Type::Array;
    return v;
}

Value Value::makeObject() {
    Value v;
    v.type = Type::Object;
    return v;
}

const Value *Value::find(std::string_view key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    for (const auto &[name, member] : object) {
        if (name == key) {
            return &member;
        }
    }
    return nullptr;
}

bool Value::asDouble(double &out) const {
    if (type != Type::Number) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

bool Value::asInt(std::int64_t &out) const {
    double parsed = 0.0;
    if (!asDouble(parsed) || parsed != std::trunc(parsed)) {
        return false;
    }
    // 2^63 is exactly representable as a double; the valid range is [-2^63, 2^63).
    if (parsed < -9223372036854775808.0 || parsed >= 9223372036854775808.0) {
        return false;
    }
    out = static_cast<std::int64_t>(parsed);
    return true;
}

namespace {

constexpr int kMaxDepth = 64;

class Parser {
  public:
    explicit Parser(std::string_view input) : m_input(input) {}

    bool run(Value &out) {
        skipWhitespace();
        if (!parseValue(out, 0)) {
            return false;
        }
        skipWhitespace();
        if (m_pos != m_input.size()) {
            return fail("trailing characters after the JSON value");
        }
        return true;
    }

    [[nodiscard]] const std::string &error() const { return m_error; }

  private:
    bool fail(std::string message) {
        if (m_error.empty()) {
            m_error = std::move(message);
        }
        return false;
    }

    void skipWhitespace() {
        while (m_pos < m_input.size()) {
            const char c = m_input[m_pos];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                break;
            }
            ++m_pos;
        }
    }

    bool consume(char expected) {
        if (m_pos >= m_input.size() || m_input[m_pos] != expected) {
            return false;
        }
        ++m_pos;
        return true;
    }

    bool parseValue(Value &out, int depth) {
        if (depth > kMaxDepth) {
            return fail("JSON nesting is too deep");
        }
        if (m_pos >= m_input.size()) {
            return fail("unexpected end of input");
        }
        const char c = m_input[m_pos];
        switch (c) {
        case '{':
            return parseObject(out, depth);
        case '[':
            return parseArray(out, depth);
        case '"':
            out = Value::makeString({});
            return parseString(out.text);
        case 't':
            out = Value::makeBool(true);
            return parseLiteral("true");
        case 'f':
            out = Value::makeBool(false);
            return parseLiteral("false");
        case 'n':
            out = Value::makeNull();
            return parseLiteral("null");
        default:
            if (c == '-' || (c >= '0' && c <= '9')) {
                return parseNumber(out);
            }
            return fail("unexpected character in JSON value");
        }
    }

    bool parseLiteral(std::string_view literal) {
        if (m_input.substr(m_pos, literal.size()) != literal) {
            return fail("invalid JSON literal");
        }
        m_pos += literal.size();
        return true;
    }

    bool parseObject(Value &out, int depth) {
        out = Value::makeObject();
        ++m_pos; // '{'
        skipWhitespace();
        if (consume('}')) {
            return true;
        }
        for (;;) {
            skipWhitespace();
            if (m_pos >= m_input.size() || m_input[m_pos] != '"') {
                return fail("expected an object key");
            }
            std::string key;
            if (!parseString(key)) {
                return false;
            }
            for (const auto &[existing, unused] : out.object) {
                (void)unused;
                if (existing == key) {
                    return fail("duplicate object key '" + key + "'");
                }
            }
            skipWhitespace();
            if (!consume(':')) {
                return fail("expected ':' after an object key");
            }
            skipWhitespace();
            Value member;
            if (!parseValue(member, depth + 1)) {
                return false;
            }
            out.object.emplace_back(std::move(key), std::move(member));
            skipWhitespace();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                return true;
            }
            return fail("expected ',' or '}' in an object");
        }
    }

    bool parseArray(Value &out, int depth) {
        out = Value::makeArray();
        ++m_pos; // '['
        skipWhitespace();
        if (consume(']')) {
            return true;
        }
        for (;;) {
            skipWhitespace();
            Value element;
            if (!parseValue(element, depth + 1)) {
                return false;
            }
            out.array.push_back(std::move(element));
            skipWhitespace();
            if (consume(',')) {
                continue;
            }
            if (consume(']')) {
                return true;
            }
            return fail("expected ',' or ']' in an array");
        }
    }

    bool parseString(std::string &out) {
        out.clear();
        if (!consume('"')) {
            return fail("expected a string");
        }
        while (m_pos < m_input.size()) {
            const char c = m_input[m_pos++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return fail("unescaped control character in a string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (m_pos >= m_input.size()) {
                return fail("unfinished escape sequence");
            }
            const char escape = m_input[m_pos++];
            switch (escape) {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                u32 code = 0;
                if (!parseHex4(code)) {
                    return false;
                }
                if (code >= 0xD800 && code <= 0xDBFF) {
                    // High surrogate: the low half must follow, or the text is
                    // not encodable as UTF-8.
                    if (!consume('\\') || !consume('u')) {
                        return fail("unpaired UTF-16 high surrogate");
                    }
                    u32 low = 0;
                    if (!parseHex4(low) || low < 0xDC00 || low > 0xDFFF) {
                        return fail("invalid UTF-16 surrogate pair");
                    }
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                } else if (code >= 0xDC00 && code <= 0xDFFF) {
                    return fail("unpaired UTF-16 low surrogate");
                }
                appendUtf8(code, out);
                break;
            }
            default:
                return fail("unknown escape sequence");
            }
        }
        return fail("unterminated string");
    }

    bool parseHex4(u32 &out) {
        if (m_pos + 4 > m_input.size()) {
            return fail("truncated \\u escape");
        }
        u32 value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = m_input[m_pos++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<u32>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<u32>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<u32>(c - 'A' + 10);
            } else {
                return fail("invalid hex digit in a \\u escape");
            }
        }
        out = value;
        return true;
    }

    static void appendUtf8(u32 code, std::string &out) {
        if (code < 0x80) {
            out.push_back(static_cast<char>(code));
        } else if (code < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else if (code < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (code >> 18)));
            out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
        }
    }

    bool parseNumber(Value &out) {
        const std::size_t start = m_pos;
        if (m_input[m_pos] == '-') {
            ++m_pos;
        }
        if (m_pos >= m_input.size()) {
            return fail("truncated number");
        }
        if (m_input[m_pos] == '0') {
            ++m_pos;
        } else if (m_input[m_pos] >= '1' && m_input[m_pos] <= '9') {
            while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9') {
                ++m_pos;
            }
        } else {
            return fail("invalid number");
        }
        if (m_pos < m_input.size() && m_input[m_pos] == '.') {
            ++m_pos;
            const std::size_t digits = m_pos;
            while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9') {
                ++m_pos;
            }
            if (m_pos == digits) {
                return fail("invalid number: missing fraction digits");
            }
        }
        if (m_pos < m_input.size() && (m_input[m_pos] == 'e' || m_input[m_pos] == 'E')) {
            ++m_pos;
            if (m_pos < m_input.size() && (m_input[m_pos] == '+' || m_input[m_pos] == '-')) {
                ++m_pos;
            }
            const std::size_t digits = m_pos;
            while (m_pos < m_input.size() && m_input[m_pos] >= '0' && m_input[m_pos] <= '9') {
                ++m_pos;
            }
            if (m_pos == digits) {
                return fail("invalid number: missing exponent digits");
            }
        }
        out = Value::makeNumber(std::string(m_input.substr(start, m_pos - start)));
        return true;
    }

    std::string_view m_input;
    std::size_t m_pos = 0;
    std::string m_error;
};

void escapeString(std::string_view text, std::string &out) {
    out.push_back('"');
    for (const char c : text) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
                out += buffer;
            } else {
                out.push_back(c);
            }
            break;
        }
    }
    out.push_back('"');
}

void dumpInto(const Value &value, std::string &out) {
    switch (value.type) {
    case Value::Type::Null:
        out += "null";
        break;
    case Value::Type::Bool:
        out += value.boolean ? "true" : "false";
        break;
    case Value::Type::Number:
        out += value.text;
        break;
    case Value::Type::String:
        escapeString(value.text, out);
        break;
    case Value::Type::Array: {
        out.push_back('[');
        bool first = true;
        for (const Value &element : value.array) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            dumpInto(element, out);
        }
        out.push_back(']');
        break;
    }
    case Value::Type::Object: {
        out.push_back('{');
        bool first = true;
        for (const auto &[key, member] : value.object) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            escapeString(key, out);
            out.push_back(':');
            dumpInto(member, out);
        }
        out.push_back('}');
        break;
    }
    }
}

} // namespace

bool parse(std::string_view input, Value &out, std::string &error) {
    Parser parser(input);
    if (!parser.run(out)) {
        error = parser.error();
        return false;
    }
    return true;
}

std::string dump(const Value &value) {
    std::string out;
    dumpInto(value, out);
    return out;
}

} // namespace ara::json
