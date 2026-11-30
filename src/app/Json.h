#pragma once
// ara-engine: minimal strict JSON value, parser and compact writer.
//
// Hand-written on purpose: the control surface needs only JSON-RPC framing, and
// a third-party JSON library is a build dependency ADR-0002 §4 does not allow
// without pinning it through FetchContent/vendor.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ara::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    // String contents, or the exact literal of a Number (so an `id` goes back
    // out exactly as it came in).
    std::string text;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;

    static Value makeNull();
    static Value makeBool(bool value);
    static Value makeNumber(std::string literal);
    static Value makeString(std::string value);
    static Value makeArray();
    static Value makeObject();

    [[nodiscard]] bool isNull() const { return type == Type::Null; }
    [[nodiscard]] bool isBool() const { return type == Type::Bool; }
    [[nodiscard]] bool isNumber() const { return type == Type::Number; }
    [[nodiscard]] bool isString() const { return type == Type::String; }
    [[nodiscard]] bool isArray() const { return type == Type::Array; }
    [[nodiscard]] bool isObject() const { return type == Type::Object; }

    // Member of an object, or nullptr when the key is missing or this is not an
    // object.
    [[nodiscard]] const Value *find(std::string_view key) const;

    // Whole-number conversion. Fails on fractions, exponent forms that do not
    // land on an integer, overflow, or non-number types.
    [[nodiscard]] bool asInt(std::int64_t &out) const;
    [[nodiscard]] bool asDouble(double &out) const;
};

// Parses a complete JSON text (one value, trailing whitespace only). Strict:
// rejects duplicate object keys, control characters in strings, NaN/Infinity,
// leading zeroes, a depth above 64 and trailing garbage.
bool parse(std::string_view input, Value &out, std::string &error);

// Compact serialisation, no whitespace outside strings.
std::string dump(const Value &value);

} // namespace ara::json
