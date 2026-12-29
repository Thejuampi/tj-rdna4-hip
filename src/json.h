#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace rdna4::json {

enum class Type : uint8_t {
  Null,
  Bool,
  Int,
  Double,
  String,
  Array,
  Object,
};

class Value {
public:
  using Array = std::vector<Value>;
  using Object = std::vector<std::pair<std::string, Value>>;
  using Storage = std::variant<std::monostate, bool, int64_t, double, std::string, Array, Object>;

  Value() = default;
  Value(std::nullptr_t) : data_(std::monostate{}) {}
  Value(bool b) : data_(b) {}
  Value(int i) : data_(static_cast<int64_t>(i)) {}
  Value(int64_t i) : data_(i) {}
  Value(double d) : data_(d) {}
  Value(const char* s) : data_(s ? std::string(s) : std::string()) {}
  Value(std::string s) : data_(std::move(s)) {}
  Value(std::string_view s) : data_(std::string(s)) {}
  Value(Array a) : data_(std::move(a)) {}
  Value(Object o) : data_(std::move(o)) {}

  static Value array() { return Value(Array{}); }
  static Value array(Array a) { return Value(std::move(a)); }
  static Value object() { return Value(Object{}); }
  static Value object(Object o) { return Value(std::move(o)); }

  Type type() const { return static_cast<Type>(data_.index()); }

  bool is_null() const { return std::holds_alternative<std::monostate>(data_); }
  bool is_bool() const { return std::holds_alternative<bool>(data_); }
  bool is_int() const { return std::holds_alternative<int64_t>(data_); }
  bool is_double() const { return std::holds_alternative<double>(data_); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }

  bool as_bool() const {
    if (!is_bool()) throw std::runtime_error("json::Value is not a bool");
    return std::get<bool>(data_);
  }

  int64_t as_int() const {
    if (is_int()) return std::get<int64_t>(data_);
    if (is_double()) {
      const auto d = std::get<double>(data_);
      if (!(d >= -0x1p63 && d < 0x1p63)) throw std::out_of_range("JSON integer out of range");
      return static_cast<int64_t>(d);
    }
    throw std::runtime_error("json::Value is not an integer");
  }

  double as_double() const {
    if (is_double()) return std::get<double>(data_);
    if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
    throw std::runtime_error("json::Value is not a number");
  }

  const std::string& as_string() const {
    if (!is_string()) throw std::runtime_error("json::Value is not a string");
    return std::get<std::string>(data_);
  }

  std::string& as_string() {
    if (!is_string()) throw std::runtime_error("json::Value is not a string");
    return std::get<std::string>(data_);
  }

  const Array& as_array() const {
    if (!is_array()) throw std::runtime_error("json::Value is not an array");
    return std::get<Array>(data_);
  }

  Array& as_array() {
    if (!is_array()) throw std::runtime_error("json::Value is not an array");
    return std::get<Array>(data_);
  }

  const Object& as_object() const {
    if (!is_object()) throw std::runtime_error("json::Value is not an object");
    return std::get<Object>(data_);
  }

  Object& as_object() {
    if (!is_object()) throw std::runtime_error("json::Value is not an object");
    return std::get<Object>(data_);
  }

  const Value* get(std::string_view key) const {
    if (!is_object()) return nullptr;
    const auto& obj = std::get<Object>(data_);
    for (const auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  Value* get(std::string_view key) {
    if (!is_object()) return nullptr;
    auto& obj = std::get<Object>(data_);
    for (auto& [k, v] : obj) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  bool contains(std::string_view key) const { return get(key) != nullptr; }

  void set(std::string key, Value val) {
    if (is_null()) data_ = Object{};
    if (!is_object()) throw std::runtime_error("json::Value::set requires an object");
    auto& obj = std::get<Object>(data_);
    for (auto& [k, v] : obj) {
      if (k == key) {
        v = std::move(val);
        return;
      }
    }
    obj.emplace_back(std::move(key), std::move(val));
  }

  void push_back(Value val) {
    if (is_null()) data_ = Array{};
    if (!is_array()) throw std::runtime_error("json::Value::push_back requires an array");
    std::get<Array>(data_).push_back(std::move(val));
  }

  std::string get_str(std::string_view key, std::string def = "") const {
    const Value* v = get(key);
    if (v && v->is_string()) return v->as_string();
    return def;
  }

  double get_double(std::string_view key, double def = 0.0) const {
    const Value* v = get(key);
    if (v && v->is_number()) return v->as_double();
    return def;
  }

  int64_t get_int(std::string_view key, int64_t def = 0) const {
    const Value* v = get(key);
    if (v && v->is_number()) return v->as_int();
    return def;
  }

  bool get_bool(std::string_view key, bool def = false) const {
    const Value* v = get(key);
    if (v && v->is_bool()) return v->as_bool();
    return def;
  }

  size_t size() const {
    if (is_array()) return std::get<Array>(data_).size();
    if (is_object()) return std::get<Object>(data_).size();
    if (is_string()) return std::get<std::string>(data_).size();
    return 0;
  }

  bool empty() const {
    if (is_null()) return true;
    if (is_array()) return std::get<Array>(data_).empty();
    if (is_object()) return std::get<Object>(data_).empty();
    if (is_string()) return std::get<std::string>(data_).empty();
    return false;
  }

  bool operator==(const Value& other) const = default;

private:
  Storage data_;
};

namespace detail {

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    throw std::runtime_error("Invalid Unicode code point in JSON");
  }
}

class Parser {
public:
  explicit Parser(std::string_view input) : s_(input) {}

  Value parse_root() {
    skip_ws();
    Value v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      fail("Trailing characters after JSON value");
    }
    return v;
  }

private:
  std::string_view s_;
  size_t pos_ = 0;
  unsigned depth_ = 0;

  [[noreturn]] void fail(const char* msg) const {
    throw std::runtime_error(std::string(msg) + " at byte " + std::to_string(pos_));
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) fail("Unexpected end of JSON input");
    return s_[pos_];
  }

  char next() {
    char c = peek();
    ++pos_;
    return c;
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) fail("Incomplete \\uXXXX escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else fail("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  std::string parse_string() {
    if (next() != '"') fail("Expected '\"'");
    std::string out;
    while (true) {
      if (pos_ >= s_.size()) fail("Unterminated string");
      unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
      if (uc == '"') return out;
      if (uc < 0x20u) fail("Unescaped control character in JSON string");
      if (uc >= 0x80) {
        // Validate the raw bytes as strictly as escaped surrogate pairs.
        if (uc < 0xc2 || uc > 0xf4) fail("Invalid UTF-8");
        unsigned n = uc < 0xe0 ? 1 : uc < 0xf0 ? 2 : 3;
        if (s_.size() - pos_ < n) fail("Incomplete UTF-8");
        const auto second = static_cast<unsigned char>(s_[pos_]);
        if ((uc == 0xe0 && second < 0xa0) || (uc == 0xed && second >= 0xa0) ||
            (uc == 0xf0 && second < 0x90) || (uc == 0xf4 && second >= 0x90)) fail("Invalid UTF-8");
        out.push_back(static_cast<char>(uc));
        while (n--) {
          if ((s_[pos_] & 0xc0) != 0x80) fail("Invalid UTF-8 continuation");
          out.push_back(s_[pos_++]);
        }
        continue;
      }
      if (uc != '\\') {
        out.push_back(static_cast<char>(uc));
        continue;
      }
      char esc = next();
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              pos_ += 2;
              uint32_t low = parse_hex4();
              if (low >= 0xDC00u && low <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
              } else {
                fail("Invalid low surrogate in \\uXXXX escape");
              }
            } else {
              fail("Unpaired high surrogate in \\uXXXX escape");
            }
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            fail("Unpaired low surrogate in \\uXXXX escape");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail("Invalid escape sequence in JSON string");
      }
    }
  }

  Value parse_number() {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    if (pos_ >= s_.size()) fail("Invalid number");
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
        fail("Leading zero in JSON number");
      }
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      fail("Invalid number");
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        fail("Expected digit after decimal point");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
        fail("Expected exponent digits");
      }
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }

    const char* beg = s_.data() + start;
    const char* end = s_.data() + pos_;
    if (!is_float) {
      int64_t iv = 0;
      auto res = std::from_chars(beg, end, iv);
      if (res.ec == std::errc{} && res.ptr == end) {
        return Value(iv);
      }
      fail("JSON integer out of range");
    }
    double dv = 0.0;
    auto res = std::from_chars(beg, end, dv);
    if (res.ec != std::errc{} || res.ptr != end) {
      fail("Failed to parse JSON number");
    }
    return Value(dv);
  }

  Value parse_array() {
    next(); // '['
    Value::Array arr;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      return Value(std::move(arr));
    }
    while (true) {
      skip_ws();
      arr.push_back(parse_value());
      skip_ws();
      char c = next();
      if (c == ']') break;
      if (c != ',') fail("Expected ',' or ']' in array");
    }
    return Value(std::move(arr));
  }

  Value parse_object() {
    next(); // '{'
    Value::Object obj;
    std::unordered_map<std::string, size_t> index;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return Value(std::move(obj));
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (next() != ':') fail("Expected ':' after object key");
      skip_ws();
      Value val = parse_value();
      // Preserve insertion order; if duplicate key appears, update in place like Python dict.
      // Short objects dominate chat requests. Index only wide ones to avoid
      // quadratic parsing of generated schemas and large tool arguments.
      size_t slot = obj.size();
      if (obj.size() < 32) {
        for (size_t i = 0; i < obj.size(); ++i)
          if (obj[i].first == key) { slot = i; break; }
      } else {
        if (index.empty())
          for (size_t i = 0; i < obj.size(); ++i) index.emplace(obj[i].first, i);
        slot = index.try_emplace(key, slot).first->second;
      }
      if (slot == obj.size()) obj.emplace_back(std::move(key), std::move(val));
      else obj[slot].second = std::move(val);
      skip_ws();
      char c = next();
      if (c == '}') break;
      if (c != ',') fail("Expected ',' or '}' in object");
    }
    return Value(std::move(obj));
  }

  Value parse_value() {
    char c = peek();
    if (c == '"') return Value(parse_string());
    if (c == '{' || c == '[') {
      if (++depth_ > 128) fail("JSON nesting limit exceeded");
      Value result = c == '{' ? parse_object() : parse_array();
      --depth_;
      return result;
    }
    if (c == 't') {
      if (s_.substr(pos_, 4) == "true") {
        pos_ += 4;
        return Value(true);
      }
      fail("Invalid literal");
    }
    if (c == 'f') {
      if (s_.substr(pos_, 5) == "false") {
        pos_ += 5;
        return Value(false);
      }
      fail("Invalid literal");
    }
    if (c == 'n') {
      if (s_.substr(pos_, 4) == "null") {
        pos_ += 4;
        return Value(nullptr);
      }
      fail("Invalid literal");
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    fail("Unexpected character in JSON");
  }
};

inline void dump_string(std::string& out, std::string_view sv) {
  static constexpr char hex[] = "0123456789abcdef";
  out.push_back('"');
  for (unsigned char c : sv) {
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20u) {
          out.append("\\u00");
          out.push_back(hex[(c >> 4) & 0xFu]);
          out.push_back(hex[c & 0xFu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

inline void dump_double(std::string& out, double d) {
  if (std::isnan(d)) {
    out.append("NaN");
    return;
  }
  if (std::isinf(d)) {
    out.append(d < 0 ? "-Infinity" : "Infinity");
    return;
  }
  char buf[64];
  auto res = std::to_chars(buf, buf + sizeof(buf), d);
  if (res.ec != std::errc{}) {
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    out.append(buf);
    return;
  }
  std::string_view sv(buf, static_cast<size_t>(res.ptr - buf));
  out.append(sv);
  if (sv.find('.') == std::string_view::npos &&
      sv.find('e') == std::string_view::npos &&
      sv.find('E') == std::string_view::npos) {
    out.append(".0");
  }
}

inline void dump_impl(std::string& out, const Value& v, std::string_view item_sep, std::string_view kv_sep) {
  switch (v.type()) {
    case Type::Null:
      out.append("null");
      break;
    case Type::Bool:
      out.append(v.as_bool() ? "true" : "false");
      break;
    case Type::Int: {
      char buf[32];
      auto res = std::to_chars(buf, buf + sizeof(buf), v.as_int());
      out.append(buf, static_cast<size_t>(res.ptr - buf));
      break;
    }
    case Type::Double:
      dump_double(out, v.as_double());
      break;
    case Type::String:
      dump_string(out, v.as_string());
      break;
    case Type::Array: {
      out.push_back('[');
      const auto& arr = v.as_array();
      for (size_t i = 0; i < arr.size(); ++i) {
        if (i > 0) out.append(item_sep);
        dump_impl(out, arr[i], item_sep, kv_sep);
      }
      out.push_back(']');
      break;
    }
    case Type::Object: {
      out.push_back('{');
      const auto& obj = v.as_object();
      for (size_t i = 0; i < obj.size(); ++i) {
        if (i > 0) out.append(item_sep);
        dump_string(out, obj[i].first);
        out.append(kv_sep);
        dump_impl(out, obj[i].second, item_sep, kv_sep);
      }
      out.push_back('}');
      break;
    }
  }
}

} // namespace detail

inline Value parse(std::string_view input) {
  return detail::Parser(input).parse_root();
}

inline bool try_parse(std::string_view input, Value& out, std::string* err = nullptr) {
  try {
    out = parse(input);
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

// Matches Python json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
inline std::string dumps_compact(const Value& v) {
  std::string out;
  detail::dump_impl(out, v, ",", ":");
  return out;
}

// Matches Python json.dumps(obj, ensure_ascii=False)
inline std::string dumps(const Value& v) {
  std::string out;
  detail::dump_impl(out, v, ", ", ": ");
  return out;
}

} // namespace rdna4::json
