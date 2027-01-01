#include "chat_template.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <ctime>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rdna4 {
namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
  size_t pos = s.find(from);
  if (pos == s.npos || from.empty()) return s;
  std::string out;
  out.reserve(s.size());
  size_t start = 0;
  do {
    out.append(s, start, pos - start).append(to);
    start = pos + from.size();
    pos = s.find(from, start);
  } while (pos != s.npos);
  out.append(s, start, s.npos);
  return out;
}

std::string trim_ws(std::string_view sv) {
  auto is_ws = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
  };
  size_t b = 0;
  while (b < sv.size() && is_ws(static_cast<unsigned char>(sv[b]))) ++b;
  size_t e = sv.size();
  while (e > b && is_ws(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string local_date_yyyy_mm_dd() {
  std::time_t t = std::time(nullptr);
  std::tm tm_val{};
#ifdef _WIN32
  localtime_s(&tm_val, &t);
#else
  localtime_r(&t, &tm_val);
#endif
  char buf[16];
  if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_val) == 0) {
    return "";
  }
  return std::string(buf);
}

// Python str(val) equivalent for scalar JSON values inside Jinja templates.
std::string value_to_jinja_str(const json::Value& v) {
  switch (v.type()) {
    case json::Type::Null:
      return "None";
    case json::Type::Bool:
      return v.as_bool() ? "True" : "False";
    case json::Type::Int:
      return std::to_string(v.as_int());
    case json::Type::Double:
      return json::dumps_compact(v);
    case json::Type::String:
      return v.as_string();
    default:
      return json::dumps_compact(v);
  }
}

bool is_truthy(const json::Value* v) {
  if (!v) return false;
  switch (v->type()) {
    case json::Type::Null:
      return false;
    case json::Type::Bool:
      return v->as_bool();
    case json::Type::Int:
      return v->as_int() != 0;
    case json::Type::Double:
      return v->as_double() != 0.0;
    case json::Type::String:
      return !v->as_string().empty();
    case json::Type::Array:
      return !v->as_array().empty();
    case json::Type::Object:
      return !v->as_object().empty();
  }
  return false;
}

bool is_image_part(const json::Value& part) {
  const auto* type = part.get("type");
  if (!type || !type->is_string()) return false;
  const auto& name = type->as_string();
  return name == "image_url" || name == "input_image" || name == "image";
}

size_t count_images(const json::Value& content) {
  if (!content.is_array()) return is_image_part(content) ? 1 : 0;
  size_t count = 0;
  for (const auto& part : content.as_array()) count += count_images(part);
  return count;
}

// Keep markers out of all text transformations, including those on the first
// system message. Each run is flattened before escaping, as in the text API.
RenderedPrompt render_content(const json::Value* content, std::optional<std::string_view> marker,
                              bool* has_strength = nullptr) {
  RenderedPrompt body;
  if (!content || content->is_null()) return body;
  auto append_text = [&](const std::string& raw) {
    std::string text = esc(raw);
    if (has_strength) {
      text = replace_all(std::move(text), "Reasoning effort", "Reasoning strength");
      text = replace_all(std::move(text), "Reasoning Effort", "Reasoning Strength");
      text = replace_all(std::move(text), "reasoning effort", "reasoning strength");
      text = replace_all(std::move(text), "REASONING EFFORT", "REASONING STRENGTH");
      if (ascii_lower(text).find("reasoning strength:") != std::string::npos) *has_strength = true;
    }
    body.text.append(text);
  };
  if (content->is_array()) {
    std::string run;
    for (const auto& part : content->as_array()) {
      if (marker && is_image_part(part)) {
        append_text(run);
        run.clear();
        const auto begin = body.text.size();
        body.text.append(*marker);
        body.sites.push_back({begin, body.text.size(), body.sites.size()});
      } else if (const auto* text = part.get("text"); text && text->is_string()) {
        run.append(text->as_string());
      } else if (part.is_string()) {
        run.append(part.as_string());
      } else {
        throw std::invalid_argument("Unsupported or malformed message content part");
      }
    }
    append_text(run);
  } else if (content->is_string()) {
    append_text(content->as_string());
  } else {
    if (marker && is_image_part(*content)) {
      throw std::invalid_argument("Image parts must be inside a message content array");
    }
    append_text(value_to_jinja_str(*content));
  }
  return body;
}

void append_body(RenderedPrompt& prompt, const RenderedPrompt& body) {
  const auto offset = prompt.text.size();
  const auto first_image = prompt.sites.size();
  prompt.text.append(body.text);
  for (const auto& site : body.sites) {
    prompt.sites.push_back({offset + site.byte_begin, offset + site.byte_end, first_image + site.image_index});
  }
}

std::string render_atem(const json::Value& tc) {
  const json::Value* fn = tc.get("function");
  if (!fn || !fn->is_object()) {
    throw std::runtime_error("tool_call missing function object");
  }
  const json::Value* args = fn->get("arguments");
  if (!args || !args->is_object()) {
    throw std::runtime_error(
        "This chat template requires tool_call.function.arguments to be a dict (mapping). "
        "The jinja sandbox has no JSON parser, so deserialize the arguments string before calling apply_chat_template.");
  }
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out.append(esc_attr(fn->get_str("name", "")));
  out.append("\">\n");
  for (const auto& [k, v] : args->as_object()) {
    out.append("<atem:parameter name=\"");
    out.append(esc_attr(k));
    out.append("\">");
    if (v.is_bool()) {
      out.append(v.as_bool() ? "true" : "false");
    } else if (v.is_null()) {
      out.append("null");
    } else if (v.is_object() || v.is_array()) {
      out.append(esc(json::dumps_compact(v)));
    } else {
      out.append(esc(value_to_jinja_str(v)));
    }
    out.append("</atem:parameter>\n");
  }
  out.append("</atem:invoke>\n</atem:function_calls>");
  return out;
}

std::string fn_line(const std::string& name, const json::Value& fn, bool deferred, std::string_view deferred_render_mode) {
  std::string desc = fn.get_str("description", "");
  const json::Value* p_ptr = fn.get("parameters");
  if (deferred) {
    std::string d;
    if (deferred_render_mode != "tool_name_only") {
      d = desc + " ";
    }
    d += "[deferred: use tool_search to load full schema]";
    return "\n{\"name\": " + esc(json::dumps_compact(json::Value(name))) +
           ", \"description\": " + esc(json::dumps_compact(json::Value(d))) +
           ", \"defer_loading\": true}";
  }
  std::string p_str;
  if (!p_ptr || p_ptr->is_null() || (p_ptr->is_object() && p_ptr->empty())) {
    p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else if (p_ptr->is_object() && !p_ptr->contains("additionalProperties")) {
    std::string dumped = json::dumps_compact(*p_ptr);
    if (!dumped.empty() && dumped.back() == '}') {
      dumped.pop_back();
    }
    p_str = dumped + ", \"additionalProperties\": false}";
  } else {
    p_str = json::dumps_compact(*p_ptr);
  }
  return "\n{\"name\": " + esc(json::dumps_compact(json::Value(name))) +
         ", \"description\": " + esc(json::dumps_compact(json::Value(desc))) +
         ", \"parameters\": " + esc(p_str) + "}";
}

constexpr std::string_view kDeferredMode = "tool_name_and_description";

struct ToolFunction {
  std::string name;
  const json::Value* schema;
  bool deferred;
};

// Resolve wrapped and bare functions once, with the same namespace and
// visibility rules for the template, constrained decoding and argument types.
std::vector<ToolFunction> advertised_functions(const json::Value::Array& tools) {
  std::vector<ToolFunction> result;
  auto function = [](const json::Value& tool) {
    const auto* fn = tool.get("function");
    return fn ? fn : &tool;
  };
  auto eager = [&](const json::Value& member) {
    const auto* d = function(member)->get("defer_loading");
    return d && d->is_bool() && !d->as_bool();
  };
  for (const auto& tool : tools) {
    if (tool.get_str("type") != "namespace") {
      const auto* fn = function(tool);
      auto name = fn->get_str("name");
      if (!name.empty()) result.push_back({std::move(name), fn, is_truthy(fn->get("defer_loading"))});
      continue;
    }
    const auto* members = tool.get("tools");
    if (!members || !members->is_array()) continue;
    const auto& list = members->as_array();
    const bool deferred = is_truthy(tool.get("defer_loading"));
    const bool mixed = deferred && std::any_of(list.begin(), list.end(), eager)
                               && !std::all_of(list.begin(), list.end(), eager);
    const auto prefix = tool.get_str("name") + ".";
    for (const auto& member : list) {
      const auto* fn = function(member);
      const auto name = fn->get_str("name");
      const bool hidden = deferred && !(mixed && eager(member));
      if (name.empty() || (hidden && kDeferredMode != "tool_name_only")) continue;
      result.push_back({prefix + name, fn, deferred ? hidden : is_truthy(fn->get("defer_loading"))});
    }
  }
  return result;
}

std::string render_tool_defs(const json::Value::Array& tools, bool parallel) {
  std::string out;
  out.append("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
  out.append("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
  out.append("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
  out.append("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
  out.append("Here are the functions available in JSONSchema format:\n");

  std::string meta;
  bool loose = false;

  for (const auto& tool : tools) {
    if (tool.get_str("type", "") == "namespace") {
      bool ns_deferred = is_truthy(tool.get("defer_loading"));
      std::string ns_desc = tool.get_str("description", "");
      if (ns_deferred) {
        if (kDeferredMode == "tool_name_only") {
          ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
        } else {
          ns_desc = (ns_desc.empty() ? "" : (ns_desc + " ")) + "[deferred: use tool_search to discover functions]";
        }
      }

      std::string ns_name = tool.get_str("name", "");
      meta += "\n{\"name\": " + esc(json::dumps_compact(json::Value(ns_name))) +
              ", \"description\": " + esc(json::dumps_compact(json::Value(ns_desc))) +
              (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
    } else if (!loose) {
      meta += "\n{\"name\": \"\", \"description\": \"\"}";
      loose = true;
    }
  }

  out.append("// Tool metadata");
  out.append(meta);
  out.append("\n// Function schemas");
  for (const auto& fn : advertised_functions(tools)) {
    out.append(fn_line(fn.name, *fn.schema, fn.deferred, kDeferredMode));
  }
  out.append("\n\n");
  if (!parallel) {
    out.append("Invoke at most one tool in this assistant turn. Wait for its result before calling another tool.");
    return out;
  }
  out.append("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
  out.append("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
  out.append("to=example_tool_name_1.example_function_name_1\n\n");
  out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
  out.append("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
  out.append("</atem:invoke>\n</atem:function_calls>\n\n");
  out.append("to=example_tool_name_2.example_function_name_2\n\n");
  out.append("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
  out.append("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
  out.append("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
  out.append("</atem:invoke>\n</atem:function_calls>\n\n");
  out.append("Tool Use Constraints:\n");
  out.append("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
  return trim_ws(out);
}

std::string render_valid_recipients(const json::Value::Array* tools) {
  std::vector<std::string> recipients;
  std::string out;
  out.append("Use the appropriate recipient for each message:\n\n");
  recipients.push_back("\"self\"");
  out.append("- \"self\": private reasoning and tool planning.\n");
  recipients.push_back("\"commentary\"");
  out.append("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

  if (tools && !tools->empty()) {
    bool has_first = false;
    std::vector<std::string> names;
    for (const auto& tool : *tools) {
      if (tool.get_str("type", "") == "namespace") {
        names.push_back(tool.get_str("name", "") + ".*");
      } else if (!has_first) {
        const json::Value* fn = tool.contains("function") ? tool.get("function") : &tool;
        std::string first_name = fn ? fn->get_str("name", "") : "";
        has_first = true;
        names.push_back("[func_name] (e.g., " + first_name + ")");
      }
    }
    // Unique + code-point sorted (UTF-8 byte order equals Unicode code point order).
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto& n : names) {
      recipients.push_back("\"" + esc_header(n) + "\"");
    }
    out.append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  }

  recipients.push_back("\"user\"");
  out.append("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
  out.append("\n# Valid recipients: ");
  for (size_t i = 0; i < recipients.size(); ++i) {
    if (i > 0) out.append(", ");
    out.append(recipients[i]);
  }
  out.push_back('.');
  return trim_ws(out);
}

// Only tool arguments need a mutable copy. Keep large image payloads borrowed.
json::Value::Array preprocess_tool_calls(const json::Value::Array& messages) {
  json::Value::Array out(messages.size());
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto* tcs = messages[i].get("tool_calls");
    if (!tcs || tcs->is_null()) continue;
    if (!tcs->is_array() || messages[i].get_str("role") != "assistant")
      throw std::invalid_argument("Expected assistant tool_calls array");
    out[i] = *tcs;
    for (auto& call : out[i].as_array()) {
      if (json::Value* fn = call.get("function"); fn && fn->is_object()) {
        if (fn->get_str("name").empty()) throw std::invalid_argument("Missing tool call name");
        if (const json::Value* args = fn->get("arguments"); args && args->is_string()) {
          fn->set("arguments", json::parse(args->as_string()));
        }
      }
    }
  }
  return out;
}

RenderedPrompt render_template_core(const json::Value& req, bool with_tools, bool include_local_date,
                                    std::optional<std::string_view> marker = std::nullopt) {
  std::string eff = effort(req);
  int strength = 0;
  if (eff == "off" || eff == "low") strength = 8;
  else if (eff == "medium") strength = 32;
  else if (eff == "high") strength = 256;
  else if (eff == "xhigh") strength = 512;
  else {
    throw std::runtime_error("Unsupported reasoning_effort: " + eff +
                             ". Expected one of: off, none, minimal, low, medium, high, xhigh, max.");
  }

  std::string cutoff_date = req.get_str("cutoff_date", "2026-02-28");
  if (const json::Value* cd = req.get("cutoff_date"); cd && cd->is_null()) {
    cutoff_date = "2026-02-28";
  }

  std::string current_date;
  if (const json::Value* cur = req.get("current_date"); cur && cur->is_string() && !cur->as_string().empty()) {
    current_date = cur->as_string();
  } else if (!req.contains("current_date") && include_local_date) {
    current_date = local_date_yyyy_mm_dd();
  }

  const auto* msgs = req.get("messages");
  if (!msgs || !msgs->is_array()) throw std::runtime_error("Request missing 'messages' array");
  const auto& messages = msgs->as_array();
  if (messages.empty()) throw std::invalid_argument("Expected at least one message");
  const auto tool_calls = preprocess_tool_calls(messages);

  // Pi can replay the previous system block for a checkpoint. make_routes
  // still enforces tool_choice=none for the generated answer.
  const bool keep_tools = req.get_str("tool_choice") != "none" || req.get_bool("muse_preserve_tool_prefix");
  const auto* tools_ptr = with_tools && keep_tools ? req.get("tools") : nullptr;
  const json::Value::Array* tools_arr = (tools_ptr && tools_ptr->is_array() && !tools_ptr->empty())
                                            ? &tools_ptr->as_array()
                                            : nullptr;

  RenderedPrompt prompt;
  auto& out = prompt.text;
  out = "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs";
  out.append("\n\nKnowledge cutoff: ").append(esc_header(cutoff_date)).append(".");
  if (!current_date.empty()) out.append("\n\nCurrent date: ").append(esc_header(current_date)).append(".");

  bool has_sys_first = false;
  bool has_strength = false;
  if (!messages.empty()) {
    std::string r0 = messages[0].get_str("role", "");
    if (r0 == "system" || r0 == "developer") {
      has_sys_first = true;
      auto instructions = render_content(messages[0].get("content"), marker, &has_strength);
      if (!instructions.text.empty() || !instructions.sites.empty()) {
        out.append("\n\n");
        append_body(prompt, instructions);
      }
    }
  }

  if (tools_arr) out.append("\n\n").append(render_tool_defs(*tools_arr, req.get_bool("parallel_tool_calls", true)));
  if (const auto* format = req.get("response_format"); format && format->is_object()) {
    const auto type = format->get_str("type");
    const auto* spec = format->get("json_schema");
    const auto* schema = spec ? spec->get("schema") : nullptr;
    // Muse 1.5 defines the schema instruction. json_object is its minimal object schema.
    if (type == "json_object" || (type == "json_schema" && schema && schema->is_object())) {
      out.append("\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
      out.append(type == "json_object" ? R"({"type": "object"})" : esc(json::dumps(*schema)));
    }
  }
  if (!has_strength) out.append("\n\nReasoning strength: ").append(std::to_string(strength)).append(".");
  out.append("\n\n").append(render_valid_recipients(tools_arr)).append("<|eot|>");

  const size_t rest_start = has_sys_first ? 1 : 0;
  std::unordered_map<std::string, std::string> prior_calls;
  for (size_t i = rest_start; i < messages.size(); ++i) {
    const auto& msg = messages[i];
    std::string role = msg.get_str("role", "");
    const bool is_last = (i + 1 == messages.size());
    std::string end_token = (!is_last && messages[i + 1].get_str("role", "") == role) ? "<|eom|>" : "<|eot|>";

    if (role == "system" || role == "developer") {
      out.append("<|start|>").append(role).append("<|message|>");
      append_body(prompt, render_content(msg.get("content"), marker));
      out.append("<|eot|>");
    } else if (role == "user") {
      out.append("<|start|>user<|message|>");
      if (is_truthy(msg.get("render_timestamp")) && is_truthy(msg.get("timestamp"))) {
        const json::Value* ts = msg.get("timestamp");
        if (ts && ts->is_string()) {
          out.push_back('[');
          out.append(esc_header(ts->as_string()));
          out.append("] ");
        }
      }
      append_body(prompt, render_content(msg.get("content"), marker));
      out.append("<|eot|>");
    } else if (role == "tool") {
      std::string tname = msg.get_str("name", "");
      if (tname.empty()) {
        const auto id = msg.get_str("tool_call_id");
        const auto it = prior_calls.find(id);
        // A compacted history can start with a result whose call was removed.
        tname = it == prior_calls.end() ? id : it->second;
      }
      if (tname.empty()) {
        const auto* content = msg.get("content");
        if (marker && content && count_images(*content)) {
          throw std::invalid_argument("Cannot render images in a tool message without a name or matching tool_call_id");
        }
        throw std::runtime_error("tool message has no name and no matching tool_call_id");
      }
      out.append("<|start|>tool ").append(esc_header(tname))
         .append("<|message|><tool_output name=\"").append(esc_attr(tname)).append("\">\n");
      append_body(prompt, render_content(msg.get("content"), marker));
      out.append("\n</tool_output><|eot|>");
    } else if (role == "assistant") {
      std::string reasoning;
      if (const json::Value* rc = msg.get("reasoning_content"); is_truthy(rc)) {
        reasoning = value_to_jinja_str(*rc);
      } else if (const json::Value* r = msg.get("reasoning"); is_truthy(r)) {
        reasoning = value_to_jinja_str(*r);
      }
      if (!reasoning.empty()) {
        out.append("<|start|>assistant to=self<|message|>");
        out.append(esc(reasoning));
        out.append("<|eom|>");
      }

      const auto body = render_content(msg.get("content"), marker);
      const bool have_body = !body.text.empty() || !body.sites.empty();
      const auto& tcs = tool_calls[i];
      if (tcs.is_array() && !tcs.empty()) {
        if (have_body) {
          out.append("<|start|>assistant to=commentary<|message|>");
          append_body(prompt, body);
          out.append("<|eom|>");
        }
        const auto& arr = tcs.as_array();
        for (size_t k = 0; k < arr.size(); ++k) {
          const auto& tc = arr[k];
          const json::Value* fn = tc.get("function");
          std::string fn_name = fn ? fn->get_str("name", "") : "";
          if (auto id = tc.get_str("id"); !id.empty()) prior_calls[std::move(id)] = fn_name;
          out.append("<|start|>assistant to=").append(esc_header(fn_name)).append("<|message|>");
          out.append(render_atem(tc));
          out.append((k + 1 == arr.size()) ? end_token : "<|eom|>");
        }
      } else if (have_body || reasoning.empty()) {
        std::string recipient = msg.get_str("recipient", "");
        if (recipient.empty()) recipient = "user";
        bool end_turn = false;
        if (recipient == "user") {
          end_turn = true;
        } else if (recipient == "self" || recipient == "commentary") {
          end_turn = false;
        } else if (const json::Value* et = msg.get("end_turn"); et && !et->is_null()) {
          end_turn = is_truthy(et);
        }
        out.append("<|start|>assistant to=").append(esc_header(recipient)).append("<|message|>");
        append_body(prompt, body);
        out.append(end_turn ? "<|eot|>" : "<|eom|>");
      }
    } else {
      throw std::invalid_argument("Missing or unsupported message role");
    }
  }

  if (marker) {
    size_t expected = 0;
    for (const auto& msg : messages) {
      if (const auto* content = msg.get("content")) expected += count_images(*content);
    }
    if (expected != prompt.sites.size()) {
      throw std::invalid_argument("Cannot render all image parts: unsupported message role or content position (expected " +
                                  std::to_string(expected) + ", rendered " + std::to_string(prompt.sites.size()) + ")");
    }
  }
  out.append("<|start|>assistant");
  if (with_tools) out.append(" to");
  else if (eff == "off") out.append(kUserRoute);
  return prompt;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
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
  }
}

std::string html_unescape(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (size_t i = 0; i < sv.size(); ++i) {
    if (sv[i] != '&') {
      out.push_back(sv[i]);
      continue;
    }
    size_t semi = sv.substr(i, 13).find(';');
    if (semi == std::string_view::npos) {
      out.push_back('&');
      continue;
    }
    semi += i;
    std::string_view ent = sv.substr(i + 1, semi - (i + 1));
    if (ent == "amp") { out.push_back('&'); i = semi; }
    else if (ent == "lt") { out.push_back('<'); i = semi; }
    else if (ent == "gt") { out.push_back('>'); i = semi; }
    else if (ent == "quot") { out.push_back('"'); i = semi; }
    else if (ent == "apos") { out.push_back('\''); i = semi; }
    else if (ent == "nbsp") { append_utf8_cp(out, 0xA0); i = semi; }
    else if (!ent.empty() && ent[0] == '#') {
      uint32_t cp = 0;
      bool ok = false;
      if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
        auto r = std::from_chars(ent.data() + 2, ent.data() + ent.size(), cp, 16);
        ok = (r.ec == std::errc{} && r.ptr == ent.data() + ent.size());
      } else if (ent.size() >= 2) {
        auto r = std::from_chars(ent.data() + 1, ent.data() + ent.size(), cp, 10);
        ok = (r.ec == std::errc{} && r.ptr == ent.data() + ent.size());
      }
      if (ok && cp >= 0xd800 && cp <= 0xdfff) throw std::runtime_error("Invalid Unicode entity");
      if (ok && cp > 0 && cp <= 0x10FFFFu) {
        append_utf8_cp(out, cp);
        i = semi;
      } else {
        out.push_back('&');
      }
    } else {
      out.push_back('&');
    }
  }
  return out;
}

std::string random_call_id() {
  static constexpr char hex[] = "0123456789abcdef";
  thread_local std::mt19937_64 rng(std::random_device{}());
  uint64_t hi = rng();
  uint64_t lo = rng();
  std::string id = "call_";
  id.reserve(37);
  for (int i = 15; i >= 0; --i) id.push_back(hex[(hi >> (i * 4)) & 0xFu]);
  for (int i = 15; i >= 0; --i) id.push_back(hex[(lo >> (i * 4)) & 0xFu]);
  return id;
}

} // namespace

std::string esc(const std::string& value) {
  std::string out = replace_all(value, "<|", "< |");
  out = replace_all(std::move(out), "<image>", "< image>");
  out = replace_all(std::move(out), "<video>", "< video>");
  return out;
}

std::string esc_header(const std::string& value) {
  std::string out = esc(value);
  out = replace_all(std::move(out), "\r", " ");
  out = replace_all(std::move(out), "\n", " ");
  return out;
}

std::string esc_attr(const std::string& value) {
  std::string out = esc_header(value);
  out = replace_all(std::move(out), "&", "&amp;");
  out = replace_all(std::move(out), "\"", "&quot;");
  out = replace_all(std::move(out), "'", "&#39;");
  out = replace_all(std::move(out), "<", "&lt;");
  out = replace_all(std::move(out), ">", "&gt;");
  return out;
}

bool valid_default_effort(std::string_view level) {
  return level == "low" || level == "medium" || level == "high" || level == "xhigh";
}

std::string effort(const json::Value& req, std::string_view fallback) {
  std::string level = req.get_str("reasoning_effort", "");
  if (level.empty()) {
    if (const json::Value* r = req.get("reasoning"); r && r->is_object()) {
      level = r->get_str("effort", "");
    }
  }
  if (level.empty()) level = fallback;
  if (level == "none") return "off";
  if (level == "minimal") return "low";
  if (level == "max") return "xhigh";
  return level;
}

std::string render_plain(const json::Value& req, bool include_local_date) {
  return render_template_core(req, false, include_local_date).text;
}

std::string render_tools(const json::Value& req, bool include_local_date) {
  return render_template_core(req, true, include_local_date).text;
}

RenderedPrompt render_plain_multimodal(const json::Value& req, std::string_view marker, bool include_local_date) {
  return render_template_core(req, false, include_local_date, marker);
}

RenderedPrompt render_tools_multimodal(const json::Value& req, std::string_view marker, bool include_local_date) {
  return render_template_core(req, true, include_local_date, marker);
}

bool request_has_images(const json::Value& req) {
  const auto* messages = req.get("messages");
  if (!messages || !messages->is_array()) return false;
  for (const auto& msg : messages->as_array()) {
    if (const auto* content = msg.get("content"); content && count_images(*content)) return true;
  }
  return false;
}

std::pair<std::string, std::string> split_recipient(const std::string& text) {
  constexpr std::string_view kSep = "<|message|>";
  size_t pos = text.find(kSep);
  if (pos == std::string::npos) {
    return {"", ""};
  }
  std::string rec = trim_ws(std::string_view(text).substr(0, pos));
  if (rec.rfind("to=", 0) == 0) rec.erase(0, 3);
  if (!rec.empty() && rec[0] == '=') rec.erase(0, 1);

  std::string body = text.substr(pos + kSep.size());
  constexpr std::string_view kEot = "<|eot|>";
  constexpr std::string_view kEom = "<|eom|>";
  if (body.size() >= kEot.size() && body.compare(body.size() - kEot.size(), kEot.size(), kEot) == 0) {
    body.resize(body.size() - kEot.size());
  }
  if (body.size() >= kEom.size() && body.compare(body.size() - kEom.size(), kEom.size(), kEom) == 0) {
    body.resize(body.size() - kEom.size());
  }
  return {std::move(rec), std::move(body)};
}

std::vector<std::string> tool_names(const json::Value& tools) {
  std::vector<std::string> names;
  if (tools.is_array()) {
    for (auto& fn : advertised_functions(tools.as_array())) names.push_back(std::move(fn.name));
  }
  return names;
}

json::Value parse_tool_call(const std::string& name, const std::string& body, const json::Value& tools) {
  const json::Value* schema = nullptr;
  if (tools.is_array()) {
    for (const auto& fn : advertised_functions(tools.as_array())) {
      if (fn.name == name) {
        schema = fn.schema;
        break;
      }
    }
  }
  if (!schema) throw std::runtime_error("Undeclared tool " + name.substr(0, 80));

  // Match: \s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">(.*?)</atem:invoke>\s*</atem:function_calls>\s*
  std::string_view sv = body;
  auto is_ws = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
  };
  auto ltrim = [&](std::string_view s) {
    size_t b = 0;
    while (b < s.size() && is_ws(static_cast<unsigned char>(s[b]))) ++b;
    return s.substr(b);
  };
  auto rtrim = [&](std::string_view s) {
    size_t e = s.size();
    while (e > 0 && is_ws(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(0, e);
  };

  sv = ltrim(rtrim(sv));
  constexpr std::string_view kOpenCalls = "<atem:function_calls>";
  constexpr std::string_view kCloseCalls = "</atem:function_calls>";
  constexpr std::string_view kOpenInvoke = "<atem:invoke name=\"";
  constexpr std::string_view kCloseInvoke = "</atem:invoke>";
  if (sv.rfind(kOpenCalls, 0) != 0) throw std::runtime_error("Malformed Muse invocation");
  sv.remove_prefix(kOpenCalls.size());
  if (sv.size() < kCloseCalls.size() || sv.compare(sv.size() - kCloseCalls.size(), kCloseCalls.size(), kCloseCalls) != 0) {
    throw std::runtime_error("Malformed Muse invocation");
  }
  sv.remove_suffix(kCloseCalls.size());

  sv = ltrim(rtrim(sv));
  if (sv.rfind(kOpenInvoke, 0) != 0) throw std::runtime_error("Malformed Muse invocation");
  sv.remove_prefix(kOpenInvoke.size());
  if (sv.size() < kCloseInvoke.size() || sv.compare(sv.size() - kCloseInvoke.size(), kCloseInvoke.size(), kCloseInvoke) != 0) {
    throw std::runtime_error("Malformed Muse invocation");
  }
  sv.remove_suffix(kCloseInvoke.size());

  size_t q = sv.find('"');
  if (q == std::string_view::npos || q == 0 || q + 1 >= sv.size() || sv[q + 1] != '>') {
    throw std::runtime_error("Malformed Muse invocation");
  }
  std::string invoke_name = html_unescape(sv.substr(0, q));
  if (invoke_name != name) {
    throw std::runtime_error("Malformed Muse invocation");
  }
  sv.remove_prefix(q + 2);

  const auto* params = schema->get("parameters");
  const auto* fields = params ? params->get("properties") : nullptr;

  json::Value args = json::Value::object();
  std::unordered_set<std::string> seen;
  std::string_view rest = ltrim(rtrim(sv));
  constexpr std::string_view kOpenParam = "<atem:parameter name=\"";
  constexpr std::string_view kCloseParam = "</atem:parameter>";

  while (!rest.empty()) {
    if (rest.rfind(kOpenParam, 0) != 0) {
      throw std::runtime_error("Malformed parameter");
    }
    rest.remove_prefix(kOpenParam.size());
    size_t pq = rest.find('"');
    if (pq == std::string_view::npos || pq == 0 || pq + 1 >= rest.size() || rest[pq + 1] != '>') {
      throw std::runtime_error("Malformed parameter");
    }
    std::string key = html_unescape(rest.substr(0, pq));
    rest.remove_prefix(pq + 2);

    size_t pend = rest.find(kCloseParam);
    if (pend == std::string_view::npos) {
      throw std::runtime_error("Malformed parameter");
    }
    if (!seen.insert(key).second) {
      throw std::runtime_error("Duplicate parameter");
    }

    std::string_view raw_val = rest.substr(0, pend);
    rest.remove_prefix(pend + kCloseParam.size());
    rest = ltrim(rest);

    const auto* field = fields ? fields->get(key) : nullptr;
    if (!field && params && !params->get_bool("additionalProperties", true))
      throw std::runtime_error("Undeclared tool parameter");
    const auto* type = field ? field->get("type") : nullptr;
    auto accepts = [&](std::string_view kind) {
      auto is = [&](const json::Value& t) { return t.is_string() && t.as_string() == kind; };
      return type && (is(*type) || (type->is_array() &&
          std::any_of(type->as_array().begin(), type->as_array().end(), is)));
    };
    // ATEM string values are literal, including whitespace and backslashes.
    // Only typed non-strings are JSON. A nullable string may also send null.
    json::Value value;
    if (!type || (accepts("string") && !(accepts("null") && trim_ws(raw_val) == "null"))) {
      value = raw_val;
    } else {
      value = json::parse(raw_val);
      if (!((value.is_int() && accepts("integer")) || (value.is_number() && accepts("number")) ||
            (value.is_object() && accepts("object")) || (value.is_array() && accepts("array")) ||
            (value.is_bool() && accepts("boolean")) || (value.is_null() && accepts("null"))))
        throw std::runtime_error("Incorrect tool parameter type");
    }
    args.as_object().emplace_back(std::move(key), std::move(value));
  }
  if (const auto* required = params ? params->get("required") : nullptr; required && required->is_array()) {
    for (const auto& key : required->as_array())
      if (key.is_string() && !seen.contains(key.as_string())) throw std::runtime_error("Missing tool parameter");
  }

  json::Value fn_obj = json::Value::object();
  fn_obj.set("name", json::Value(name));
  fn_obj.set("arguments", json::Value(json::dumps(args)));

  json::Value out = json::Value::object();
  out.set("id", json::Value(random_call_id()));
  out.set("type", json::Value("function"));
  out.set("function", std::move(fn_obj));
  return out;
}

} // namespace rdna4
