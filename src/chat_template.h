#pragma once

#include "json.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rdna4 {

inline constexpr char kDefaultReasoningEffort[] = "high";

// Resolve top-level, then nested reasoning.effort, then the server default.
// Keep "off" distinct from low so rendering and routing make the same decision.
std::string effort(const json::Value& req, std::string_view fallback = kDefaultReasoningEffort);
bool valid_default_effort(std::string_view level);

// Native generation stops at <|start|>assistant. Off/none prefill the user route.
inline constexpr std::string_view kUserRoute = " to=user<|message|>";
std::string render_plain(const json::Value& req, bool include_local_date = false);

// Native Muse tool template with instructions for tool-enabled work (ends with " to").
std::string render_tools(const json::Value& req, bool include_local_date = false);

// Only these half-open byte ranges represent images. Identical literal text
// elsewhere in the prompt is ordinary text, even in tool definitions.
struct MediaSite {
  size_t byte_begin = 0;
  size_t byte_end = 0;
  size_t image_index = 0;
};

struct RenderedPrompt {
  std::string text;
  std::vector<MediaSite> sites;
};

RenderedPrompt render_plain_multimodal(const json::Value& req,
                                       std::string_view media_marker = "<__media__>",
                                       bool include_local_date = false);
RenderedPrompt render_tools_multimodal(const json::Value& req,
                                       std::string_view media_marker = "<__media__>",
                                       bool include_local_date = false);
bool request_has_images(const json::Value& req);

// Exact C++20 port of muse_tools.py::split -> {recipient, body}.
std::pair<std::string, std::string> split_recipient(const std::string& text);

// The same advertised (fully qualified) names are used for routing and ATEM validation.
std::vector<std::string> tool_names(const json::Value& tools);
json::Value parse_tool_call(const std::string& name, const std::string& body, const json::Value& tools);

// Template escaping / formatting helpers matching chat_template.jinja.
std::string esc(const std::string& value);
std::string esc_header(const std::string& value);
std::string esc_attr(const std::string& value);

} // namespace rdna4
