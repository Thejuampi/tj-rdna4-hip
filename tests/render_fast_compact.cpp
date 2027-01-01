#include "chat_template.h"
#include "tokenizer.h"

#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace json = rdna4::json;

int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    rdna4::Tokenizer tokenizer;
    std::string error;
    if (!tokenizer.load(argv[1], &error)) throw std::runtime_error(error);
    const std::string input(std::istreambuf_iterator<char>(std::cin), {});
    const auto batch = json::parse(input);
    auto response = json::Value::array();
    for (const auto& item : batch.as_array()) {
      const auto* tools = item.get("tools");
      auto prompt = tools && tools->is_array() && !tools->as_array().empty()
        ? rdna4::render_tools(item) : rdna4::render_plain(item);
      auto tokens = tokenizer.encode(prompt, true);
      auto rendered = json::Value::object();
      rendered.set("text", std::move(prompt));
      auto ids = json::Value::array();
      for (int id : tokens) ids.push_back(json::Value(id));
      rendered.set("tokens", std::move(ids));
      response.push_back(std::move(rendered));
    }
    std::cout << json::dumps_compact(response);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
