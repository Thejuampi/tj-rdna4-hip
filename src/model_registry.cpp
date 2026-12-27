#include "model_registry.h"
#include "common.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace rdna4 {
namespace {

std::string string_field(const json::Value& object, const char* name) {
  const auto* value = object.get(name);
  if (!value) return {};
  if (!value->is_string()) throw std::invalid_argument(std::string(name) + " must be a string");
  return value->as_string();
}

int integer_field(const json::Value& object, const char* name, int fallback) {
  const auto* value = object.get(name);
  if (!value) return fallback;
  if (!value->is_int() || value->as_int() < 0 || value->as_int() > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(name) + " must be a non-negative integer in range");
  }
  return static_cast<int>(value->as_int());
}

bool bool_field(const json::Value& object, const char* name, bool fallback) {
  const auto* value = object.get(name);
  if (!value) return fallback;
  if (!value->is_bool()) throw std::invalid_argument(std::string(name) + " must be a boolean");
  return value->as_bool();
}

ModelEntryConfig read_model(const json::Value& model, const std::filesystem::path& directory,
                            const ModelEntryConfig& defaults) {
  if (!model.is_object()) throw std::invalid_argument("must be an object");

  auto read_path = [&](const char* name, const std::string& fallback = {}) {
    if (!model.contains(name)) return fallback;
    auto value = string_field(model, name);
    if (value.empty()) return value;
    if (value.find('\0') != std::string::npos) {
      throw std::invalid_argument(std::string(name) + " contains a NUL character");
    }
    auto path = std::filesystem::path(std::u8string(value.begin(), value.end()));
    return (directory / path).string();
  };

  ModelEntryConfig entry = defaults;
  entry.id = string_field(model, "id");
  entry.model_path = read_path("model");
  entry.tokenizer_path = read_path("tokenizer", defaults.tokenizer_path);
  entry.draft_path = read_path("draft", defaults.draft_path);
  entry.hsaco_path = read_path("hsaco", defaults.hsaco_path);
  entry.weight_delta_path = read_path("weight_delta", defaults.weight_delta_path);
  entry.context_length = integer_field(model, "max_ctx", defaults.context_length);
  entry.max_output_tokens = integer_field(model, "max_output_tokens", defaults.max_output_tokens);
  entry.use_spec = bool_field(model, "use_spec", defaults.use_spec);
  entry.use_graphs = bool_field(model, "use_graphs", defaults.use_graphs);
  if (const auto* sampling = model.get("sampling_defaults")) {
    if (!sampling->is_object()) throw std::invalid_argument("sampling_defaults must be an object");
    integer_field(*sampling, "top_k", defaults.sampling_defaults.top_k);
    try {
      entry.sampling_defaults = SamplerParams::from_json(*sampling, defaults.sampling_defaults);
    } catch (const std::invalid_argument&) {
      throw std::invalid_argument("invalid sampling_defaults");
    }
  }
  return entry;
}

} // namespace

ModelEntryConfig::ModelEntryConfig() : context_length(DEFAULT_MAX_CTX) {}

ModelRegistryConfig::ModelRegistryConfig(std::vector<ModelEntryConfig> models,
                                         std::optional<std::string> default_id)
    : models_(std::move(models)) {
  if (models_.empty()) throw std::invalid_argument("models must be a non-empty array");

  std::unordered_set<std::string_view> ids;
  for (size_t i = 0; i < models_.size(); ++i) {
    const auto& entry = models_[i];
    const auto label = "models[" + std::to_string(i) + "]";
    if (entry.id.empty()) throw std::invalid_argument(label + ".id must be non-empty");
    if (entry.model_path.empty()) throw std::invalid_argument(label + ".model must be non-empty");
    if (!ids.insert(entry.id).second) throw std::invalid_argument("duplicate model id '" + entry.id + "'");
    if (entry.context_length <= 0 || entry.context_length > std::numeric_limits<int>::max() - PAGE_TOKENS) {
      throw std::invalid_argument(label + ".max_ctx is out of range");
    }
    if (entry.max_output_tokens <= 0) throw std::invalid_argument(label + ".max_output_tokens must be positive");
  }

  if (default_id) {
    const auto* entry = find(*default_id);
    if (!entry) throw std::invalid_argument("default_model '" + *default_id + "' is not registered");
    default_index_ = static_cast<size_t>(entry - models_.data());
  }
}

const ModelEntryConfig* ModelRegistryConfig::find(std::string_view id) const {
  auto entry = std::find_if(models_.begin(), models_.end(),
                            [id](const ModelEntryConfig& model) { return model.id == id; });
  return entry == models_.end() ? nullptr : &*entry;
}

ModelRegistryConfig load_models_config(const std::string& path, const ModelEntryConfig& defaults) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open models config '" + path + "'");

  const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto input = std::string_view(contents);
  if (input.starts_with("\xEF\xBB\xBF")) input.remove_prefix(3);
  const auto root = json::parse(input);
  if (!root.is_object()) throw std::invalid_argument("models config must be an object");

  const auto* models = root.get("models");
  if (!models || !models->is_array()) throw std::invalid_argument("models must be a non-empty array");

  std::optional<std::string> default_id;
  if (root.contains("default_model")) default_id = string_field(root, "default_model");

  const auto directory = std::filesystem::absolute(path).parent_path();
  std::vector<ModelEntryConfig> entries;
  entries.reserve(models->as_array().size());
  for (const auto& model : models->as_array()) {
    try {
      entries.push_back(read_model(model, directory, defaults));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("models[" + std::to_string(entries.size()) + "]: " + e.what());
    }
  }
  return ModelRegistryConfig(std::move(entries), std::move(default_id));
}

ModelManager::ModelManager(ModelRegistryConfig registry, Loader load)
    : registry_(std::move(registry)), load_(std::move(load)) {}

bool ModelManager::activate(const ModelEntryConfig& entry, std::string& error) {
  if (active_.load() == &entry) return true;

  active_.store(nullptr);
  session_.reset();
  std::string load_error;
  session_ = load_(entry, load_error);
  if (!session_) {
    error = "Could not load model '" + entry.id + "'" + (load_error.empty() ? "" : ": " + load_error);
    return false;
  }
  active_.store(&entry);
  return true;
}

bool ModelManager::preload(std::string& error) {
  std::lock_guard lock(session_mutex_);
  return activate(registry_.default_model(), error);
}

bool ModelManager::with_model(std::string_view id, const std::function<void(ModelSession&)>& use,
                              std::string& error) {
  const auto* entry = registry_.find(id);
  if (!entry) {
    error = "Model '" + std::string(id) + "' not found";
    return false;
  }

  std::lock_guard lock(session_mutex_);
  if (!activate(*entry, error)) return false;
  use(*session_);
  return true;
}

ServerCallbacks ModelManager::server_callbacks() {
  ServerCallbacks callbacks;
  callbacks.models.reserve(registry_.models().size());
  for (const auto& model : registry_.models()) {
    callbacks.models.push_back({model.id, model.context_length, model.max_output_tokens,
                                model.sampling_defaults});
  }
  callbacks.with_model = [this](std::string_view id, const auto& use, std::string& error) {
    return with_model(id, use, error);
  };
  callbacks.active_model = [this] {
    const auto* entry = active_.load();
    return entry ? entry->id : std::string{};
  };
  return callbacks;
}

} // namespace rdna4
