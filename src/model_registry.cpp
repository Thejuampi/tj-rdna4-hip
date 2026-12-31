#include "model_registry.h"
#include "common.h"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace rdna4 {
namespace {

void check_keys(const json::Value& object, std::string_view section,
                std::initializer_list<std::string_view> allowed) {
  if (!object.is_object()) throw std::invalid_argument(std::string(section) + " must be an object");
  for (const auto& [key, value] : object.as_object()) {
    if (key.find('\0') != std::string::npos) {
      throw std::invalid_argument(std::string(section) + " key contains a NUL character");
    }
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      throw std::invalid_argument("unknown " + std::string(section) + " field '" + key + "'");
    }
  }
}

std::string string_field(const json::Value& object, const char* name) {
  const auto* value = object.get(name);
  if (!value) return {};
  if (!value->is_string()) throw std::invalid_argument(std::string(name) + " must be a string");
  if (value->as_string().find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string(name) + " contains a NUL character");
  }
  return value->as_string();
}

std::filesystem::path resolve_path(const std::filesystem::path& directory, const std::string& raw) {
  if (raw.empty()) return {};
  return directory / std::u8string(raw.begin(), raw.end());
}

int integer_field(const json::Value& object, const char* name, int fallback,
                  int min = 0, int max = std::numeric_limits<int>::max()) {
  const auto* value = object.get(name);
  if (!value) return fallback;
  if (!value->is_int() || value->as_int() < min || value->as_int() > max) {
    throw std::invalid_argument(std::string(name) + " must be an integer in [" +
                                std::to_string(min) + ", " + std::to_string(max) + "]");
  }
  return static_cast<int>(value->as_int());
}

template<typename T>
T cli_number(std::string_view flag, std::string_view text) {
  T value{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument(std::string(flag) + " requires a valid " +
                                (std::is_integral_v<T> ? "integer" : "number"));
  }
  return value;
}

// The JSON parser has already validated UTF-8. Check Unicode whitespace and
// control characters independently of the process locale.
bool host_has_space_or_control(std::string_view host) {
  while (!host.empty()) {
    const auto lead = static_cast<unsigned char>(host.front());
    host.remove_prefix(1);
    if (lead <= ' ' || lead == 0x7f) return true;
    if (lead < 0xc0) continue;
    uint32_t cp = lead & (lead < 0xe0 ? 0x1f : lead < 0xf0 ? 0x0f : 0x07);
    while (!host.empty() && (host.front() & 0xc0) == 0x80) {
      cp = (cp << 6) | (host.front() & 0x3f);
      host.remove_prefix(1);
    }
    if ((cp >= 0x80 && cp <= 0xa0) || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000) return true;
  }
  return false;
}

void validate_host(std::string_view host, const std::string& label) {
  if (host.empty() || host_has_space_or_control(host)) {
    throw std::invalid_argument(label + " must be non-empty and contain no whitespace or control characters");
  }
}

void validate_effort(std::string_view effort, const std::string& label) {
  if (!valid_default_effort(effort)) {
    throw std::invalid_argument(label + " must be low, medium, high or xhigh");
  }
}

SpecSample spec_mode(std::string_view mode, const std::string& label) {
  if (mode == "wmma") return SpecSample::Wmma;
  if (mode == "reject") return SpecSample::Reject;
  if (mode == "off") return SpecSample::Off;
  throw std::invalid_argument(label + " must be wmma, reject or off");
}

// Keep validation in the HTTP sampler, but give startup errors a field and bounds.
void validate_sample_field(const std::string& key, const json::Value& value, const std::string& label) {
  try {
    SamplerParams::from_json(json::Value::object({{key, value}}));
  } catch (const std::invalid_argument&) {
    const char* rule = "a finite number";
    if (key == "temperature") rule = "a number in [0, 10]";
    else if (key == "top_p") rule = "a number in (0, 1]";
    else if (key == "min_p") rule = "a number in [0, 1]";
    else if (key == "top_k" || key == "seed") rule = "a non-negative integer";
    else if (key == "repetition_penalty") rule = "a positive finite number";
    throw std::invalid_argument(label + " must be " + rule);
  }
}

SamplerParams read_sampler(const json::Value& fields, SamplerParams defaults, bool strict) {
  integer_field(fields, "top_k", defaults.top_k);
  if (strict) {
    for (const auto& [key, value] : fields.as_object()) {
      if (key == "reasoning_effort" || key == "spec_sample") continue;
      if (!value.is_number()) throw std::invalid_argument(key + " must be a number");
    }
  }
  try {
    return SamplerParams::from_json(fields, defaults);
  } catch (const std::invalid_argument&) {
    for (const auto& [key, value] : fields.as_object()) validate_sample_field(key, value, key);
    throw;
  }
}

bool bool_field(const json::Value& object, const char* name, bool fallback) {
  const auto* value = object.get(name);
  if (!value) return fallback;
  if (!value->is_bool()) throw std::invalid_argument(std::string(name) + " must be a boolean");
  return value->as_bool();
}

ProjectorConfig read_projector(const json::Value& obj, const std::filesystem::path& directory) {
  if (!obj.is_object()) throw std::invalid_argument("projector must be an object or null");
  ProjectorConfig p;
  const auto* path = obj.get("path");
  if (!path || !path->is_string() || path->as_string().empty()) {
    throw std::invalid_argument("projector.path must be a non-empty string");
  }
  const auto& raw = path->as_string();
  if (raw.find('\0') != std::string::npos) {
    throw std::invalid_argument("projector.path contains a NUL character");
  }
  const auto resolved = resolve_path(directory, raw).u8string();
  p.path.assign(resolved.begin(), resolved.end());

  const auto device = obj.get_str("device");
  if (device == "cpu") p.device = ProjectorDevice::CPU;
  else if (device == "gpu") p.device = ProjectorDevice::GPU;
  else throw std::invalid_argument("projector.device is required and must be exactly 'cpu' or 'gpu'");

  for (const auto& [key, value] : obj.as_object()) {
    if (key == "path" || key == "device") continue;
    auto positive = [&]<typename T>(T& field) {
      if (!value.is_int() || value.as_int() <= 0 || !std::in_range<T>(value.as_int())) {
        throw std::invalid_argument("projector." + key + " must be a positive integer in range");
      }
      field = static_cast<T>(value.as_int());
    };
    if (key == "image_min_tokens") positive(p.image_min_tokens);
    else if (key == "image_max_tokens") positive(p.image_max_tokens);
    else if (key == "threads") positive(p.threads);
    else if (key == "max_images") positive(p.max_images);
    else if (key == "max_image_pixels") positive(p.max_image_pixels);
    else if (key == "max_image_bytes") positive(p.max_image_bytes);
    else throw std::invalid_argument("unknown projector field '" + key + "'");
  }
  return p;
}

// This also covers single-model entries constructed directly by the CLI.
void validate_projector(const ProjectorConfig& p, const std::string& label) {
  if (p.path.empty() || p.path.find('\0') != std::string::npos) {
    throw std::invalid_argument(label + ".path must be non-empty and contain no NUL characters");
  }
  if (p.device != ProjectorDevice::CPU && p.device != ProjectorDevice::GPU) {
    throw std::invalid_argument(label + ".device must be CPU or GPU");
  }
  // Match GGML_MAX_N_THREADS without introducing a ggml header dependency.
  if (p.threads < 1 || p.threads > 512) {
    throw std::invalid_argument(label + ".threads must be in [1, 512]");
  }
  if (p.max_images < 1 || p.max_images > 1024) {
    throw std::invalid_argument(label + ".max_images must be in [1, 1024]");
  }

  // The decoder takes signed byte counts, including up to four bytes per pixel.
  constexpr auto max_int = std::numeric_limits<int>::max();
  if (!p.max_image_pixels || p.max_image_pixels > max_int / 4) {
    throw std::invalid_argument(label + ".max_image_pixels must be positive and fit a decoded RGBA image in INT_MAX bytes");
  }
  if (!p.max_image_bytes || p.max_image_bytes > max_int) {
    throw std::invalid_argument(label + ".max_image_bytes must be in [1, INT_MAX]");
  }
  auto tokens = [&](int n, const char* name) {
    if (n != -1 && (n <= 0 || n > max_int / p.max_images)) {
      throw std::invalid_argument(label + "." + name + " must be positive and fit an int across max_images");
    }
  };
  tokens(p.image_min_tokens, "image_min_tokens");
  tokens(p.image_max_tokens, "image_max_tokens");
  if (p.image_max_tokens != -1 && p.image_min_tokens > p.image_max_tokens) {
    throw std::invalid_argument(label + ".image_min_tokens cannot exceed image_max_tokens");
  }
}

ModelEntryConfig read_model(const json::Value& model, const std::filesystem::path& directory,
                            const ModelEntryConfig& defaults) {
  check_keys(model, "model", {"id", "model", "tokenizer", "draft", "hsaco", "weight_delta", "max_ctx", "max_output_tokens", "use_spec", "use_graphs", "initial_kv_tokens", "fp32_scales", "projector", "sampling_defaults"});

  auto read_path = [&](const char* name, const std::string& fallback = {}) {
    if (!model.contains(name)) return fallback;
    return resolve_path(directory, string_field(model, name)).string();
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
  entry.initial_kv_tokens = integer_field(model, "initial_kv_tokens", defaults.initial_kv_tokens, 1, entry.context_length);
  entry.fp32_scales = bool_field(model, "fp32_scales", defaults.fp32_scales);
  // A projector belongs to one registry entry. Never inherit a CLI projector.
  entry.projector.reset();
  if (const auto* p = model.get("projector"); p && !p->is_null()) {
    entry.projector = read_projector(*p, directory);
  }
  if (const auto* sampling = model.get("sampling_defaults")) {
    if (!sampling->is_object()) throw std::invalid_argument("sampling_defaults must be an object");
    check_keys(*sampling, "sampling_defaults", {"temperature", "top_p", "min_p", "top_k", "repetition_penalty", "frequency_penalty", "presence_penalty", "seed"});
    try {
      entry.sampling_defaults = read_sampler(*sampling, defaults.sampling_defaults, true);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(std::string("sampling_defaults.") + e.what());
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
    if (entry.initial_kv_tokens <= 0 || entry.initial_kv_tokens > entry.context_length) {
      throw std::invalid_argument(label + ".initial_kv_tokens must be in [1, max_ctx]");
    }
    if (entry.max_output_tokens <= 0) throw std::invalid_argument(label + ".max_output_tokens must be positive");
    if (entry.projector) validate_projector(*entry.projector, label + ".projector");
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

bool AppCliOverrides::parse_option(std::string_view flag, const std::function<std::string_view()>& next) {
  if (flag == "--host") {
    host = next();
    validate_host(*host, "--host");
  } else if (flag == "--port") {
    port = cli_number<int>(flag, next());
    if (*port < 1 || *port > 65535) throw std::invalid_argument("--port must be in [1, 65535]");
  } else if (flag == "--max-slots") {
    const auto value = next();
    if (value != "1" && value != "2") throw std::invalid_argument("--max-slots must be 1 or 2");
    max_slots = value == "2" ? 2 : 1;
  } else if (flag == "--lazy-load") {
    lazy_load = true;
  } else if (flag == "--no-lazy-load") {
    lazy_load = false;
  } else if (flag == "--init-kv") {
    initial_kv_tokens = cli_number<int>(flag, next());
    if (*initial_kv_tokens <= 0) throw std::invalid_argument("--init-kv requires a positive integer");
  } else if (flag == "--fp32-scales") {
    fp32_scales = true;
  } else if (flag == "--no-fp32-scales") {
    fp32_scales = false;
  } else if (flag == "--kv-cache-dir") {
    kv_cache_dir = next();
  } else if (flag == "--kv-cache-mib" || flag == "--context-cache-mib") {
    int mib = cli_number<int>(flag, next());
    if (mib < 0) throw std::invalid_argument(std::string(flag) + " requires a non-negative integer");
    (flag == "--kv-cache-mib" ? kv_cache_mib : context_cache_mib) = mib;
  } else if (flag == "--default-reasoning-effort") {
    reasoning_effort = next();
    validate_effort(*reasoning_effort, "--default-reasoning-effort");
  } else if (flag == "--spec-sample" || flag.starts_with("--spec-sample=")) {
    spec_sample = spec_mode(flag == "--spec-sample" ? next() : flag.substr(flag.find('=') + 1),
                            "--spec-sample");
  } else {
    const char* key;
    if (flag == "--default-temp") key = "temperature";
    else if (flag == "--default-top-p") key = "top_p";
    else if (flag == "--default-min-p") key = "min_p";
    else if (flag == "--default-top-k") key = "top_k";
    else if (flag == "--default-rep-penalty") key = "repetition_penalty";
    else return false;
    json::Value value = flag == "--default-top-k" ? json::Value(cli_number<int>(flag, next()))
                                                  : json::Value(cli_number<double>(flag, next()));
    validate_sample_field(key, value, std::string(flag));
    sampling.set(key, value);
  }
  return true;
}

std::optional<std::filesystem::path> discover_models_config(const std::filesystem::path& exe_dir) {
  auto path = exe_dir / "models.config.json";
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) return path;
  return std::nullopt;
}

AppConfig resolve_app_config(ModelEntryConfig defaults, const AppCliOverrides& cli,
                             const json::Value* root, const std::filesystem::path& directory) {
  ServerConfig server;
  KvCacheConfig cache;
  SamplingConfig sampling;
  sampling.defaults = defaults.sampling_defaults;
  if (root) check_keys(*root, "models config", {"default_model", "models", "server", "kv_cache", "sampling"});

  auto section = [&](const char* name, std::initializer_list<std::string_view> keys, auto read) {
    const auto* obj = root ? root->get(name) : nullptr;
    if (!obj) return;
    check_keys(*obj, name, keys);
    try {
      read(*obj);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(std::string(name) + "." + e.what());
    }
  };
  section("server", {"enabled", "host", "port", "lazy_load", "max_slots"}, [&](const json::Value& obj) {
    server.enabled = bool_field(obj, "enabled", server.enabled);
    if (obj.contains("host")) {
      server.host = string_field(obj, "host");
      validate_host(server.host, "host");
    }
    server.port = integer_field(obj, "port", server.port, 1, 65535);
    server.max_slots = integer_field(obj, "max_slots", server.max_slots, 1, 2);
    server.lazy_load = bool_field(obj, "lazy_load", server.lazy_load);
  });
  section("kv_cache", {"enabled", "directory", "max_mib", "context_cache_mib"}, [&](const json::Value& obj) {
    const auto raw = string_field(obj, "directory");
    if (bool_field(obj, "enabled", !raw.empty())) {
      if (raw.empty()) throw std::invalid_argument("directory must be non-empty when kv_cache.enabled is true");
      cache.directory = resolve_path(directory, raw);
    }
    cache.max_mib = integer_field(obj, "max_mib", cache.max_mib);
    cache.context_cache_mib = integer_field(obj, "context_cache_mib", cache.context_cache_mib);
  });
  section("sampling", {"temperature", "top_p", "min_p", "top_k", "repetition_penalty",
                       "frequency_penalty", "presence_penalty", "seed", "reasoning_effort", "spec_sample"},
          [&](const json::Value& obj) {
    if (obj.contains("reasoning_effort")) {
      sampling.reasoning_effort = string_field(obj, "reasoning_effort");
      validate_effort(sampling.reasoning_effort, "reasoning_effort");
    }
    if (obj.contains("spec_sample")) {
      sampling.spec_sample = spec_mode(string_field(obj, "spec_sample"), "spec_sample");
    }
    sampling.defaults = read_sampler(obj, sampling.defaults, true);
  });

  // Validate JSON settings before applying overrides, even for shadowed fields.
  if (cli.host) server.host = *cli.host;
  if (cli.port) server.port = *cli.port;
  if (cli.max_slots) server.max_slots = *cli.max_slots;
  if (cli.lazy_load) server.lazy_load = *cli.lazy_load;
  if (cli.initial_kv_tokens) defaults.initial_kv_tokens = *cli.initial_kv_tokens;
  if (cli.fp32_scales) defaults.fp32_scales = *cli.fp32_scales;
  if (cli.kv_cache_dir) cache.directory = *cli.kv_cache_dir;
  if (cli.kv_cache_mib) cache.max_mib = *cli.kv_cache_mib;
  if (cli.context_cache_mib) cache.context_cache_mib = *cli.context_cache_mib;
  if (cli.reasoning_effort) sampling.reasoning_effort = *cli.reasoning_effort;
  if (cli.spec_sample) sampling.spec_sample = *cli.spec_sample;
  if (!cli.sampling.empty()) sampling.defaults = SamplerParams::from_json(cli.sampling, sampling.defaults);
  defaults.sampling_defaults = sampling.defaults;
  if (!root) return {server, cache, sampling, ModelRegistryConfig({defaults})};

  const auto* models = root->get("models");
  if (!models || !models->is_array()) throw std::invalid_argument("models must be a non-empty array");

  std::optional<std::string> default_id;
  if (root->contains("default_model")) default_id = string_field(*root, "default_model");

  std::vector<ModelEntryConfig> entries;
  entries.reserve(models->as_array().size());
  for (const auto& model : models->as_array()) {
    try {
      auto entry = read_model(model, directory, defaults);
      // Explicit CLI overrides have the highest priority, including over per-model JSON.
      if (cli.initial_kv_tokens) entry.initial_kv_tokens = *cli.initial_kv_tokens;
      if (cli.fp32_scales) entry.fp32_scales = *cli.fp32_scales;
      if (!cli.sampling.empty()) entry.sampling_defaults = SamplerParams::from_json(cli.sampling, entry.sampling_defaults);
      entries.push_back(std::move(entry));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("models[" + std::to_string(entries.size()) + "]: " + e.what());
    }
  }
  return {server, cache, sampling, ModelRegistryConfig(std::move(entries), std::move(default_id))};
}

AppConfig load_app_config(const std::filesystem::path& path, const ModelEntryConfig& defaults,
                          const AppCliOverrides& cli) {
  if (path.native().find(std::filesystem::path::value_type{}) != std::string::npos) {
    throw std::invalid_argument("models config path contains a NUL character");
  }
  const auto utf8 = path.u8string();
  const std::string label = "models config '" + std::string(utf8.begin(), utf8.end()) + "'";
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + label);
  const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto input = std::string_view(contents);
  if (input.starts_with("\xEF\xBB\xBF")) input.remove_prefix(3);
  json::Value root;
  std::string error;
  if (!json::try_parse(input, root, &error)) throw std::runtime_error(label + ": invalid JSON: " + error);
  try {
    return resolve_app_config(defaults, cli, &root, std::filesystem::absolute(path).parent_path());
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(label + ": " + e.what());
  }
}

ModelRegistryConfig load_models_config(const std::string& path, const ModelEntryConfig& defaults) {
  return load_app_config(path, defaults).registry;
}

void ModelManager::publish_dflash_state() noexcept {
  DFlashStatus state = DFlashStatus::Idle;
  if (session_) {
    try {
      const auto value = session_->dflash_state();
      if (value == "active") state = DFlashStatus::Active;
      else if (value == "off") state = DFlashStatus::Off;
      else if (value == "unavailable") state = DFlashStatus::Unavailable;
      else if (value != "idle") state = DFlashStatus::Unknown;
    } catch (...) {
      state = DFlashStatus::Unknown;
    }
  }
  try {
    std::lock_guard lock(dflash_metrics_mutex_);
    dflash_metrics_ = session_ ? session_->dflash_metrics() : json::Value::object();
  } catch (...) {}
  dflash_state_.store(state, std::memory_order_release);
}

ModelManager::ModelManager(ModelRegistryConfig registry, Loader load)
    : registry_(std::move(registry)), load_(std::move(load)) {}

bool ModelManager::activate(const ModelEntryConfig& entry, std::string& error) {
  if (active_.load() == &entry) return true;

  active_.store(nullptr, std::memory_order_release);
  dflash_state_.store(DFlashStatus::Idle, std::memory_order_release);
  session_.reset();
  std::string load_error;
  session_ = load_(entry, load_error);
  if (!session_) {
    error = "Could not load model '" + entry.id + "'" + (load_error.empty() ? "" : ": " + load_error);
    return false;
  }
  ++epoch_;
  publish_dflash_state();
  active_.store(&entry, std::memory_order_release);
  return true;
}

ModelLease ModelManager::lease_model(std::string_view id, std::string& error) {
  const auto* entry = registry_.find(id);
  if (!entry) {
    error = "Model '" + std::string(id) + "' not found";
    return {};
  }
  auto lock = std::make_shared<std::unique_lock<std::mutex>>(session_mutex_);
  if (!activate(*entry, error)) return {};
  // Alias the shared lock. No second session can be activated until the
  // scheduler has drained the backend and dropped every reference to it.
  return {std::shared_ptr<ModelSession>(std::move(lock), session_.get()), epoch_};
}

void ModelManager::unload() {
  std::lock_guard lock(session_mutex_);
  active_.store(nullptr);
  session_.reset();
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
  try {
    use(*session_);
  } catch (...) {
    publish_dflash_state();
    throw;
  }
  publish_dflash_state();
  return true;
}

ServerCallbacks ModelManager::server_callbacks() {
  ServerCallbacks callbacks;
  callbacks.models.reserve(registry_.models().size());
  for (const auto& model : registry_.models()) {
    RegisteredModelInfo info{model.id, model.context_length, model.max_output_tokens,
                             model.sampling_defaults};
    if (model.projector) {
      info.has_projector = true;
      info.max_images = static_cast<uint32_t>(model.projector->max_images);
      info.max_image_bytes = model.projector->max_image_bytes;
    }
    callbacks.models.push_back(std::move(info));
  }
  callbacks.with_model = [this](std::string_view id, const auto& use, std::string& error) {
    return with_model(id, use, error);
  };
  callbacks.lease_model = [this](std::string_view id, std::string& error) {
    return lease_model(id, error);
  };
  callbacks.unload_model = [this] { unload(); };
  callbacks.active_model = [this] {
    const auto* entry = active_.load();
    return entry ? entry->id : std::string{};
  };
  callbacks.dflash_status = [this] {
    json::Value result;
    { std::lock_guard lock(dflash_metrics_mutex_); result = dflash_metrics_; }
    const auto* entry = active_.load(std::memory_order_acquire);
    result.set("model", entry ? json::Value(entry->id) : json::Value());
    const auto state = dflash_state_.load(std::memory_order_acquire);
    if (!entry) result = json::Value::object();
    result.set("model", entry ? json::Value(entry->id) : json::Value());
    result.set("enabled", entry && entry->use_spec && !entry->draft_path.empty());
    result.set("loaded", state == DFlashStatus::Active);
    result.set("snapshot", "last_completed_request_or_load");
    switch (state) {
      case DFlashStatus::Active: result.set("state", "active"); break;
      case DFlashStatus::Off: result.set("state", "off"); break;
      case DFlashStatus::Unavailable: result.set("state", "unavailable"); break;
      case DFlashStatus::Unknown: result.set("state", "unknown"); break;
      case DFlashStatus::Idle: default: result.set("state", "idle"); break;
    }
    return result;
  };
  return callbacks;
}

} // namespace rdna4
