#pragma once

#include "server.h"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>

namespace rdna4 {

enum class ProjectorDevice { CPU, GPU };

struct ProjectorConfig {
  std::string path;
  ProjectorDevice device = ProjectorDevice::CPU;
  int image_min_tokens = -1;
  int image_max_tokens = -1;
  int threads = 4;
  int max_images = 8;
  uint64_t max_image_pixels = 16777216;
  uint64_t max_image_bytes = 16777216;
  bool on_demand = false;
  std::string media_marker; // Empty uses "<__media__>" (must match projector default_marker if non-empty).
  bool vulkan_fp16 = false; // Explicit opt-in for Vulkan FP16 matmul accumulation; default false (FP32) on RDNA4.
};

struct ModelEntryConfig {
  ModelEntryConfig();

  std::string id;
  std::string model_path;
  std::string tokenizer_path;
  std::string draft_path;
  std::string hsaco_path;
  std::string weight_delta_path;
  int context_length;
  int max_output_tokens = 65536;
  bool use_spec = true;
  bool use_graphs = true;
  SamplerParams sampling_defaults;
  std::optional<ProjectorConfig> projector;
  bool eager_projector() const { return projector && !projector->on_demand; }
};

class ModelRegistryConfig {
public:
  explicit ModelRegistryConfig(std::vector<ModelEntryConfig> models,
                               std::optional<std::string> default_id = std::nullopt);

  const std::vector<ModelEntryConfig>& models() const { return models_; }
  const ModelEntryConfig& default_model() const { return models_[default_index_]; }
  const ModelEntryConfig* find(std::string_view id) const;

private:
  std::vector<ModelEntryConfig> models_;
  size_t default_index_ = 0;
};

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 8090;
  bool lazy_load = false;
  int max_slots = 1;
};

struct KvCacheConfig {
  std::filesystem::path directory; // Empty when persistence is disabled.
  int max_mib = 8192;
  int context_cache_mib = 2304;
};

struct SamplingConfig {
  SamplerParams defaults;
  std::string reasoning_effort = kDefaultReasoningEffort;
  SpecSample spec_sample = SpecSample::Wmma;
};

struct AppConfig {
  ServerConfig server;
  KvCacheConfig kv_cache;
  SamplingConfig sampling;
  ModelRegistryConfig registry;
};

struct AppCliOverrides {
  std::optional<std::string> host;
  std::optional<int> port;
  std::optional<bool> lazy_load;
  std::optional<int> max_slots;
  std::optional<std::string> kv_cache_dir;
  std::optional<int> kv_cache_mib;
  std::optional<int> context_cache_mib;
  std::optional<std::string> reasoning_effort;
  std::optional<SpecSample> spec_sample;
  // Only explicitly supplied --default-* fields, keyed like the HTTP sampler.
  json::Value sampling = json::Value::object();

  // Returns false without consuming a value for unrelated arguments.
  bool parse_option(std::string_view flag, const std::function<std::string_view()>& next);
};

// With no JSON document, defaults describes the CLI's single model.
AppConfig resolve_app_config(ModelEntryConfig defaults, const AppCliOverrides& cli,
                             const json::Value* root = nullptr, const std::filesystem::path& directory = {});
std::optional<std::filesystem::path> discover_models_config(const std::filesystem::path& exe_dir);
AppConfig load_app_config(const std::filesystem::path& path, const ModelEntryConfig& defaults = {},
                          const AppCliOverrides& cli = {});

// Relative paths in the file are resolved from its directory.
ModelRegistryConfig load_models_config(const std::string& path,
                                       const ModelEntryConfig& defaults = {});

/// Owns one session. A batch of same-model requests shares one registry pin.
class ModelManager {
public:
  enum class HotSwapStatus { Incompatible, Swapped, Failed };
  using Loader = std::function<std::unique_ptr<ModelSession>(const ModelEntryConfig&,
                                                              std::string& error)>;
  using Swapper = std::function<HotSwapStatus(ModelSession&,
                                              const ModelEntryConfig& from,
                                              const ModelEntryConfig& to,
                                              std::string& error)>;

  ModelManager(ModelRegistryConfig registry, Loader load, Swapper swap = {});

  const std::string& default_model_id() const { return registry_.default_model().id; }
  bool preload(std::string& error);
  ModelLease lease_model(std::string_view id, std::string& error);
  void unload();
  bool with_model(std::string_view id, const std::function<void(ModelSession&)>& use,
                  std::string& error);
  // The manager must outlive the server using these callbacks.
  ServerCallbacks server_callbacks();

private:
  // Requires session_mutex_. Publish the new entry only after a successful load.
  bool activate(const ModelEntryConfig& entry, std::string& error);

  const ModelRegistryConfig registry_;
  Loader load_;
  Swapper swap_;
  std::mutex session_mutex_;
  std::unique_ptr<ModelSession> session_;
  uint64_t epoch_ = 0;
  std::atomic<const ModelEntryConfig*> active_{nullptr};
};

} // namespace rdna4
