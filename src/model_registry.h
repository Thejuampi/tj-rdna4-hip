#pragma once

#include "server.h"

#include <atomic>
#include <cstdint>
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
  int max_output_tokens = 32768;
  bool use_spec = true;
  bool use_graphs = true;
  SamplerParams sampling_defaults;
  std::optional<ProjectorConfig> projector;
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

// Relative paths in the file are resolved from its directory.
ModelRegistryConfig load_models_config(const std::string& path,
                                       const ModelEntryConfig& defaults = {});

/// Owns one backend session and serializes access until each request finishes.
class ModelManager {
public:
  using Loader = std::function<std::unique_ptr<ModelSession>(const ModelEntryConfig&,
                                                              std::string& error)>;

  ModelManager(ModelRegistryConfig registry, Loader load);

  const std::string& default_model_id() const { return registry_.default_model().id; }
  bool preload(std::string& error);
  bool with_model(std::string_view id, const std::function<void(ModelSession&)>& use,
                  std::string& error);
  // The manager must outlive the server using these callbacks.
  ServerCallbacks server_callbacks();

private:
  // Requires session_mutex_. Publish the new entry only after a successful load.
  bool activate(const ModelEntryConfig& entry, std::string& error);

  const ModelRegistryConfig registry_;
  Loader load_;
  std::mutex session_mutex_;
  std::unique_ptr<ModelSession> session_;
  std::atomic<const ModelEntryConfig*> active_{nullptr};
};

} // namespace rdna4
