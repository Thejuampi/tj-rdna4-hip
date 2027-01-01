// Startup configuration only. No model, network or HIP runtime required.
#include "model_registry.h"

#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace rdna4;
namespace fs = std::filesystem;

#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)

struct Fixture {
  fs::path dir = fs::temp_directory_path() / ("rdna4-config-" + std::to_string(std::random_device{}()));
  fs::path file = dir / "models.config.json";

  Fixture() { CHECK(fs::create_directory(dir)); }
  ~Fixture() {
    std::error_code ec;
    fs::remove(file, ec);
    fs::remove(dir, ec);
  }
  void write(std::string_view contents) const {
    std::ofstream out(file, std::ios::binary);
    out << contents;
    out.close();
    CHECK(out);
  }
};

void rejects(std::string_view expected, auto action) {
  try {
    action();
  } catch (const std::exception& e) {
    if (std::string_view(e.what()).find(expected) != std::string_view::npos) return;
    throw std::runtime_error("expected '" + std::string(expected) + "', got " + e.what());
  }
  throw std::runtime_error("expected error containing " + std::string(expected));
}

AppCliOverrides flags(std::initializer_list<std::string_view> args) {
  AppCliOverrides cli;
  auto it = args.begin();
  while (it != args.end()) {
    const auto flag = *it++;
    CHECK(cli.parse_option(flag, [&] {
      CHECK(it != args.end());
      return *it++;
    }));
  }
  return cli;
}

constexpr auto legacy = R"({"default_model":"b","models":[
  {"id":"a","model":"a.gguf"},{"id":"b","model":"weights/b.gguf","sampling_defaults":{"top_k":5}}
]})";

void discovery_and_legacy(const Fixture& f) {
  CHECK(!discover_models_config(f.dir));
  rejects("cannot open", [&] { load_app_config(f.file); });
  CHECK(fs::create_directory(f.file));
  CHECK(!discover_models_config(f.dir));
  CHECK(fs::remove(f.file));

  for (auto bom : {"", "\xef\xbb\xbf"}) {
    f.write(std::string(bom) + legacy);
    CHECK(discover_models_config(f.dir) == f.file);
    auto app = load_app_config(f.file);
    CHECK(app.server.max_slots == 1);
    CHECK(app.server.host == "127.0.0.1" && app.server.port == 8090 && !app.server.lazy_load);
    CHECK(app.kv_cache.directory.empty() && app.kv_cache.max_mib == 8192 && app.kv_cache.context_cache_mib == 2304);
    CHECK(app.sampling.spec_sample == SpecSample::Wmma && app.sampling.reasoning_effort == "high");
    auto p = app.registry.models().front().sampling_defaults;
    CHECK(p.temp == 0 && p.top_p == 1 && p.min_p == 0 && p.top_k == 0 && !p.has_penalties() && !p.has_seed);
    CHECK(app.registry.default_model().id == "b" && app.registry.default_model().sampling_defaults.top_k == 5);

    ModelEntryConfig defaults;
    defaults.context_length = 1234;
    defaults.draft_path = "cli.gguf";
    defaults.sampling_defaults.temp = 0.4;
    defaults.sampling_defaults.top_k = 42;
    auto reg = load_models_config(f.file.string(), defaults);
    CHECK(reg.models().size() == 2 && reg.find("a")->sampling_defaults.top_k == 42);
    auto& b = reg.default_model();
    CHECK(b.id == "b" && b.context_length == 1234 && b.draft_path == "cli.gguf");
    CHECK(b.sampling_defaults.temp == 0.4 && b.sampling_defaults.top_k == 5);
    CHECK(fs::path(b.model_path) == f.dir / "weights/b.gguf");
  }
}

constexpr auto full = R"({
  "server":{"max_slots":2,"host":"localhost","port":65535,"lazy_load":false},
  "kv_cache":{"directory":"data/\u7f13\u5b58/kv","max_mib":512,"context_cache_mib":128},
  "sampling":{"temperature":0.7,"top_p":0.85,"min_p":0.1,"top_k":48,
              "repetition_penalty":1.2,"frequency_penalty":-0.1,"presence_penalty":0.4,
              "seed":17,"reasoning_effort":"low","spec_sample":"off"},
  "default_model":"custom",
  "models":[{"id":"plain","model":"plain.gguf"},
            {"id":"custom","model":"nested/weights/model.gguf","tokenizer":"nested/tokenizer.json",
             "sampling_defaults":{"temperature":0.9,"top_k":7,"seed":0}}]
})";

void precedence(const Fixture& f) {
  f.write(full);
  auto app = load_app_config(f.file);
  CHECK(app.server.max_slots == 2);
  CHECK(load_app_config(f.file, {}, flags({"--max-slots","1"})).server.max_slots == 1);
  auto slots = json::parse(full);
  slots.get("server")->set("max_slots", 1);
  CHECK(resolve_app_config({}, {}, &slots).server.max_slots == 1);
  CHECK(resolve_app_config({}, flags({"--max-slots","2"}), &slots).server.max_slots == 2);
  CHECK(app.server.host == "localhost" && app.server.port == 65535 && !app.server.lazy_load);
  CHECK(app.kv_cache.directory == f.dir / u8"data/\u7f13\u5b58/kv");
  CHECK(app.kv_cache.max_mib == 512 && app.kv_cache.context_cache_mib == 128);
  CHECK(app.sampling.spec_sample == SpecSample::Off && app.sampling.reasoning_effort == "low");
  CHECK(fs::path(app.registry.default_model().model_path) == f.dir / "nested/weights/model.gguf");
  CHECK(fs::path(app.registry.default_model().tokenizer_path) == f.dir / "nested/tokenizer.json");
  auto p = app.registry.find("plain")->sampling_defaults;
  CHECK(p.temp == 0.7 && p.top_p == 0.85 && p.min_p == 0.1 && p.top_k == 48 && p.penalty == 1.2);
  CHECK(p.frequency == -0.1 && p.presence == 0.4 && p.has_seed && p.seed == 17);
  CHECK(load_models_config(f.file.string()).default_model().sampling_defaults.top_p == 0.85);

  const auto root = json::parse(full);
  for (auto flag : {"--default-temp", "--default-top-p", "--default-min-p", "--default-top-k",
                    "--default-rep-penalty"}) {
    std::string_view key = flag;
    auto cli = flags({key, key == "--default-top-k" ? "0" : "0.3"});
    auto one = resolve_app_config({}, cli, &root, f.dir);
    const auto& s = one.registry.find("plain")->sampling_defaults;
    CHECK(s.temp == (key == "--default-temp" ? 0.3 : p.temp));
    CHECK(s.top_p == (key == "--default-top-p" ? 0.3 : p.top_p));
    CHECK(s.min_p == (key == "--default-min-p" ? 0.3 : p.min_p));
    CHECK(s.top_k == (key == "--default-top-k" ? 0 : p.top_k));
    CHECK(s.penalty == (key == "--default-rep-penalty" ? 0.3 : p.penalty));
    CHECK(s.frequency == p.frequency && s.presence == p.presence && s.has_seed && s.seed == p.seed);
    CHECK(one.sampling.spec_sample == SpecSample::Off && one.server.port == 65535 && one.kv_cache.max_mib == 512);
  }

  auto cli = flags({"--host","127.0.0.1","--port","8090","--lazy-load","--kv-cache-dir","local",
                    "--kv-cache-mib","0","--context-cache-mib","2304","--default-reasoning-effort","xhigh",
                    "--spec-sample=wmma","--default-temp","0","--default-top-p","1","--default-top-k","12",
                    "--default-min-p","0","--default-rep-penalty","1"});
  auto all = load_app_config(f.file, {}, cli);
  CHECK(all.server.host == "127.0.0.1" && all.server.port == 8090 && all.server.lazy_load);
  CHECK(all.kv_cache.directory == "local" && all.kv_cache.max_mib == 0 && all.kv_cache.context_cache_mib == 2304);
  CHECK(all.sampling.spec_sample == SpecSample::Wmma && all.sampling.reasoning_effort == "xhigh");
  auto plain = all.registry.find("plain")->sampling_defaults;
  CHECK(plain.temp == 0 && plain.top_p == 1 && plain.top_k == 12 && plain.min_p == 0 && plain.penalty == 1);
  CHECK(plain.has_seed && plain.seed == 17 && plain.frequency == -0.1 && plain.presence == 0.4);
  ModelManager manager(std::move(all.registry), {});
  CHECK(manager.default_model_id() == "custom");
  auto custom = manager.server_callbacks().models.at(1).sampling_defaults;
  CHECK(custom.temp == 0.9 && custom.top_k == 7 && custom.has_seed && custom.seed == 0);
  CHECK(custom.top_p == 1 && custom.frequency == -0.1 && custom.presence == 0.4);
  auto request = SamplerParams::from_json(json::parse(R"({"temperature":0.2,"seed":123})"), custom);
  CHECK(request.temp == 0.2 && request.seed == 123 && request.top_k == 7 && request.top_p == 1);

  ModelEntryConfig model;
  model.id = "single";
  model.model_path = "m.gguf";
  auto single = resolve_app_config(model, flags({"--spec-sample","off","--default-temp",".5","--port","1"}));
  CHECK(single.sampling.spec_sample == SpecSample::Off && single.server.port == 1);
  CHECK(single.registry.default_model().sampling_defaults.temp == 0.5);
}

void cache_and_paths(const Fixture& f) {
  auto root = json::parse(legacy);
  auto cache = [&](std::string_view section, const AppCliOverrides& cli = {}) {
    root.set("kv_cache", json::parse(section));
    return resolve_app_config({}, cli, &root, f.dir).kv_cache;
  };
  CHECK(cache("{}").directory.empty());
  CHECK(cache(R"({"directory":""})").directory.empty());
  CHECK(cache(R"({"enabled":false})").directory.empty());
  CHECK(cache(R"({"enabled":false,"directory":"saved"})").directory.empty());
  CHECK(cache(R"({"enabled":false,"directory":"saved"})", flags({"--kv-cache-dir","cli"})).directory == "cli");
  CHECK(cache(R"({"enabled":true,"directory":"saved"})", flags({"--kv-cache-dir",""})).directory.empty());
  CHECK(cache(R"({"directory":"a/b"})").directory == f.dir / "a/b");
  auto limits = cache(R"({"enabled":true,"directory":"kv","max_mib":2147483647,"context_cache_mib":0})");
  CHECK(limits.directory == f.dir / "kv" && limits.max_mib == INT_MAX && limits.context_cache_mib == 0);
  const auto absolute = f.dir.parent_path() / "other/data";
  root.set("kv_cache", json::Value::object({{"directory", absolute.generic_string()}}));
  root.get("models")->as_array().at(0).set("model", absolute.generic_string());
  root.set("server", json::parse(R"({"port":1,"lazy_load":true})"));
  root.set("sampling", json::parse(R"({"temperature":10,"top_k":2147483647,"reasoning_effort":"medium",
                                      "spec_sample":"wmma","seed":0})"));
  f.write(json::dumps(root));
  auto app = load_app_config(f.file);
  CHECK(app.kv_cache.directory == absolute && fs::path(app.registry.find("a")->model_path) == absolute);
  CHECK(app.server.lazy_load && app.server.port == 1);
  CHECK(app.sampling.defaults.temp == 10 && app.sampling.defaults.top_k == INT_MAX);
  CHECK(app.sampling.defaults.has_seed && app.sampling.defaults.seed == 0);
  CHECK(app.sampling.reasoning_effort == "medium" && app.sampling.spec_sample == SpecSample::Wmma);
  root.get("sampling")->set("spec_sample", "reject");
  f.write(json::dumps(root));
  CHECK(load_app_config(f.file).sampling.spec_sample == SpecSample::Reject);
  CHECK(load_app_config(f.file, {}, flags({"--spec-sample=off"})).sampling.spec_sample == SpecSample::Off);
  CHECK(load_app_config(f.file, {}, flags({"--spec-sample=reject"})).sampling.spec_sample == SpecSample::Reject);
}

void invalid_json(const Fixture& f) {
  for (auto text : {"", "{", "[] trailing", "{\"models\":[}", "null garbage"}) {
    f.write(text);
    rejects("invalid JSON", [&] { load_app_config(f.file); });
    rejects("models.config.json", [&] { load_models_config(f.file.string()); });
  }
  for (auto text : {"[]", "{}", R"({"models":{}})", R"({"models":[]})"}) {
    f.write(text);
    rejects("models", [&] { load_app_config(f.file); });
  }
  struct Case { const char* field; const char* value; };
  const Case bad[] = {
    {"server.host", "null"}, {"server.host", R"("")"}, {"server.host", R"("my host")"},
    {"server.host", R"("x\t")"}, {"server.host", R"("\u007f")"}, {"server.host", R"("x\u0000y")"},
    {"server.host", R"("x\u009fy")"}, {"server.host", R"("x\u00a0y")"}, {"server.host", R"("x\u2003y")"},
    {"server.max_slots","0"}, {"server.max_slots","3"}, {"server.max_slots",R"("2")"},
    {"server.max_slots","2.0"}, {"server.max_slots","true"}, {"server.max_slots","null"},
    {"server.port","0"}, {"server.port","65536"}, {"server.port","-1"}, {"server.port","1.5"},
    {"server.port",R"("8090")"}, {"server.lazy_load","1"},
    {"kv_cache.enabled","0"}, {"kv_cache.directory","false"}, {"kv_cache.directory",R"("bad\u0000dir")"},
    {"kv_cache.max_mib","-1"}, {"kv_cache.max_mib","2147483648"}, {"kv_cache.max_mib","1.5"},
    {"kv_cache.context_cache_mib","-1"}, {"kv_cache.context_cache_mib","2147483648"},
    {"sampling.reasoning_effort",R"("off")"}, {"sampling.reasoning_effort","true"},
    {"sampling.spec_sample",R"("WMMA")"}, {"sampling.spec_sample","false"},
    {"sampling.temperature","-0.1"}, {"sampling.temperature","11"}, {"sampling.temperature","null"},
    {"sampling.top_p","0"}, {"sampling.top_p","1.1"}, {"sampling.min_p","1.5"}, {"sampling.min_p","-1"},
    {"sampling.top_k","-1"}, {"sampling.top_k","2147483648"}, {"sampling.top_k","2.0"},
    {"sampling.repetition_penalty","0"}, {"sampling.frequency_penalty",R"("1")"},
    {"sampling.presence_penalty","false"}, {"sampling.seed","-1"}, {"sampling.seed","null"},
    {"sampling.seed","2.5"}
  };
  auto cli = flags({"--max-slots","2","--port","1234","--kv-cache-dir","cli","--default-temp","0.2"});
  for (auto [field, value] : bad) {
    std::string name(field);
    auto dot = name.find('.');
    auto root = json::parse(legacy);
    root.set(name.substr(0, dot), json::Value::object({{name.substr(dot + 1), json::parse(value)}}));
    rejects(name, [&] { resolve_app_config({}, cli, &root, f.dir); });
  }
  for (auto name : {"server", "kv_cache", "sampling"}) {
    auto root = json::parse(legacy);
    root.set(name, nullptr);
    rejects(name, [&] { resolve_app_config({}, {}, &root); });
    root.set(name, json::Value::object({{"typo", true}}));
    rejects("typo", [&] { resolve_app_config({}, {}, &root); });
  }
  auto root = json::parse(legacy);
  root.set("typo", true);
  rejects("typo", [&] { resolve_app_config({}, {}, &root); });
  for (auto section : {R"({"enabled":true})", R"({"enabled":true,"directory":""})",
                       R"({"enabled":false,"directory":4})", R"({"enabled":false,"directory":"x\u0000"})"}) {
    root = json::parse(legacy);
    root.set("kv_cache", json::parse(section));
    f.write(json::dumps(root));
    rejects("kv_cache.directory", [&] { load_app_config(f.file, {}, cli); });
    rejects("models.config.json", [&] { load_app_config(f.file); });
  }
  for (auto key : {"model","tokenizer","draft","hsaco","weight_delta"}) {
    root = json::parse(legacy);
    root.get("models")->as_array().at(0).set(key, std::string("x\0y", 3));
    rejects("NUL", [&] { resolve_app_config({}, {}, &root); });
  }
  f.write(R"({"models":[{"id":"a","model":"m","sampling_defaults":{"top_k":2147483648}}]})");
  rejects("sampling_defaults.top_k", [&] { load_app_config(f.file); });
}

void invalid_flags() {
  for (auto value : {"0","-1","3","2.0","02","1junk",""}) {
    rejects("--max-slots", [&] { flags({"--max-slots", value}); });
  }
  for (auto value : {"0","-1","65536","10.5","123abc","2147483648",""}) {
    rejects("--port", [&] { flags({"--port", value}); });
  }
  for (auto flag : {"--default-temp","--default-top-p","--default-min-p","--default-top-k",
                    "--default-rep-penalty","--kv-cache-mib","--context-cache-mib"}) {
    for (auto value : {"","-1","abc","1junk","nan","inf","1e999"}) {
      rejects(flag, [&] { flags({flag, value}); });
    }
  }
  rejects("--host", [] { flags({"--host","a b"}); });
  rejects("--default-temp", [] { flags({"--default-temp","11"}); });
  rejects("--default-top-p", [] { flags({"--default-top-p","0"}); });
  rejects("--default-min-p", [] { flags({"--default-min-p","1.1"}); });
  rejects("--default-top-k", [] { flags({"--default-top-k","1.5"}); });
  rejects("--default-top-k", [] { flags({"--default-top-k","2147483648"}); });
  rejects("--default-rep-penalty", [] { flags({"--default-rep-penalty","0"}); });
  rejects("--default-reasoning-effort", [] { flags({"--default-reasoning-effort","off"}); });
  rejects("--spec-sample", [] { flags({"--spec-sample=auto"}); });
  rejects("--spec-sample", [] { flags({"--spec-sample","WMMA"}); });
}

void cpu_vision(const Fixture& f) {
  auto write = [&](std::string_view opts) {
    f.write(std::string(R"({"models":[{"id":"a","model":"a.gguf","projector":{"path":"v.gguf",)") +
            std::string(opts) + "}}]}");
  };
  write(R"("device":"cpu","on_demand":true,"image_max_tokens":256)");
  auto app = load_app_config(f.file);
  const auto& model = app.registry.default_model();
  CHECK(model.projector && !model.eager_projector());
  CHECK(model.projector->image_max_tokens == 256 && model.projector->device == ProjectorDevice::CPU);
  CHECK(model.projector->max_images == model.context_length && model.projector->max_images > 8);
  write(R"("device":"cpu","on_demand":true,"image_max_tokens":256,"max_images":3)");
  CHECK(load_app_config(f.file).registry.default_model().projector->max_images == 3);
  write(R"("device":"gpu","on_demand":true,"image_max_tokens":256,"media_marker":"<img/>","vulkan_fp16":true)");
  {
    const auto app_fp16 = load_app_config(f.file);
    const auto& proj = *app_fp16.registry.default_model().projector;
    CHECK(proj.media_marker == "<img/>" && proj.vulkan_fp16);
  }
  write(R"("device":"gpu","on_demand":true,"image_max_tokens":256,"media_marker":"" )");
  rejects("media_marker", [&] { load_app_config(f.file); });
  write(R"("device":"gpu","on_demand":true,"image_max_tokens":256,"media_marker":123)");
  rejects("media_marker", [&] { load_app_config(f.file); });
  write(R"("device":"gpu","on_demand":true,"image_max_tokens":256,"vulkan_fp16":1)");
  rejects("vulkan_fp16", [&] { load_app_config(f.file); });
  write(R"("device":"cpu")");
  CHECK(load_app_config(f.file).registry.default_model().eager_projector());
  CHECK(load_app_config(f.file).registry.default_model().projector->max_images == 8);
  CHECK(load_app_config(f.file).registry.default_model().projector->media_marker.empty());
  CHECK(!load_app_config(f.file).registry.default_model().projector->vulkan_fp16);
  write(R"("device":"gpu","image_max_tokens":256,"on_demand":true)");
  CHECK(!load_app_config(f.file).registry.default_model().eager_projector());
  write(R"("device":"gpu","on_demand":true)");
  rejects("on_demand", [&] { load_app_config(f.file); });
  write(R"("device":"cpu","on_demand":true)");
  rejects("on_demand", [&] { load_app_config(f.file); });
  write(R"("device":"cpu","on_demand":1)");
  rejects("on_demand", [&] { load_app_config(f.file); });
}

void model_manager_hot_swap() {
  struct DummySession final : ModelSession {
    std::string tag;
    explicit DummySession(std::string t) : tag(std::move(t)) {}
    std::vector<int> encode(const std::string&, bool) const override { return {1}; }
    std::string decode(const std::vector<int>&, bool) const override { return tag; }
    GenResult generate(GenRequest) override { return {}; }
  };
  ModelEntryConfig base;
  base.id = "base"; base.model_path = "base.gguf";
  ModelEntryConfig patched = base;
  patched.id = "patched"; patched.weight_delta_path = "v1.patch";
  ModelEntryConfig other = base;
  other.id = "other"; other.model_path = "other.gguf";
  ModelEntryConfig broken = base;
  broken.id = "broken"; broken.weight_delta_path = "bad.patch";

  int loads = 0, swaps = 0;
  ModelManager mgr(
      ModelRegistryConfig({base, patched, other, broken}),
      [&](const ModelEntryConfig& m, std::string&) -> std::unique_ptr<ModelSession> {
        ++loads;
        return std::make_unique<DummySession>(m.id);
      },
      [&](ModelSession& s, const ModelEntryConfig& from, const ModelEntryConfig& to,
          std::string& err) -> ModelManager::HotSwapStatus {
        if (from.model_path != to.model_path) return ModelManager::HotSwapStatus::Incompatible;
        if (to.weight_delta_path == "bad.patch") {
          err = "corrupt patch";
          return ModelManager::HotSwapStatus::Failed;
        }
        ++swaps;
        static_cast<DummySession&>(s).tag = to.id;
        return ModelManager::HotSwapStatus::Swapped;
      });
  std::string err;
  CHECK(mgr.preload(err) && loads == 1 && swaps == 0);
  auto l1 = mgr.lease_model("base", err);
  const auto ep1 = l1.epoch();
  l1 = {};
  auto l2 = mgr.lease_model("patched", err);
  CHECK(l2 && loads == 1 && swaps == 1 && l2.epoch() == ep1 + 1 && l2.session().decode({}, false) == "patched");
  l2 = {};
  auto l3 = mgr.lease_model("other", err);
  CHECK(l3 && loads == 2 && swaps == 1 && l3.session().decode({}, false) == "other");
  l3 = {};
  auto l4 = mgr.lease_model("base", err);
  CHECK(l4 && loads == 3 && swaps == 1);
  l4 = {};
  auto l5 = mgr.lease_model("broken", err);
  CHECK(!l5 && err.find("corrupt patch") != std::string::npos && mgr.server_callbacks().active_model().empty());
}
void ultra_text_profile(const fs::path& path) {
  const auto app = load_app_config(path, {}, flags({"--max-slots", "2", "--spec-sample=reject"}));
  const auto& ultra = app.registry.default_model();
  const auto* base = app.registry.find("glimmer 1.5");
  CHECK(base && ultra.id == "glimmer obliterated 1.5 ultra");
  CHECK(app.sampling.reasoning_effort == "xhigh" && app.sampling.spec_sample == SpecSample::Reject);
  CHECK(app.server.max_slots == 2 && app.kv_cache.context_cache_mib > 0);
  CHECK(ultra.use_spec && ultra.use_graphs && !ultra.draft_path.empty());
  CHECK(ultra.context_length >= 294912 && ultra.max_output_tokens >= 32768);
  CHECK(!ultra.weight_delta_path.empty() && base->weight_delta_path.empty());
  CHECK(base->model_path == ultra.model_path && base->tokenizer_path == ultra.tokenizer_path);
  CHECK(base->draft_path == ultra.draft_path && base->hsaco_path == ultra.hsaco_path);
  CHECK(base->context_length == ultra.context_length && base->use_graphs == ultra.use_graphs);
  // The current eager projector forces strict memory, a single slot and a
  // cold model switch. Keep that mode out of both text profiles.
  CHECK(!ultra.eager_projector() && !base->eager_projector());
  std::puts("PASS Ultra xhigh text profile, DFlash and base hot-swap prerequisites");
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2) ultra_text_profile(argv[1]);
    Fixture f;
    discovery_and_legacy(f);
    precedence(f);
    cache_and_paths(f);
    invalid_json(f);
    invalid_flags();
    cpu_vision(f);
    model_manager_hot_swap();
    std::puts("PASS CPU config: discovery, legacy files, paths, precedence, hot-swap and validation");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL config: %s\n", e.what());
    return 1;
  }
}
