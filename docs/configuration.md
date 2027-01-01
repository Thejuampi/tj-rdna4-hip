# Native application configuration

`models.config.json` can configure model registry entries and server-wide runtime defaults. Paths are resolved relative to the JSON file's directory.

## Server and cache

```json
{
  "server": {
    "enabled": true,
    "host": "127.0.0.1",
    "port": 18095,
    "lazy_load": true,
    "max_slots": 1
  },
  "kv_cache": {
    "enabled": true,
    "directory": "kv-cache",
    "max_mib": 30720,
    "context_cache_mib": 2304
  },
  "sampling": {
    "temperature": 0.6,
    "top_p": 0.8,
    "top_k": 20,
    "reasoning_effort": "medium",
    "spec_sample": "wmma"
  },
  "default_model": "example",
  "models": [
    {
      "id": "example",
      "model": "models/example.gguf",
      "tokenizer": "tokenizer.json",
      "draft": "models/draft.gguf",
      "max_ctx": 262144,
      "max_output_tokens": 8192,
      "initial_kv_tokens": 16384,
      "fp32_scales": false,
      "use_spec": true,
      "use_graphs": true,
      "sampling_defaults": { "temperature": 0.6, "top_p": 0.8 }
    }
  ]
}
```

`server.enabled` starts the OpenAI-compatible HTTP server without requiring `--serve`. It defaults to `false` for backward compatibility, and diagnostic CLI modes take priority over enabling the HTTP server. `server.lazy_load` controls whether the default model is loaded on the first request. `server.max_slots` accepts 1 or 2.

`models[].initial_kv_tokens` controls the initial KV allocation for that model and must be between 1 and `max_ctx`. `models[].fp32_scales` controls FP32 quantization scales for that model. Both are optional. If `initial_kv_tokens` is omitted, its default is clamped to `min(16384, max_ctx)`; an explicitly supplied value must be within `[1, max_ctx]`.

## Validation and precedence

Run `tj-rdna4-hip.exe --validate-config` to parse, validate and resolve the discovered `models.config.json` without initializing HIP or loading model weights. A real configuration file is required: specify `--models-config PATH` or place `models.config.json` beside the executable for auto-discovery. A successful validation prints the effective server and model settings; invalid or unknown fields return a non-zero exit code.

Sampling precedence: engine defaults < global JSON < global CLI `--default-*` < per-model `sampling_defaults` < HTTP request. Explicit model/runtime flags (`--init-kv`, `--fp32-scales` / `--no-fp32-scales`, `--lazy-load` / `--no-lazy-load`) override JSON. `--serve` explicitly enables server mode; `server.enabled: true` enables it without the flag.

Unknown fields are rejected at the root, server, cache, model, projector and sampling-default levels to catch misspellings early.

For automation, `--validate-config` does not open a listening socket, initialize the GPU, load the tokenizer or load model weights.
