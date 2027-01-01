# tj-rdna4-hip

Native C++20 + HIP (`gfx1201`) inference engine for **Meta Muse-Glimmer-1.5-30B** with **DFlash-2** speculative decoding on a single **AMD Radeon RX 9070 XT (16 GB)** under Windows.

[![Watch the 15s launch trailer](docs/promo_thumb_v2_1.jpg)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v2.1.0/tj_rdna4_hip_v2_1_promo.mp4)

[Watch the 15s trailer (1080p 60fps MP4)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v2.1.0/tj_rdna4_hip_v2_1_promo.mp4) · [Release v3.4.0](https://github.com/Thejuampi/tj-rdna4-hip/releases/tag/v3.4.0)

## Performance

Measured on an RX 9070 XT (16 GB, Windows) running `Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_XXS`) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` alongside the desktop with zero PCIe spill.

| Workload | Speed | Details |
|---|---:|---|
| **Code / edit (DFlash-2 + `verify32`)** | **436–924 tok/s** | Adaptive 16/32-token lossless speculative decoding |
| **Tool calling (DFlash-2)** | **230–404 tok/s** | Multi-turn reasoning and tool calls |
| **Sampled decode (`T=0.6–1.0`, `P=0.95`)** | **78–170 tok/s** | Exact target distribution (`--spec-sample=reject`, works with `top_k=0` OpenAI defaults) |
| **Concurrent (`--max-slots 2`)** | **169–279 tok/s · 40× TTFT** | 2 simultaneous streams with live Prefix CoW (`21.5K` shared prefix: `10.9s -> 0.27s` TTFT, `139 MiB` VRAM saved, bit-exact) |
| **Raw decode (no draft)** | **47.7 tok/s** | `44.5 tok/s` @ 80K, `43.1 tok/s` @ 142K |
| **Prefill** | **2,389 tok/s** | `2,006 tok/s` @ 16K, `1,684 tok/s` @ 80K, `1,382 tok/s` @ 142K |
| **NVMe KV restore** | **38×–126× TTFT** | `0.23s` @ 16K, `0.53s` @ 80K, `0.77s` @ 142K (bitwise exact) |
| **VRAM (16K KV)** | **11.37 GiB** | Paged Q8 KV cache, up to `295K` context |

Detailed profiles and test commands: [RAW_DECODE.md](tests/RAW_DECODE.md) · [CHAT_SWITCH.md](tests/CHAT_SWITCH.md)

## Build & Run (Windows + ROCm)

```powershell
# Build gfx1201 kernels and host binary
pwsh -File build.ps1

# Serve OpenAI-compatible API with a JSON config
.\build\tj-rdna4-hip.exe --serve --models-config .\models.config.json

# Or serve a single model directly
.\build\tj-rdna4-hip.exe `
  --serve --host 127.0.0.1 --port 8095 `
  --model path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --max-ctx 294912

# Single prompt, benchmark, or quality gate
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --no-spec --prompt "Write a scene at sea." --max-new 256
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --bench --bench-pos 0
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --draft path\to\draft.gguf --quality-gate --needles 16
```

## JSON Configuration

Pass `--models-config <path>` or place `models.config.json` next to `tj-rdna4-hip.exe` and run `--serve`. Auto-discovery is skipped whenever `--models-config`, `--model`, `--model-dir`, `--model-id`, or `--mmproj*` is passed explicitly.

```json
{
  "server": { "host": "127.0.0.1", "port": 8090, "lazy_load": true, "max_slots": 2 },
  "kv_cache": { "enabled": true, "directory": "cache/kv", "max_mib": 8192, "context_cache_mib": 2304 },
  "sampling": {
    "temperature": 0.7, "top_p": 0.95, "min_p": 0.05, "top_k": 40,
    "repetition_penalty": 1.05, "frequency_penalty": 0, "presence_penalty": 0,
    "seed": 42, "reasoning_effort": "high", "spec_sample": "wmma"
  },
  "default_model": "glimmer",
  "models": [
    { "id": "glimmer", "model": "weights/model.gguf", "sampling_defaults": { "top_k": 64 } }
  ]
}
```

- Only a non-empty `models` array is required; `default_model` defaults to the first entry.
- Relative paths resolve against the config file's directory.
- Precedence: built-in defaults `<` JSON config `<` explicit CLI flags (field by field). For HTTP sampling, per-model `sampling_defaults` override global defaults, and per-request fields win last.
- Persistent KV cache is enabled when `kv_cache.directory` is non-empty unless `enabled` is `false`. Use `--kv-cache-dir PATH` to override or `--kv-cache-dir ""` to disable.
- Valid values: `reasoning_effort` in `low | medium | high | xhigh`; `spec_sample` in `wmma | reject | off`.
- Set `server.max_slots` to `2` (or `--max-slots 2`) to run two requests concurrently on one GPU; defaults to `1` with zero single-stream overhead.

## Caching

- **In-RAM chat switching:** Keeps recent inactive conversations in host RAM (default `2,304 MiB`, `--context-cache-mib 0` to disable) and reuses the longest matching prompt prefix automatically. Reused tokens appear in `usage.muse_cached`.
- **Persistent NVMe KV cache:** Set `kv_cache.directory` (or `--kv-cache-dir <path>`) to persist content-addressed 256-token pages across restarts and model swaps with zero extra VRAM, CRC-32C/SHA-256 verification, and LRU eviction.

### Pi integration

[Fast Compact](integrations/pi/README.md) prepares the saved conversation in the background after a manual compact. It uses the local `POST /v1/chat/prefill` endpoint, which returns token counts and timing without generating an answer. The first real request still checks the token prefix. Sending it immediately can leave some prefill time on the critical path.

## Highlights

- **Custom RDNA4 HIP kernels (`gfx1201`):** Vectorized load-time GGUF repacking, WMMA FlashAttention-2 prefill, fused speculative verification, and `build\audit_hsaco.exe` to verify zero register spills.
- **Lossless & sampled speculation:** DFlash-2 + 31-token SAM/edit drafting with adaptive `verify16`/`verify32`, plus exact target-distribution sampled verification (`--spec-sample=wmma` linear and `--spec-sample=reject` tree).
- **OpenAI-compatible server:** 2-slot continuous batching (`--max-slots 2`) with live read-only Prefix CoW across concurrent streams, native Muse-Glimmer-1.5 reasoning and tool calling, SSE keepalive and disconnect cancellation, instant `GLMDLT01` weight-delta hot-swapping (`~1–7 ms`), and optional vision projectors.
