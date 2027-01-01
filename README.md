# tj-rdna4-hip

Native C++20 + HIP (`gfx1201`) inference engine for **Meta Muse-Glimmer-1.5-30B** with **DFlash-2** speculative decoding on a single **AMD Radeon RX 9070 XT (16 GB)** under Windows.

[![Watch the 15s launch trailer](docs/promo_thumb_v2_1.jpg)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v2.1.0/tj_rdna4_hip_v2_1_promo.mp4)

[Watch the 15s trailer (1080p 60fps MP4)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v2.1.0/tj_rdna4_hip_v2_1_promo.mp4) · [Release v3.6.0](https://github.com/Thejuampi/tj-rdna4-hip/releases/tag/v3.6.0)

The bundled [server configuration](models.config.json) now preloads **glimmer obliterated 1.5 ultra** and defaults to **xhigh** reasoning. Point the GGUF paths at your local files and keep the [Ultra patch](patches/README.md) alongside the configuration. Set `default_model` to `glimmer 1.5` for the base model. Clients that send `model` or `reasoning_effort` explicitly override the corresponding setting. A multi-model HTTP request still requires a model ID.

For long solo chats, the server now reserves KV capacity up to the configured context when the GPU budget allows. On an RX 9070 XT, Ultra xhigh kept DFlash active at **226,539 prompt tokens**. The server still maps at most 4K tokens of lookahead plus speculative slack. See the [memory replay](tests/repro_dflash_memory.py) to reproduce the growth test.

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

With `--spec-sample=reject`, greedy requests can switch from a single DFlash continuation to a 16-node tree when acceptance drops. The target model picks each token. Long suffix extensions keep the linear verifier. Check `greedy_tree_rounds` in the HTTP log or run [the synthetic benchmark](tests/bench_greedy_dflash.py) against an idle local server on port 8095. The benchmark explicitly selects the base model and replaces hot KV.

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

## Text regression checks

Run `pwsh -File tests/run_text_guard.ps1` before changing vision or the text path. It checks the Ultra xhigh profile, Pi compaction, prompt IDs, HTTP, scheduling, prefix reuse across images, DFlash sampling and disk KV. It needs the [Pi test dependencies](integrations/pi/README.md#offline-integration-tests), Python, the ROCm SDK and the tokenizer. It runs offline while the server is in use. Add `-Formal` on a machine configured for [the TLC runner](tests/run_batch_tlc.ps1).

<details>
<summary>Compare two builds with the GPU free</summary>

Use the same GPU, model files, configuration and driver for both runs. Keep the known-good executable and its kernel modules together. Use fresh output directories. The replay starts its own loopback server and refuses to run while port 8095 is occupied.

```powershell
python -IB tests/repro_dflash_memory.py build/reference/tj-rdna4-hip.exe build/text-before --text-reference
python -IB tests/repro_dflash_memory.py build/candidate/tj-rdna4-hip.exe build/text-after --compare-text build/text-before
```

The workload prepares a synthetic chat, repeats warm requests, grows through 224K tokens, repeats long requests and switches from Ultra to base and back. Warm repeats use fixed-seed sampling. Growth and switching use greedy decoding. The comparison checks exact HTTP choices including reasoning at each matching step, token counts, hot prefix reuse, neural DFlash rounds and the answer after switching. It rejects projector activation, a cold reload, increased per-process local VRAM at a sample point or NON_LOCAL at or above 107,374,182 bytes. Samples taken after requests cannot detect every transient peak.

Timing alerts use the median of paired decode speed ratios within each phase (below 95%), any single ratio below 80%, and prefill or end-to-end time above 110% of the reference plus 50 ms (25 ms for warm prefill). Inspect smaller changes in `usage.jsonl` and repeat noisy comparisons. Keep the original `text.json` reference when investigating a slowdown. The offline checks alone cannot establish GPU speed or output parity.

</details>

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

## On-demand GPU and CPU vision

For Muse Glimmer 1.5, add this field to the desired model entry, alongside `model` and `draft`. Point it at [Compact IQ4_XS](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF) or another matching projector. The executable needs `vision/rdna4_vision.dll` and its dependencies beside it for image requests.

```json
{
  "projector": {
    "path": "G:/models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-Compact-IQ4_XS.gguf",
    "device": "gpu", "on_demand": true, "threads": 8,
    "image_max_tokens": 1702, "max_images": 8, "max_image_pixels": 9000000
  }
}
```

Build the engine first. For images, run `pwsh -File vision/build.ps1 -LlamaRoot <llama.cpp> -Python <python.exe> -Rebuild` afterward. The [vision build script](vision/build.ps1) expects a static LLVM-MinGW build of llama.cpp with CPU and Vulkan enabled and checks the compiler path. It writes the DLL and its runtime dependencies to `build/vision`.

Send an inline base64 image in an OpenAI `image_url` part. In Pi, advertise `"input": ["text", "image"]` for that model. Plain text keeps its normal slots, cache and hot swaps. The legacy eager projector remains the default when `on_demand` is absent.

Image turns run exclusively, so simultaneous requests may queue. An uncached GPU image uses Vulkan on the same adapter as HIP. When space is tight, the server copies enough repacked decoder FFN matrices to RAM to admit the projector and its workspace. DFlash and KV stay on the GPU. After encoding, the server releases Vulkan, restores and verifies the original matrix bytes, and recaptures affected HIP graphs on use. The server rejects an image if memory checks fail. Generation requires a complete decoder.

On Windows, a registry with on-demand GPU vision sets `GPU_RESOURCE_CACHE_SIZE=0` for the server process before HIP starts. This lets Vulkan reuse memory released by HIP. Set `"device": "cpu"` to run the encoder in system RAM. Both modes can discard unused mapped GGUF pages when RAM is low. A per-session CPU cache holds up to eight projected images within 64 MiB. Cache hits skip encoder loading and weight transfers. Live KV can pin additional rows.

Image rows count toward context. Mixed prompts can restore archived text up to the first image. Reuse across image rows requires matching live KV and identical image bytes. Both the HTTP and direct generation paths protect a resident DFlash draft for image requests. Under sustained memory pressure, the engine can refuse or stop the image turn. With one slot, two slow image steps trigger a memory recheck. Text-only turns retain the usual draft eviction and reload policy.

Ultra allows up to 1702 visual tokens per image for small text in screenshots. The projector chooses a grid based on aspect ratio, so actual counts can be lower. Larger grids cost more time and consume more of the projection cache. At this limit a Full HD screenshot can use about 42 MiB of the 64 MiB cache. For exact IDs or hashes, verify against a close-up of the relevant area.

For an offline check, run `tests/run_on_demand_vision.ps1 -Projector <gguf> -Image <png>` with the tokenizer beside the GGUF. This compares prompt IDs against the eager DLL path, checks cache hits after unloading and simulates insufficient RAM. On an idle Ultra server, `python -IB tests/check_vision_http.py screenshot.png --expect "AX-7392"` checks the expected text twice and a text-only answer before and after the image. Substitute text visible in your own screenshot.

To check GPU recovery, warm a long text prefix first and add `--rollback-cycles 8 --server-log <stdout.log>` to that HTTP test. This requires a GPU memory budget tight enough to trigger offload. Each truncated image must fail cleanly after activation. The test checks that DFlash stays loaded and that LOCAL and NON_LOCAL usage return to stable levels across cycles. The subsequent OCR check replaces the live prefix.

Run `pwsh -NoProfile -File tests/run_vision_tlc.ps1` to check the bounded vision models, produce Mermaid charts and replay seven negative controls. The same checks run in the formal text gate. The CPU replays exercise the engine with simulated memory pressure and slow steps.

## Caching

- **In-RAM chat switching:** Keeps recent inactive conversations in host RAM (default `2,304 MiB`, `--context-cache-mib 0` to disable) and reuses the longest matching prompt prefix automatically. Reused tokens appear in `usage.muse_cached`.
- **Persistent NVMe KV cache:** Set `kv_cache.directory` (or `--kv-cache-dir <path>`) to persist content-addressed 256-token pages across restarts and model swaps with zero extra VRAM, CRC-32C/SHA-256 verification, and LRU eviction.
- **Switching patches:** The server computes the base SHA-256 during the initial disk cache scan for models with configured patches. Compatible switches reuse base and draft fingerprints while overlapping read-only handles confirm file identity. Each patch gets its own validation and cache key. The `[WEIGHT-DELTA]` log separates cache setup, patch checks and outgoing context archival. Queueing and restoring the incoming context add to request latency.

### Pi integration

[Fast Compact](integrations/pi/README.md) prepares the saved conversation in the background after a manual compact. It uses the local `POST /v1/chat/prefill` endpoint, which returns token counts and timing without generating an answer. The first real request still checks the token prefix. Sending it immediately can leave some prefill time on the critical path.

## Highlights

- **Custom RDNA4 HIP kernels (`gfx1201`):** Vectorized load-time GGUF repacking, WMMA FlashAttention-2 prefill, fused speculative verification, and `build\audit_hsaco.exe` to verify zero register spills.
- **Lossless & sampled speculation:** DFlash-2 + 31-token SAM/edit drafting with adaptive `verify16`/`verify32`, plus exact target-distribution sampled verification (`--spec-sample=wmma` linear and `--spec-sample=reject` tree).
- **OpenAI-compatible server:** 2-slot continuous batching (`--max-slots 2`) with live read-only Prefix CoW across concurrent streams, native Muse-Glimmer-1.5 reasoning and tool calling, SSE keepalive and disconnect cancellation, `GLMDLT01` weight-delta hot-swapping, and optional vision projectors.
