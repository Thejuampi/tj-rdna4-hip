# tj-rdna4-hip

A C++20 and HIP inference engine for Meta Muse-Glimmer-1.5-30B with DFlash-2 speculative decoding on one AMD Radeon RX 9070 XT (16 GB) under Windows.

[![Watch the 15-second launch trailer](docs/promo_thumb_v2_1.jpg)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v2.1.0/tj_rdna4_hip_v2_1_promo.mp4)

[Release v3.8.0](https://github.com/Thejuampi/tj-rdna4-hip/releases/tag/v3.8.0)

## Performance

Measured on an RX 9070 XT (16 GB) on Windows with the Muse-Glimmer-1.5-30B `IQ3_XXS` target and `dflash Q4_K` draft. The desktop was running with zero PCIe spill. TTFT is time to first token.

| Workload | Result | Conditions |
|---|---:|---|
| Code / edit (DFlash-2) | **436–924 tok/s** | Short-context (`0K–16K`) verbatim edits with adaptive 16/32-token speculation |
| Tool calling | **230–404 tok/s** | Multi-turn reasoning |
| Long-context greedy (`83K–116K`) | **107–144 tok/s** | Non-escaped `<self>` with calibrated Tree16 and conditional selector (`89–116 tok/s` weighted across loop escapes) |
| Sampled decode | **78–170 tok/s** | `T=0.6–1.0`, `P=0.95`, `top_k=0`. `--spec-sample=reject` preserves the exact target distribution |
| 2-slot concurrent | **169–279 tok/s** | `--max-slots 2`. **40× lower shared-prefix TTFT** (10.9s to 0.27s at 21.5K shared tokens) |
| Raw decode (no draft) | **47.7 tok/s** | 43.1 tok/s at 142K |
| Prefill | **2,389 tok/s** | 1,382 tok/s at 142K |
| NVMe KV restore | **38×–126× lower TTFT** | 0.23s at 16K, 0.77s at 142K |
| VRAM | **11.37 GiB** | 16K KV. DFlash stays active past **226K** context. |

Test setups and commands in [RAW_DECODE.md](tests/RAW_DECODE.md) · [CHAT_SWITCH.md](tests/CHAT_SWITCH.md)

## Build & Run (Windows + ROCm)

Set the ROCm path in `build.ps1` to your SDK and run `pwsh -File build.ps1` from the repository root. The executable and HIP kernels go in `build/`. Keep `tokenizer.json` beside the model GGUF.

The bundled `models.config.json` preloads `glimmer obliterated 1.5 ultra` and defaults to `xhigh` reasoning. Point the GGUF paths at your local files and keep the Ultra patch at its configured path. Set `default_model` to `glimmer 1.5` to load the base model. [models.config.json](models.config.json) · [patches/README.md](patches/README.md)

For the single-model command, set the OpenAI client's base URL to `http://127.0.0.1:8095/v1`. With multiple models, list the IDs with `GET /v1/models` and send one in the request's `model` field.
```powershell
# Serve the JSON configuration
.\build\tj-rdna4-hip.exe --serve --models-config .\models.config.json
# Or serve a single model directly
.\build\tj-rdna4-hip.exe --serve --host 127.0.0.1 --port 8095 --model path\to\model.gguf --draft path\to\draft.gguf --max-ctx 294912
```

Run a single prompt, benchmark prefill and decode at position zero, or check retrieval at 16K tokens.
```powershell
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --no-spec --prompt "Write a scene at sea." --max-new 256
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --bench --bench-pos 0
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --draft path\to\draft.gguf --quality-gate --needles 16
```

## JSON Configuration

Pass `--models-config <path>` or put `models.config.json` next to the executable for automatic discovery with `--serve`. Relative paths resolve from the config file's directory. If you omit `default_model`, the server selects the first model in the list.
```json
{
  "server": { "host": "127.0.0.1", "port": 8095, "max_slots": 2 },
  "kv_cache": { "directory": "cache/kv", "max_mib": 8192, "context_cache_mib": 2304 },
  "sampling": { "temperature": 0.7, "top_p": 0.95, "top_k": 0, "spec_sample": "reject" },
  "default_model": "glimmer 1.5",
  "models": [{ "id": "glimmer 1.5", "model": "weights/model.gguf", "draft": "weights/draft.gguf", "max_ctx": 294912 }]
}
```

- For global settings, defaults `<` JSON `<` explicit CLI flags. A model's `sampling_defaults` overrides global sampling. Per-request sampling wins.
- `--max-slots 2` enables two concurrent streams on one GPU. The default is one stream.
- `--kv-cache-dir <path>` enables persistent NVMe KV caching across restarts. Use `--kv-cache-dir ""` to disable it. `--context-cache-mib` sets the RAM budget for prefix reuse, with `0` disabling it. Send the full chat history for prefix matching. `usage.muse_cached` reports reused tokens.

## On-Demand Vision

Add `projector` to a model entry and point it at [Compact IQ4_XS](https://huggingface.co/paulccg/Muse-Glimmer-1.5-30B-mmproj-GGUF) or another matching projector. The optional `media_marker` defaults to `<__media__>`. `vulkan_fp16` defaults to `false` for FP32 accuracy on `gfx1201`.
```json
{
  "projector": {
    "path": "weights/mmproj-Compact-IQ4_XS.gguf", "device": "gpu",
    "on_demand": true, "threads": 8, "image_max_tokens": 1702, "max_image_pixels": 9000000
  }
}
```
Build all 4 vision DLLs from source (`vision/build.ps1` fetches pinned `llama.cpp` `9731ad3f` and LLVM-MinGW `20260812` if missing; add `-Portable` for `-DGGML_NATIVE=OFF`): `pwsh -File vision/build.ps1 -Bootstrap`. Existing local checkouts still work via `-LlamaRoot <llama.cpp> -Rebuild`.

Once a prebuilt vision bundle is published (or using a custom ZIP URL/path), download and verify it with `pwsh -File vision/build.ps1 -Download` (optional `-DownloadUrl <url>` and `-ExpectedSha256 <sha256>`).

The server accepts inline base64 images in OpenAI `image_url` parts. On-demand GPU vision can temporarily park FFN weights in RAM while KV and DFlash stay on the GPU, then restore and verify the weights before decoding, leaving text-only turns untouched.
