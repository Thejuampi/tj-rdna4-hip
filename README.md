# tj-rdna4-hip

Native C++20 + HIP (`gfx1201`) inference engine for **Meta Muse-Glimmer-1.5-30B** with **DFlash-2** speculative decoding on a single **AMD Radeon RX 9070 XT (16 GB VRAM)** under Windows — running alongside the desktop/IDE with zero PCIe spill.

## Performance (RX 9070 XT 16 GB, Windows)

Model: `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_XXS`, 9.24 GiB GPU) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.66 GiB GPU).

| Workload | Speed | Notes |
|---|---:|---|
| **Prefill (short ctx)** | **2,211 tok/s** | `115.8 ms` / 256 tok |
| **Prefill (16K ctx)** | **1,925 tok/s** | `133.0 ms` / 256 tok (`1,830 tok/s` full 16K needle prompt) |
| **80K ctx (needle)** | **70.0 tok/s dec** | `1,483 tok/s` prefill (`12.85 GiB` VRAM w/ DFlash, 0 spill) |
| **142K ctx (needle)** | **40.6 tok/s dec** | `1,250 tok/s` prefill (`12.50 GiB` VRAM, 0 spill; `37.0 ms` verify16) |
| **Code / edit (DFlash-2)** | **234–381 tok/s** | `29.1 ms` verify16, lossless exact match |
| **Tool calling (DFlash-2)** | **185–319 tok/s** | Thinking → commentary → tool call |
| **Raw decode (original, no draft)** | **45.32 tok/s on prose** | 43.89 → 45.32 tok/s with `--no-spec`. At 142K, 39.40 → 40.52 tok/s. [Measurements and parity tests](tests/RAW_DECODE.md) |
| **VRAM footprint (16K KV)** | **12.13 GiB** | Q8 paged full KV (`1.65 MiB/page`), `0.09 GiB` non-local, up to 295K ctx |

For raw decode, **13/13 GGML formats** matched the reference GPU on sampled inputs. [Bitwise comparisons](tests/RAW_DECODE.md) cover all 202,048 logits at each tested step, including window boundaries, cache growth and the last 32 positions of the 294,912-token context.

## Key Engineering

- **Zero-copy GGUF + load-time lane-major vectorized repacking (`B128/B64`):** eliminates 84–93% of VMEM load instructions across `Q3_K`, `Q2_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, and `Q8_0` with `+0 bytes` VRAM.
- **Direct-to-register B prefill (`64×256`):** packs FP16 activations directly into VGPRs with double-buffered `Ash` (16–24 KiB LDS) and a single workgroup-local barrier (zero `global_inv`).
- **Bit-exact packed `half2` dequantization:** uses `v_perm_b32` + `v_pk_fma_f16` + `v_pk_mul_f16` on RDNA4 WMMA paths while keeping pure FP32 GEMV for decode.
- **DPP16 prefill attention:** replaces `__shfl_xor_sync` with 1-cycle RDNA4 `mov_dpp` and hoists persistent `Q` fragments outside the KV loop.
- **Native HIP Graph DFlash-2 drafter + OpenAI-compatible HTTP/SSE server:** zero-dependency Win32/Winsock2 server with BF16 host embeddings (0 VRAM) and automatic KV-pool VRAM guard.

## Build & Run (Windows + ROCm)

```powershell
# Build gfx1201 HSACO kernels + C++20 host binary
pwsh -File build.ps1

# Original Glimmer 1.5, raw decode with no draft, patch, or prompt lookup
.\build\tj-rdna4-hip.exe --model path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --no-spec --prompt "Write a scene at sea." --max-new 256

# Serve OpenAI-compatible API on http://127.0.0.1:8095/v1
.\build\tj-rdna4-hip.exe `
  --serve --host 127.0.0.1 --port 8095 `
  --model path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --max-ctx 294912

# Run benchmark or quality gate
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --bench --bench-pos 0
.\build\tj-rdna4-hip.exe --model path\to\model.gguf --draft path\to\draft.gguf --quality-gate --needles 16
```
