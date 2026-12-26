# tj-rdna4-hip

Native C++20 + HIP (`gfx1201`) inference engine for **Meta Muse-Glimmer-1.5-30B** with **DFlash-2** speculative decoding on a single **AMD Radeon RX 9070 XT (16 GB VRAM)** under Windows — running alongside the desktop/IDE with zero PCIe spill.

## Performance (RX 9070 XT 16 GB, Windows)

Model: `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_XXS`, 9.24 GiB GPU) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.66 GiB GPU).

| Workload | Speed | Notes |
|---|---:|---|
| **Prefill (short ctx)** | **2,213 tok/s** | `115.7 ms` / 256 tok |
| **Prefill (16K ctx)** | **1,925 tok/s** | `133.0 ms` / 256 tok (`1,851 tok/s` full 16K needle prompt) |
| **Prefill (80K ctx)** | **1,557 tok/s** | 82,299-token needle prompt (`12.84 GiB` VRAM, 0 spill) |
| **Code / edit (DFlash-2)** | **237–384 tok/s** | `28.8 ms` verify16 (`30.4 ms` @ 16K), lossless exact match |
| **Tool calling (DFlash-2)** | **186–322 tok/s** | Thinking → commentary → tool call |
| **Raw decode (no draft)** | **40.9 tok/s** | `24.4 ms/tok` (~90% of 640 GB/s practical ceiling) |
| **VRAM footprint (16K KV)** | **12.30 GiB** | `0.09 GiB` non-local (0 PCIe spill), up to 256K+ context |

Quality: **13/13 GGML quant types** pass exact parity vs `ggml-base.dll` (`~0.0002` FP16 WMMA, `0.000001` FP32 GEMV) and **5/5** end-to-end quality gates (math, coding, tool calling, 16K/80K needle retrieval).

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
