# tj-rdna4-hip

Native C++20 + HIP (`gfx1201`) inference engine for **Meta Muse-Glimmer-1.5-30B** with **DFlash-2** speculative decoding on a single **AMD Radeon RX 9070 XT (16 GB VRAM)** under Windows — running alongside the desktop/IDE with zero PCIe spill.

[![Watch the 15s v1.1.0 launch trailer](docs/promo_thumb.jpg)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v1.1.0/tj_rdna4_hip_v1_1_promo.mp4)

> **[Watch the 15s launch trailer (1080p 60fps MP4)](https://github.com/Thejuampi/tj-rdna4-hip/releases/download/v1.1.0/tj_rdna4_hip_v1_1_promo.mp4)** · [Release v1.2.0](https://github.com/Thejuampi/tj-rdna4-hip/releases/tag/v1.2.0)

## Performance (RX 9070 XT 16 GB, Windows)

Model: `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (`IQ3_XXS`, 9.24 GiB GPU) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1.66 GiB GPU).

| Workload | Speed | Notes |
|---|---:|---|
| **Prefill (short ctx)** | **2,309 tok/s** | `110.89 ms` / 256 tok (`4`-wave `64×64` direct-B GEMM with register-resident `v_permlane16_var_b32` IQ sign & scale LUTs) |
| **Prefill (16K ctx needle)** | **1,955 tok/s** | Full 16K needle prompt (`219.6 tok/s` decode) |
| **80K ctx (needle / steady)** | **182.5 tok/s dec** | `1,727 tok/s` full 80K needle prefill (`157.35 ms` / 256 tok = `1,627 tok/s` steady; `0.090 GiB` non-local) |
| **142K ctx (steady)** | **1,344 tok/s prefill** | `190.49 ms` / 256 tok (`-3.32%` vs v1.1.0), `28.23 ms` verify16, `34.26 ms` spec cycle, `0.090 GiB` non-local |
| **Persistent NVMe KV restore** | **37.8×–126.1× TTFT** | `16K`: `8.55s → 0.23s` (`37.8×`), `80K`: `48.49s → 0.53s` (`92.3×`), `142K`: `96.58s → 0.77s` (`126.1×`); `202,048` logits bitwise exact across process restarts |
| **Code / edit (DFlash-2 + SAM)** | **438–628 tok/s** | `22.95 ms` verify16 (`633` launches, `-32.9%` RGP memory writes), `4.48–5.21 ms` propose15 (`84` launches), lossless exact match |
| **Tool calling (DFlash-2 + SAM)** | **229–404 tok/s** | Thinking → commentary → tool call (`403.7 tok/s` round 2) |
| **Sampled decode (`T=0.35–1.0`, K=64, P=0.95)** | **77.8–79.6 tok/s** | **2.0×** vs non-speculative (`39.8 → 79.6 tok/s`, `--spec-sample=wmma` with `14 KiB` GPU top-128 readback, exact target distribution) |
| **Raw decode (original, no draft)** | **47.26 tok/s** | `21.16 ms` @ 0K, `44.37 tok/s` @ 80K, `43.01 tok/s` @ 142K (`631` launches, `0 global_inv`, `V_FMA_MIX_F32`, register IQ sign masks). [Benchmarks and Radeon GPU profiles](tests/RAW_DECODE.md) |
| **Patched (`GLMDLT01`) raw / verify16** | **45.88 tok/s raw** | `+7.1%` raw decode (`699` launches), `701`-launch verify16 (`-52` launches via local FFN reduction), backwards-compatible `attn_gate` (`branch=2`) & PEFT LoRA converter |
| **VRAM footprint (16K KV)** | **12.12 GiB** | Q8 paged full KV (`1.65 MiB/page`), `0.090 GiB` non-local, up to 295K ctx |

All **291 compiled kernels** (`290` main + `1` weight-delta) pass `build\audit_hsaco.exe` with peak **`224` VGPR / `63` SGPR**, **`0` VGPR/SGPR spills**, **`0` private bytes**, and **`0` `global_inv`** across all hot graphs. **13/13 GGML formats** (raw, paired, and `--verify16`) pass bitwise GPU reference checks (`max_abs=0`), and **`6/6` `--quality-gate`** checks pass with `NON_LOCAL = 0.090 GiB`.

## Switching conversations

The server keeps recent text conversations in host RAM while the model stays loaded. Returning to a chat reuses the longest matching saved prompt prefix and processes the remaining text. Clients keep sending the complete chat history as usual. The response reports the number of reused tokens in `usage.muse_cached`.

The default budget for inactive chats is 2,304 MiB. Set `--context-cache-mib 0` to disable this cache. Changing the loaded model or restarting the server clears it. [Measurements and test commands](tests/CHAT_SWITCH.md)

## Persistent NVMe KV Page Cache

Pass `--kv-cache-dir <path>` (optional `--kv-cache-mib <N>`, default `8192`) to persist inactive and shutdown KV prefixes across server restarts, model swaps, and shared-prefix sessions:

- **Content-addressed immutable 256-token pages (`1.65 MiB` each):** chained SHA-256 keyed by `(model + patch + KV mode + draft + prefix tokens)` — each page is written once, avoiding `~98.8%` of redundant page writes on continuations and sharing common prefixes across sessions.
- **Zero extra VRAM, zero external dependencies:** lazy flush on RAM eviction or clean shutdown, atomic `.tmp` renames, CRC-32C/SHA-256 validation with safe fallback on damage, and LRU eviction with orphan page GC.

## Key Engineering

- **Zero-copy GGUF + load-time lane-major vectorized repacking (`B128/B64`):** eliminates 84–93% of VMEM load instructions across `Q3_K`, `Q2_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, and `Q8_0` with `+0 bytes` VRAM.
- **4-wave `64×64` direct-to-register B prefill (`174` projections) + rolling split-K WMMA FlashAttention-2:** register-resident `v_permlane16_var_b32` IQ sign & subgroup scale LUTs with direct `op_sel` `v_pk_fma_f16`, paired with rolling K/V LDS + whole-group interior `298`-packet `prefill_wmma_full_q8` (`-6.54 ms` @ 142K vs v1.1.0, `190` VGPR, `32 KiB` LDS).
- **Bit-exact `V_FMA_MIX_F32` raw decode (`631` Base / `699` patched launches, `0 global_inv`):** extends mixed-precision `V_FMA_MIX_F32` across `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_S`, `IQ1_M`, and `Q8_0` (paired & standalone) with register-resident `v_permlane16_var_b32` IQ sign masks (`-125.4M ds_load_b64`, 8 WG/WGP on `IQ2_S`), `0 B` LDS sliding decode attention, and `192`-VGPR Q8 decode attention.
- **Fused `633`-launch Base / `701`-launch patched `verify16` + `84`-launch DFlash-2 + Byte-Aligned `SAM`:** local 2-partition `ver16_ffn_{gate,up}` with fused SiLU (`-52` launches, `-32.9%` RGP memory writes), register-resident IQ sign & scale LUTs (`VGPR <= 72`), double-buffered `lc_attn_ver16_q8` & `lc_attn_ver16_slide`, paired `Q8_0` K/V, paired-codebook `IQ4_XS` `lm_head`, exact HIP graphs for `inject(1..16)`, and workgroup-local `draft_gate_up16` + `V_FMA_MIX_F32` `draft_att_half` (`89 → 84` launches, `-4.4%` to `-5.4%` propose15).
- **Fast WMMA Target-First Sampled Speculation (`--spec-sample=wmma`):** runs `verify16` with two `0`-VRAM-overhead GPU radix top-128 kernels (`14.06 KiB` D2H) and an exact full-logit fallback when penalties/masks apply, doubling sampled throughput (`39.8 → 79.6 tok/s`) with exact target distribution.
- **Native Muse-Glimmer-1.5 reasoning & hardened OpenAI/ATEM serving:** `<self> → <user>` multi-round reasoning with `min(2048, max(512, remaining/4))` answer reserve (**`0` truncations**, lifting 60-task hard deterministic accuracy from **`38.3% → 85.0%`** on `glimmer 1.5` and up to **`93.3%`** with `GLMDLT01` patch), HTTP request queueing with SSE keepalive & disconnect cancellation (PR #2), WDDM decode1-only thrash watchdog (Issue #1), and full CPU protocol, Winsock, UTF-8 streaming, stop-sequence, multi-tool ATEM, and KV-prefix replay regression tests.
- **Native C++20 HSACO/ISA spill auditor (`build\audit_hsaco.exe`):** verifies ELF kernel descriptors, `0/0` VGPR/SGPR spills, and `0 global_inv` in ~3 ms.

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
