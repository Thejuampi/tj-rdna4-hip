# tj-rdna4-hip Experiment Ledger

Permanent record of **promoted** wins (details in `git log`) and **rejected / deferred** experiments on **AMD Radeon RX 9070 XT (16 GB VRAM, `gfx1201`, Windows WDDM)** so we never repeat dead ends or waste tokens.

> **Rule:** Before proposing or launching any optimization experiment, check the **Rejected / Deferred** table below.

## Promoted (see `git log` for full commits)

| Release | Commit | What Shipped | Verified Impact (RX 9070 XT) |
|---|---|---|---|
| `v0.2.0` | `8c2a201` | Low-rank `GLMDLT01` weight-delta support + SVD-denoised `v1` patch + loop escape | Loop-free abliterated serving (`0` extra base weight copies) |
| `v0.3.0` | `dc8f34e` | Round 5 RDNA4 kernels: shared Q8 prefill attention, paired DFlash, counting-loop escape | `-27 ms` 80K prefill, `+7.7%` 80K decode1, `-1 ms` 80K verify16 |
| `v0.4.0` | `eddae14` | Round 6 RDNA4: guarded fast `exp2`, empty-split skip, grouped split-K + fused FFN SiLU | `-5.4 ms` 80K prefill, `-260` decode nodes (`42+ tok/s` decode1) |
| `v0.5.0` | `dde58c0` | Raw decode1 RDNA4 schedule + bitwise logit harness | `39.8 -> 42.2 tok/s` (`+6.15%`), 202,048 logits bitwise match |
| `v0.6.0` | `ff531e7` | RDNA4 weight & attention read scheduling | `42.2 -> 44.9 tok/s` raw decode |
| `v0.7.0` | `b4a5bda` | Weight cache policy tuning + Radeon GPU Profiler (RGP) workflow | `44.92 -> 45.97 tok/s` (`+2.35%`) |
| `v0.8.0` | `fbccc03` | `736`-launch `verify16`, `631`-launch + `V_FMA_MIX_F32` `decode1`, byte-aligned `SAM` + edit drafter, trim-first WDDM VRAM guard, RAM `chat-switch` | `46.35 tok/s` raw decode (`93.5%` Mem busy), code `419–628 tok/s`, 80K `176.5 tok/s`, 142K `145.4 tok/s` w/ DFlash resident (`0.089 GiB` non-local) |
| `v0.9.0` | `a2e4f67` | Restored native `<self> -> <user>` reasoning on plain chat, raised `self_budget`, UTF-8 SSE buffering, JSON schema, namespaced tool routing | 60-task `eval_v1` pass@1: Base `38.3% -> 85.0%` (`+46.7 pp`, `p=1.9e-6`), `v1` `45.0% -> 86.7%`, `ffn146` `90.0%` |
| `v1.0.0` | `732b635` | Patched `GLMDLT01` fusion (`699`/`758`), `verify16` cherry-pick (`lc_attn_ver16_q8/slide`, paired `Q8_0` K/V, paired `IQ4_XS` head, `0 global_inv`), DFlash `114 -> 89` launches, 4-wave E2 prefill across 174 projections (`plain`+`silu`+`sig`), split-K WMMA FlashAttention-2 (`prefill_wmma_attn`), `decode1` `V_FMA_MIX_F32` (`IQ4_XS`/`IQ1`/`Q8_0`), `--spec-sample=wmma` (`14 KiB` GPU top-128), `2048`-tok answer reserve, `142` server/KV-prefix hardening fixes, native C++20 `audit_hsaco` | `47.51 tok/s` Base raw, `45.88 tok/s` patched raw (`+7.1%`), patched cycle `-2.2 to -3.25 ms`, `prefill256` `2,255 / 1,579 / 1,299 tok/s` (`-1.9 to -4.1 ms`, `-8.38%` Q8 RMS), **2.0× sampled decode (`39.8 -> 79.6 tok/s`)**, `eval_v1` **`93.33%`** (`0` truncs), `eval_v2` **`70.0%`** (`+17.5 pp` vs Base), `230/230` CPU tests, `261/261` kernels `0/0` spills, `NON_LOCAL=0.090 GiB` |
| `v1.1.0` | pending | Content-addressed immutable-page persistent NVMe KV cache (`--kv-cache-dir`, `--kv-cache-mib`, `1.65 MiB` 256-tok `.kvp` pages + `.kvt` session tips, chained SHA-256 model+patch+prefix isolation, lazy flush, atomic writes, CRC-32C/SHA-256 checks, LRU + orphan GC, `0` kernel changes) | Cold-restart TTFT **`37.8×`** @ 16K (`8.55s -> 0.23s`), **`38.2×`** @ 16K Patched `v1`, **`92.3×`** @ 80K (`48.49s -> 0.53s`), **`126.1×`** @ 142K (`96.58s -> 0.77s`); **`202,048/202,048` FP32 logits bitwise exact**, `98.8%` page write deduplication, `0` extra VRAM, `NON_LOCAL=0.090 GiB` |

---

## Rejected / Deferred (DO NOT REPEAT without a fundamentally new mechanism)

| ID | Idea Tested | Measured Result | Root Cause / Why Rejected |
|---|---|---|---|
| **LLVM flags** | `-mcumode`, `-misched=*`, forced `__launch_bounds__` occupancy | Regressed / VGPR spills | AMD LLVM `gfx1201` introduces VGPR spills; keep `-O3 --offload-arch=gfx1201`. |
| **R4-EXP2** | GGUF `--prefill-i8` (`INT8` WMMA with K16 INT32→FP32 fold) | `241 ms` vs `106 ms` (`2.3×` slower); weight-only rel L2 `0.0066–0.0080` | VALU-bound per-subgroup scale folding; GGUF `IQ3/IQ2/Q3_K/Q2_K` subgroup scales + activation outliers break `< 0.001` parity. |
| **R5-FP8** | Direct GGUF `FP8` WMMA on `IQ3/IQ2/Q3_K/Q2_K` weights | Weight-only rel L2 `0.0263` (`26×` over `< 0.001` gate) | Non-uniform GGUF sub-block scales + outliers degrade accuracy unacceptable for `eval_v1`/`eval_v2`. *(Note: FP8 for QK-normed attention only has not been tested.)* |
| **MAXT=512** | Raising prefill chunk `MAXT` from `256` to `512` | Rejected in Muse prototypes & `r9` analysis; `+161.9 MiB` persistent VRAM (`87.25` arena + `64.88` DFlash + `9.75` slide ring) | Tightens `142K` WDDM headroom to `< 0.82 GiB` (paging risk) and disables the packed `T=256` direct chain without full graph redesign. |
| **R9-D** | FP32 vector stochastic verifier for sampled speculation | `423/512` accepts bit-exact, but `203 ms/round` (`33 vs 40 tok/s`) | Replaced by `W2-E` FP16-WMMA verifier (`--spec-sample=wmma`, `24 ms/round`, **`79.6 tok/s`**). |
| **R9-E** | 32 KiB double-buffered Q8 FlashAttention in old `lc_attn` | `-1.54 ms` slower at `80K` | Halved WGP LDS residency without enough prefetch hiding. *(Superseded by `W3-A` XOR-swizzled `lc_attn_ver16_q8` which won `-0.65 to -1.08 ms`.)* |
| **Q-C** | `--global-kv fp16` on the 13 full-attention layers | `16.7%` vs Q8 `33.3%` on `long_multihop` (pre-`<self>`); Q8 + `<self>` scores `12/12 = 100%` | Higher VRAM footprint (`2×` full KV) with zero accuracy benefit over Q8. |
| **W1-B (H40)** | Hybrid GGUF upgrading 40 `IQ1_S`/`IQ1_M` tensors to `IQ3_S` (`+333 MiB`) | `eval_v2`: `27/40 (67.5%)` vs standard `IQ3_XXS` `28/40 (70.0%)`; `-3.5%` slower (`108.3 vs 112.0 tok/s`) | Standard `IQ3_XXS` is faster, `333 MiB` smaller, and scored equal/higher on unseen 40-task holdout. |
| **W2-F (512t GEMM)** | Rewriting `verify16` `T=16` `IQ3_XXS`/`IQ3_S`/`IQ2_S` GEMMs to 512 threads + wider LDS | **`+6.17 ms` slower** at `pos=0` (`23.98 -> 30.15 ms`) | Halved wave residency / worse memory throughput vs `W1-A`'s 256-thread kernels. *(Attention/Q8_0/IQ4_XS parts were cherry-picked as `W3-A` and won.)* |
| **W2-A (`--spec-tree`)** | 16-node multi-branch speculative tree inside `verify16` | Passed 14/14 bitwise + 6/6 QG, but `+0.45 ms` @ 142K (`30.22 -> 30.67 ms`) + 4th HIP graph + compaction complexity | Marginal/negative long-context net gain vs linear DFlash + SAM; kept out of `v1.0.0` for simplicity. |
| **E2 remaining 138** | Extending 4-wave E2 prefill to remaining 138 smaller-format matrices + `QKV`/`gate+up` fusion | Extrapolated `< 0.66 ms` (`+0.6%` at `0K`); only `9/52` gate/up and `2/52` Q/gate pairs share formats | Low ROI (~400k+ Codex tokens spent on big 174 matrices for `-1.19 ms`); deferred. |
