# tj-rdna4-hip Experiment Ledger

> **Rule:** Check **Rejected / Deferred** before proposing or launching any optimization experiment.

RX 9070 XT · 16 GB · `gfx1201` · Windows WDDM. Promoted gates unless noted: `< 0.001` parity vs `ggml-base.dll` (13/13), zero VGPR/SGPR spills, `NON_LOCAL < 0.1 GiB`. R11–R12 promoted packs are bitwise exact. Three-position figures: 0K/80K/142K.

## Promoted

Release | Commit | Mechanism | Verified result
--- | --- | --- | ---
`v0.2.0` | `8c2a201` | Low-rank `GLMDLT01`, SVD-denoised `v1`, loop escape | Loop-free abliterated serving, zero extra base copies.
`v0.3.0` | `dc8f34e` | Round 5 shared Q8 prefill attention, paired DFlash, counting-loop escape | 80K: prefill −27 ms, decode1 +7.7%, verify16 −1 ms.
`v0.4.0` | `eddae14` | Round 6 guarded `exp2`, empty-split skip, grouped split-K, fused FFN SiLU | 80K prefill −5.4 ms, 260 fewer decode nodes, 42+ tok/s.
`v0.5.0` | `dde58c0` | Raw decode1 schedule, bitwise harness | 39.8→42.2 tok/s (+6.15%), 202,048 bitwise logits.
`v0.6.0` | `ff531e7` | Weight/attention read scheduling | Raw 42.2→44.9 tok/s.
`v0.7.0` | `b4a5bda` | Weight-cache tuning, RGP workflow | 44.92→45.97 tok/s (+2.35%).
`v0.8.0` | `fbccc03` | 736-launch verify16, 631-launch `V_FMA_MIX_F32` decode1, byte-aligned SAM/Edit, trim-first WDDM, RAM chat-switch | Raw 46.35 tok/s, 93.5% memory busy. Code 419–628, DFlash 80K/142K 176.5/145.4 tok/s.
`v0.9.0` | `a2e4f67` | Native `<self> → <user>`, higher `self_budget`, UTF-8 SSE, JSON schema, tool namespaces | `eval_v1` pass@1, 60 tasks: Base 38.3→85.0% (`p=1.9e-6`), `v1` 45.0→86.7%, `ffn146` 90.0%.
`v1.0.0` | `732b635` | Fused `GLMDLT01`, paired Q8 K/V and IQ4_XS verify16 head, DFlash 114→89 launches, 174 E2 projections, split-K WMMA FA2, mixed-FMA decode1, `--spec-sample=wmma` top-128, 2048-token answer reserve, 142 serving/KV fixes, C++20 `audit_hsaco` | Base/patched raw 47.51/45.88 tok/s, patched cycle −2.2 to −3.25 ms, prefill 2,255/1,579/1,299 tok/s, sampled 39.8→79.6 tok/s. `eval_v1` 93.33%, zero truncations, `eval_v2` 70.0% (+17.5 pp), 230/230 CPU tests.
`v1.1.0` | `8b29b45` | NVMe KV via `--kv-cache-dir` / `--kv-cache-mib`, immutable 256-token/1.65 MiB `.kvp` pages, `.kvt` tips, SHA-256 model/patch/prefix isolation, atomic lazy writes, CRC-32C/SHA-256, LRU/orphan GC | Cold TTFT 37.8×/92.3×/126.1× at 16K/80K/142K, patched `v1` 38.2× at 16K. 202,048 bitwise logits, 98.8% dedup, zero extra VRAM.
`r11-cp1` | `52f52a9` | RGP Waves 1–3: rolling K/V LDS, DPP K-scales, page lookahead, `v_max3_u32` guard, register IQ signs, local 2-partition FFN and `draft_gate_up16` | ABBA vs `e7689a4`: prefill 2,303/1,614/1,331 tok/s, verify16 −0.39/−0.40/−0.37 ms, cycle −0.23/−0.29/−0.62 ms, code 435.6 tok/s.
`r11-cp2` | `7f5512e` | `W4-A` register IQ signs, `W4-B` interior tile loop, `W4-C` packed E2 scales, `W4-E` exact draft V products | ABBA vs `e7689a4` (15/15). Prefill 2,310/1,627/1,344, decode1 47.48/44.33/42.79 tok/s, verify16 −0.40/−0.45/−0.34 ms, cycle −0.42/−0.59/−0.61 ms.
`v1.2.0` | `b7ed386` | `W5-B` packed register `ScaleLut` across five verify16 IQ kernels | ABBA vs `e7689a4` (15/15). Prefill 2,309/1,627/1,344, decode1 47.26/44.37/43.01 tok/s, verify16 −0.61/−0.70/−0.82 ms, cycle −0.74/−1.12/−1.05 ms. Code/tool r2 438.1/403.7 tok/s.
`r12-cp1` | `3265c00` | `R12-K1b` WGP tail balance, `R12-K4` Q8 unchanged-max and hoisted lookup, `R12-K5` Q3_K/Q2_K decode, `R12-A1a` 64-token edit realignment, gate priors, `spec_rounds`, NVMe `--bench-pos` | Vs `v1.2.0`/`c97bcaf`: prefill 2,376/1,674/1,374 tok/s, verify16 22.92/26.05/27.99 ms, raw 47.55/44.40/42.97 tok/s, edit 641.9 tok/s and 42→20 verify rounds.
`v2.0.0` | `1f4c5d2` | `R13-V32` adaptive dual-tile verify32, 31-token drafts, reused IQ4_XS head. `R13-SAMPLED` exact target-first Tree16 via `--spec-sample=reject`. Shared 105.624 MiB arena, zero extra persistent buffers | Verify32 29.02/35.15/39.08 ms, 25.86M bitwise logits. Edit 924.0 tok/s (+43%), long edit 428.7 (+24.1%). Prefill 2,389/1,684/1,382, raw 47.70/44.45/43.12 tok/s. Sampled code/prose/tech/chat 170.2/77.9/95.8/87.6 tok/s, mean 107.9–114.6 (+32% vs WMMA), marginal error 0.0.
`v2.1.0` | `ac33dac` | Exact 5+5 DFlash inject, 25→9 nodes, reused scratch. Conditional Tree16 via `continuation_after`, bitwise `check_verify32`, 4,000-state TLC, 6/6 negative controls | Inject+propose at 256/wrap 2063: −0.10/−0.16 ms. 496×202,048 bitwise logits. Tree16 +2.1% across four workloads, 0.0 analytical error.
`v3.0.0` | `126fea2` | `--max-slots 2` continuous batching, shared 256-token KV pages, lazy 128.06 MiB secondary rings, strict WDDM admission, paired `verify32_batch2`/`propose32`, resumable `ChatTurn`, `BatchScheduler`, hot-state `ModelLease` | 192/192 bitwise cases, >1.24B logits. Draft 9.10→5.38 ms (1.69×). Dual greedy 163.7→217.1 tok/s, TTFT 1,606→270 ms. Sampled 122.3→153.8 tok/s, second TTFT 2.4–6.1 s→391 ms. TLC 6,342 states, 12/12 negative controls.
`v3.1.0` | `8bce120` | Paired sampled `propose32` + `read_top128`, exact rank-129 `try_top128` for `top_p`/`min_p`, warm reclaimable Slot 1 rings/graphs, `GLMDLT01` hot-swap, cached base SHA-256 | Dual OpenAI/Pi `top_k=0, top_p=0.95`: code 40.1→278.6 and prose 36.1→166.1–169.0 tok/s, bit-exact SHA-256. Warm TTFT 419→163 ms, patch swap ~10 s→0.8–7.2 ms.
`v3.2.0` | `ad286d7` | Cross-slot prefix CoW, refcounted read-only 256-token pages, discounted admission, ring cloning with immutable recovery anchors, disk-guarded NVMe KV | 21,504 tokens/84 pages shared, 138.6 MiB saved. Second-agent TTFT 10,874.6→269.5 ms (40.4×), bit-exact SHA-256. TLC 9,783 distinct states, 16/16 checks, 3/3 liveness, 15/15 negative controls.
`v3.3.0` | `4e93e5d` | `WINP` 2064→2304 for Pi rewinds, `kv_mode=draft-2304`, discounted Beta gate, five-step backoff, preserve `last_prompt_`/`replay_anchor_` across internal rounds | Pi 108.4/122.2 tok/s, 2,560 reused, avoided 85.6 s reload. 133K write 83→285.8 and self 46.6→75.9 tok/s. TLC 9,895 distinct states, 18/18 checks incl. `DraftAvailableAfterRewind`/`AnchorSurvivesInternalRounds`, 17/17 negative controls.
`v3.3.1` | `53981dc` | Owner-fenced 4K KV growth, transactional rollback/trim, 65,536 default output tokens, >1 MiB structured SSE, UTF-8 and `[HTTP-ERR]` fixes | Upfront KV +26 MiB vs +211/+422 MiB for 32K/64K. Pi 108.3/120.3 tok/s, 2,560 cached. TLC 9,951 distinct states, 22/22 checks.
`v3.3.2` | `a7aca5e` | Shed DFlash, trim/requery under pressure. Solo LOCAL reserve 256 MiB, NON_LOCAL cap 107,374,182 B. Concurrent reserves 328+4 MiB. Reclaim KV for boundary reload, 10/30/60 s cooldown, 20 ms pre-launch retry or preserve committed state | DFlash recovers after downsizing 215K chats. TLC 10,239 distinct states, 30/30 checks. Pi-shape and protocol PASS.
`v3.4.0` | `working` | Chunked GGUF repack, shared scratch, pressure-aware KV growth, optional post-compact Pi prefill | Engine-ready LOCAL 12.125→11.372 GiB. DFlash retained through 128,163 tokens. Background prefill reused 37,818/37,839 tokens. [Pi replay](integrations/pi/README.md).
`v3.5.1` | `working` | Budget solo DFlash by configured context/live VRAM, including after reclaim. Retain 4K mapped lookahead, concurrent reserves | Post-trim excess over net payload: 2,000.5 MiB at 64→768→800→832 pages vs 76.4 MiB at 64→1,152. Ultra xhigh at 226,539 prompt tokens: 19 greedy/41 sampled DFlash rounds, two requests. `--long --code` [synthetic regression](tests/repro_dflash_memory.py).
`v3.6.0` | `ed8c04e` | On-demand projector, verified decoder FFN offload/restore via RAM, DFlash protection during admission, KV growth and slow decode | Ultra xhigh Full HD: 1,650 visual tokens at 228,178 prompt tokens with DFlash. Post-image decode median 134.54 tok/s at 226,539 tokens, five runs. [Vision TLC](tests/run_vision_tlc.ps1), [text guard](tests/run_text_guard.ps1).
`v3.7.0` | `working` | Calibrated greedy Tree16 (`softmax(1.5)`, width 15, no age/depth/rank decay, SAM fusion), Schmitt-trigger `GreedyTreePolicy` (`<6.0` on / `>=9.0` off), single-sync `propose_async`, `greedy_branch` gate rescue | 83K–116K greedy `<self>` weighted: thinkingless 92.63→108.30 (+16.9%), base 89.67→106.55 (+18.8%), ultra 75.40→84.53 (+12.1%). Pure non-escaped `<self>` 109.56→131.58 tok/s (`gt=8.9%→99.0%`, 3.776→4.642 tok/dr, 15/15 SHA-256). Replay 2,028 rounds: 3.108→3.803 emitted/dr. `--bench-pos 0,81920,145408`: 2,387/1,673/1,370 prefill, 47.55/44.34/42.83 decode1, `NON_LOCAL=0.094 GiB`. `5/5 --quality-gate`, `test_pi_shape.py` base 109.0/146.9 and thinkingless 105.7/136.8 tok/s, `0/0` spills, TLC 39/39.

## Rejected / Deferred

Revisit only with a fundamentally new mechanism.

ID | Trial | Measured result | Root cause
--- | --- | --- | ---
**LLVM flags** | `-mcumode`, `-misched=*`, forced `__launch_bounds__` | Regression, VGPR spills | Forced scheduling makes AMD LLVM spill. Keep `-O3 --offload-arch=gfx1201`.
**R4-EXP2** | `--prefill-i8` GGUF INT8 WMMA, K16 scale fold | 241 vs 106 ms, rel L2 0.0066–0.0080 | VALU-bound subgroup folding and outliers break parity.
**R5-FP8** | Direct FP8 WMMA on IQ3/IQ2/Q3_K/Q2_K | Weight-only rel L2 0.0263. QK-normalized attention-only FP8 untested. | Nonuniform sub-block scales and outliers degrade accuracy.
**MAXT=512** | 512-token prefill chunks | +161.9 MiB persistent VRAM, <0.82 GiB headroom at 142K | Larger chunks disable packed T=256 chaining and risk paging.
**R9-D** | FP32 stochastic verifier | 423/512 bitwise accepts, 203 ms/round and 33 vs 40 tok/s. `W2-E` WMMA: 24 ms, 79.6 tok/s. | FP32 verification outweighs acceptance gains.
**R9-E** | 32 KiB double-buffered Q8 `lc_attn` | 1.54 ms slower at 80K. `W3-A` XOR swizzle saved 0.65–1.08 ms. | Double buffering halves LDS residency with insufficient prefetch overlap.
**Q-C** | `--global-kv fp16` on 13 full layers | `long_multihop` 16.7% vs Q8 33.3% pre-`<self>`, Q8+`<self>` 12/12 | FP16 doubles full KV and lowers accuracy.
**W1-B (H40)** | Upgrade 40 IQ1_S/IQ1_M tensors to IQ3_S | 27/40 vs IQ3_XXS 28/40, 108.3 vs 112.0 tok/s, +333 MiB | Larger hybrid loses speed and accuracy.
**W2-F (512t GEMM)** | 512-thread verify16 IQ GEMMs | 23.98→30.15 ms at pos=0. `W3-A` salvaged attention/Q8_0/IQ4_XS. | Halved wave residency cuts throughput vs 256-thread `W1-A`.
**W2-A (`--spec-tree`)** | 16-node verify16 tree | 14/14 bitwise, 30.22→30.67 ms at 142K, fourth HIP graph | Verification/compaction overhead erases gains vs linear DFlash+SAM.
**E2 remaining 138** | Smaller E2 matrices, QKV/gate+up fusion | Projected <0.66 ms and +0.6% at 0K, 9/52 gate/up and 2/52 Q/gate format matches | Format mismatches limit fusion ROI.
**FP8 / INT8 Attention** | Single-scale E4M3 or INT8 QK/PV | FP8 error 0.00634, INT8 QK/PV RMS 0.0174/0.00158, worst 0.95/0.057 | Errors exceed parity in pre-GPU checks.
**R11-R1B** | Long-context `lc_attn_ver16_q8`/`lc_attn_dec1_q8` tweak | Verify16 0.00/−0.12 ms, decode1 +0.20 ms at 142K | Flat verify cannot offset slower decode.
**R11-R2A** | 128×256 E2 tile | −0.22/−0.14/+0.06 ms, six kernels and +228 KB HSACO | Instruction/WMMA bottleneck limits tile gains.
**R11-R3B** | FP16 IQ3 LUT, `ds_load_b64` | +0.79/+0.74 ms at 0K/80K | Random LDS loads cause bank conflicts.
**R11-W2C** | Transposed FFN WMMA and `float4` transport | +4.69/+4.85/+4.86 ms, +552 KB HSACO | Swapped operands worsen scheduling/coalescing.
**R11-W3A** | 48 KiB triple-bank LDS and split barriers | −0.84/−1.90 ms at 80K/142K vs baseline, +0.38/+0.50 vs `W2-A` | 342→374 packets per tile erase overlap gains.
**R11-W3B** | Exact packed Q2_K half dequant | +0.05/−0.02/+0.20 ms | WMMA already hides the vector work.
**R11-W4D** | Rolling paired LDS reads and DPP16 K-scales | +0.03/+0.01 ms at 80K/142K | GDDR6 KV bandwidth hides LDS savings.
**R11-W5A** | Sliding prefill interior loop | +0.06/−0.01/−0.03 ms, `safe_differences` broke bitwise at 1920 | WMMA/KV bottleneck hides branch savings.
**R12-K2** | Two-bank QK/PV WMMA interleave | +0.65/+4.78 ms at 0K/80K, bitwise attention | Live-bank contention raises barrier stalls.
**R12-A2** | Leviathan `--spec-sample=reject` on parallel DFlash logits | Vs WMMA: code T=0.6 154.7→55.3, prose T=0.7 59.8→39.0, tech T=0.8 71.8→42.3, top-p only 25.5→22.4 tok/s | Non-argmax draws break greedy-anchor conditioning across rows 1–14.
**R12-K3** | `float4` stores/loads for 1,014 MiB `d_m1_` | 110.92→110.88 ms at 0K, bitwise | L2 and write combining already hide epilogue traffic.
**R14-Tree32** | 32-node speculative tree | 657 GPU rounds shadowed: 96.97→85.61 tok/s (−11.7%), greedy modeled −12.3% | +0.236 emitted tokens/round cannot cover +6.8 ms verification.
**R14-B1 (`propose_tree`)** | Fuse top-128 and 13.5 KB D2H into proposal graph | 5.076→5.092 ms at 256, 5.657→5.721 ms at wrap 2063 | WDDM graph fusion saves nothing over same-stream `propose + read_top128`.
**RDNA4 MXFP4 / 2-step DFlash** | Scaled MXFP4 WMMA or two unverified proposals | v3 architecture rejection before GPU trial | gfx1201 lacks MXFP4 WMMA and DFlash-2 assumes 16 tokens, five teacher taps and 16-row slack.
