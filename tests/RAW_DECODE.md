# Raw decode on the RX 9070 XT

Use the original Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS GGUF with `--model` and `--no-spec`. Omit `--draft`, `--models-config`, and `--weight-delta`. The startup log should show `draft=none, spec=off`. Build the executable and `rdna4_kernels.hsaco` together. An old module expects 256 threads for every matrix-vector product.

## Raw attention projections after v0.7.0

**Raw prose decode rose from 45.052 to 45.591 tok/s (+1.20%).** The candidate won 3 of 3 pairs of fresh CLI launches. All six runs produced the same 256-token passage from a 183-token prompt. Median time per decoded token fell from 22.196 to 21.934 ms across the 255 steps after prefill. The comparison used the v0.7.0 kernels and the same local host changes on both sides, apart from the new launches.

The one-token graph went from **787 to 631 kernel launches** (−19.8%). Each of the 52 layers saves three launches.

- Q runs alongside K and the attention gate runs alongside V. Each workgroup still writes one 128-row tile of one split into the existing buffers. Both projections share an input. The FP32 dot products keep the original lanes and split boundaries.
- The kernel that normalizes Q and K and writes the cache now reads those partial sums directly. For sliding attention it reproduces the original reduction order in each wave and rounds both rotary products to FP32 separately. Letting the compiler combine a product and an addition changed scores even when the winning token stayed the same.

This path requires unpatched one-token GGUF decode, Q8_0 K and V weights and no draft features. Prefill and verification keep their existing paths. The context capacity is unchanged.

### Decode through 80,000 tokens

Each row uses six pairs of 32 greedy steps with a shared prefilled prefix. The graphs rotated order between rounds. Longer prompts included synthetic logbook entries. Throughput is the reciprocal of the median time per step. Gain compares these throughputs. The paired median compares runs in the same round before taking the median. These measures can differ as clocks and desktop load vary.

| Starting tokens | v0.7.0 tok/s | Updated tok/s | Gain | Median gain per pair | Faster runs |
|---:|---:|---:|---:|---:|---:|
| 256 | 45.75 | 46.30 | +1.19% | +0.83% | 4/6 |
| 2,047 | 45.43 | 45.99 | +1.22% | +1.35% | 6/6 |
| 2,303 | 44.99 | 45.48 | +1.07% | +1.69% | 5/6 |
| 16,384 | 44.77 | 45.42 | +1.45% | +1.04% | 5/6 |
| 40,960 | 43.85 | 44.39 | +1.24% | +1.66% | 5/6 |
| 79,968 | 41.93 | 42.33 | +0.94% | +0.77% | 6/6 |

A separate screen at 256 and 79,968 tokens used 12 pairs at each position. It measured 45.87 → 46.54 tok/s and 43.46 → 43.92 tok/s, respectively. Including that screen, the combined change won **54 of 60** pairs against v0.7.0. Compared with pairing the projections alone, adding the fused normalization won 41 of 60, with a median incremental gain of 0.24% per pair. The 79,968-token runs stopped at exactly 80,000 tokens.

### Output checks

The six-position sweep matched all 192 IDs and all 202,048 FP32 logits per step. Independent replay matched 538 raw trace steps and 96 attention outputs against the saved reference traces used for v0.7.0. Across these checks, **826 IDs and 166,891,648 scores matched bit for bit**. The 538-step trace matched again with HIP graphs disabled.

The `--optimized` GGML checker now compares all 104 projection pairs before any sums can hide a difference. All **2,396,160 FP32 partials** matched the separate kernels. It also checks Q, gate, keys, values and scales for both attention paths at 12 positions through 79,999. All 13 sampled GGML formats, 12 token-selection cases and six task checks passed. Retrieval prompts contained 16,506 and 79,194 tokens.

### Radeon GPU Profiler comparison

Two captures per build used the same short prompt. Each trace started at dispatch 6,600 and covered one graph's worth of dispatches, which can cross a token boundary. Values are the mean of the two captures per build. Timing ran with profiling disabled.

| AMD hardware counter | v0.7.0 | Updated |
|---|---:|---:|
| Memory unit busy | 93.14% | 89.51% |
| Memory unit stalled | 12.64% | 14.08% |
| L2 cache hit | 69.35% | 69.36% |
| Video memory fetched | 10.095 GB | 10.118 GB |
| Video memory written | 0.078 GB | 0.107 GB |

The profiles show nearly unchanged read traffic and more time stalled on memory. The measured improvement coincides with fewer launches. The counters do not show a bandwidth saving. Both builds reported zero PCIe bytes during these captures. The profiler restored GPU clocks after each capture.

## Capture a hardware profile

On Windows 11, extract the [AMD Radeon Developer Tool Suite](https://gpuopen.com/rgp/) and set `$rdp` to the [Radeon Developer Panel CLI](https://gpuopen.com/manuals/rdp_manual/radeon_developer_panel_cli/) executable. Use the same HIP runtime path as for the engine. Run one model process at a time. Each capture needs a new output name.

```powershell
$rdp = 'path\to\RadeonDeveloperPanelCLI.exe'
$model = 'path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'
python tests\profile_raw.py capture --rdp $rdp --model $model --exe build\tj-rdna4-hip.exe --out build\decode.rgp
python tests\profile_raw.py report build\decode.rgp
```

Open the `.rgp` file in Radeon GPU Profiler to inspect individual dispatches. The report command accepts multiple traces and runs without a GPU. It reads uncompressed AMD RDF v3 counter chunks produced by RDP CLI 1.0, summing hits and requests or cycle counts before computing each ratio. The adjacent `.rdp.log` records the capture status and clock restoration.

Keep traces local if they contain machine details or private paths. The defaults use the bundled short prompt, with `--no-spec` and no weight patch. For v0.7.0 pass `--count 787`. The new default is 631. Adjust `--start` and `--count` if the graph or the model loading sequence changes. Check the timeline after changing these values. The engine's `--profile` mode synchronizes after each launch and measures a different execution path.

## Selecting which weight reads to cache in v0.7.0

**Raw prose decode improved from 44.917 to 45.973 tok/s (+2.35%)** with the original model and speculation disabled. All three pairs of fresh CLI launches favored the update. The same 183-token prompt produced identical 256-token output on all six runs. The v0.6.0 kernels measured 44.907–45.160 tok/s in this session. The updated kernels measured 45.909–46.074 tok/s. Compare the builds within a session because GPU clocks and desktop load vary.

The updated decode kernels stream 8-byte and 16-byte loads in the lane-major weight layout. The 2-byte and 4-byte reads of scales and high bits use the normal cache policy. IQ2_S retains the normal policy for every plane. IQ3_XXS now streams its wide reads. For IQ4_XS, the output projection caches scale words and alternates the cache policy across adjacent 32-byte planes. Only the one-token matrix-vector kernels changed.

On this RX 9070 XT build, 201 of 206 kernel binaries matched v0.6.0 byte for byte. In Q2_K, Q3_K, IQ3_XXS, IQ3_S and IQ4_XS, disassembly showed that the only changes were 30 global load cache hints. Every arithmetic instruction and every load address stayed the same.

### Raw decode by context length

The updated kernel won **42 of 42** paired runs. At each starting position, both graphs shared the same fully prefilled prefix. Each measurement covered 32 greedy steps. The graphs took turns going first. Throughput is the reciprocal of the median time per step across six runs. Longer prompts contained synthetic logbook entries.

| Starting tokens | v0.6.0 tok/s | Updated tok/s | Gain | Faster runs |
|---:|---:|---:|---:|---:|
| 256 | 45.35 | 46.12 | +1.69% | 6/6 |
| 2,047 | 44.40 | 44.85 | +1.01% | 6/6 |
| 2,303 | 44.52 | 45.31 | +1.79% | 6/6 |
| 16,384 | 44.12 | 44.86 | +1.69% | 6/6 |
| 81,920 | 42.45 | 43.15 | +1.65% | 6/6 |
| 145,408 | 40.87 | 41.85 | +2.38% | 6/6 |
| 294,880 | 37.82 | 38.62 | +2.10% | 6/6 |

The sweep matched every token and all 202,048 FP32 scores for each of its 224 steps. Independent comparisons against the saved v0.5.0 traces already matched by v0.6.0 covered 538 raw steps and 96 attention outputs. Together these checks matched **858 token IDs and 173,357,184 FP32 scores bit for bit**. The raw trace also matched with HIP graphs disabled. All 13 sampled GGML formats, 12 token selection cases and six task checks passed, including 16K and 80K retrieval.

### Radeon GPU Profiler measurements

Two captures per build used the same host executable, prompt and dispatch range. The second pair reversed the capture order. The table reports the mean of the two readings for each build. Each capture contains 787 consecutive dispatches starting at dispatch 6,600 during greedy generation. One graph launches 787 kernels. This measurement can cross a token boundary.

| AMD hardware counter | v0.6.0 | Updated |
|---|---:|---:|
| Memory unit stalled | 18.68% | 12.59% |
| Memory unit busy | 91.63% | 93.15% |
| L2 cache hit rate | 60.89% | 69.36% |
| Video memory fetched | 10.467 GB | 10.095 GB |
| Video memory written | 0.098 GB | 0.078 GB |

Memory busy time includes stalls. Both updated captures reported zero LDS bank conflicts. Because the load hints leave shared-memory access unchanged, we excluded this reading from the comparison. Both pairs showed fewer bytes fetched and fewer cycles stalled on memory with the update. The profiler changes GPU clocks during collection, so the throughput tests run separately with profiling disabled.

## Streaming weight reads and attention scheduling in v0.6.0

**Raw prose decode rose from 43.887 to 45.317 tok/s (+3.26%).** The baseline used the v0.5.0 kernels. Both sides used the same local executable, original GGUF, greedy decoding, and one RX 9070 XT on Windows. Two pairs of independent CLI launches reversed the order for the second pair. The 183-token prompt produced identical 256-token passages. Timing covers the 255 steps after the first token from prefill.

The newer matrix-vector kernels use non-temporal loads for selected weight formats, unroll fixed-size dequantization loops and schedule more independent loads together. IQ3_XXS and IQ2_S retain their previous cache policy. Adjacent waves now process the two KV heads of the same full-attention split. They load packed V bytes early and apply the original scales at the same point in the calculation. The sliding-window kernel gives the compiler more freedom to schedule loads. The model weights, precision, split boundaries, accumulation order and context limit are unchanged.

### Decode speed by context length

Each row uses six pairs of 32 greedy steps. The graphs shared one model and the same prefilled prefix. The order of the two graphs reversed every other round. Each throughput is the reciprocal of median per-step latency. The prompts include synthetic logbook entries and writing instructions. Model loading, prefill, graph capture and copying logits for validation were outside the timed intervals.

| Starting tokens | Previous tok/s | Updated tok/s | Gain | Faster runs |
|---:|---:|---:|---:|---:|
| 256 | 43.48 | 45.00 | +3.50% | 6/6 |
| 2,047 | 42.75 | 43.87 | +2.62% | 5/6 |
| 2,303 | 43.23 | 44.21 | +2.28% | 6/6 |
| 16,384 | 42.80 | 43.69 | +2.08% | 6/6 |
| 81,920 | 40.87 | 42.25 | +3.37% | 6/6 |
| 145,408 | 39.40 | 40.52 | +2.84% | 6/6 |
| 294,880 | 37.67 | 37.90 | +0.61% | 3/6 |

The updated graph won 38 of the 42 paired runs. At the context limit it won just three of six, so the small median gain there is inconclusive. Clock speeds and desktop load can vary across sessions. Compare the two columns within this run.

### Output checks

- The graphs matched all 202,048 FP32 logits and all token IDs for the 224 steps in the context sweep, including the final 32 positions at the context limit.
- Independent runs matched 538 token IDs and 108,701,824 logits bit for bit with graphs enabled and again with graphs disabled. These cover prose, code, arithmetic, the window boundaries and KV allocation growth.
- The extra attention trace matched 96 token IDs and 19,396,608 logits. It tests prompt chunks of 1 through 16 tokens and each output row of 16-token verification across the 2,048-token sliding window and 2,304-slot ring.
- The sampled matrix-vector comparison passed all 13 formats at 256 threads and all 12 applicable formats at 128 threads. All 12 argmax cases passed. The compiled module contains 206 kernels with no reported spills or private storage.

These results establish exact agreement on the tested inputs. They apply to raw decode of the original model. Speculative decoding and concurrent requests have different throughput.

## Earlier optimization in v0.5.0

- Each projection still uses the same split boundaries, FP32 operations and lane order. Workgroups for the 6,656 and 19,968 row projections now cover 64 rows. The two wave halves exchange their partial sums directly.
- The one-token graph merges the attention result and its sigmoid gate in each of the 52 layers. A single kernel combines the four ordered partial sums, residual update and next RMS normalization at 103 boundaries.
- The vocabulary reduction uses two passes over contiguous ranges. It preserves the first ID on ties and leaves the full logits available to callers. It reuses projection scratch.
- The measured count fell from 1,044 to 787 kernel launches per token. The model, quantization, KV format, attention window, and context limit are unchanged.

### Measurements

The reference was the working tree at `eddae14` **including local changes** immediately before the optimization. Both builds used the same Windows machine, one RX 9070 XT, `gfx1201`, and the same `build.ps1` flags.

**Raw prose decode improved from 39.787 to 42.235 tok/s (+6.15%).** Four pairs of independent CLI launches alternated the order of the builds. The same 183-token prompt produced an identical 256-token passage on all eight runs, with no loop recovery. The first token comes from prefill. Median latency across the remaining 255 steps fell from 25.134 to 23.677 ms/token. The original runs ranged from 39.52 to 39.80 tok/s and the optimized runs from 42.03 to 42.38 tok/s.

The table measures warmed greedy `decode1` with HIP graphs. Each row uses eight alternating pairs of 32 consecutive steps. Latencies are medians of per-run averages. Throughput is the reciprocal of median latency. The optimized graph won all 56 pairs.

| Starting tokens | Original ms/token | New ms/token | Original tok/s | New tok/s | Gain | Observed ms/token ranges (original / new) |
|---:|---:|---:|---:|---:|---:|---|
| 256 | 25.158 | 23.871 | 39.75 | 41.89 | +5.39% | 25.04–25.63 / 23.60–24.79 |
| 2,047 | 25.398 | 23.796 | 39.37 | 42.02 | +6.73% | 24.29–25.67 / 23.34–24.12 |
| 2,303 | 25.623 | 24.150 | 39.03 | 41.41 | +6.10% | 24.33–26.13 / 23.96–24.44 |
| 16,384 | 24.677 | 23.697 | 40.52 | 42.20 | +4.14% | 24.51–25.03 / 23.64–23.94 |
| 81,920 | 25.505 | 24.619 | 39.21 | 40.62 | +3.60% | 25.44–25.66 / 24.49–24.73 |
| 145,408 | 26.145 | 25.258 | 38.25 | 39.59 | +3.51% | 26.03–26.22 / 25.17–25.36 |
| 294,880 | 29.783 | 28.643 | 33.58 | 34.91 | +3.98% | 29.67–30.20 / 28.54–29.11 |

One model stayed resident. Separate graphs used the same prefilled prefix and next token. The longer prompts contain synthetic logbook entries and writing instructions. Some continuations repeated the logbook style. Timing excludes prefill, graph creation, cache allocation, and validation copies. At the maximum allocation, DXGI reported 12.335 GiB local usage and at most 0.095 GiB non-local. All 206 compiled kernels had zero reported register spills and zero private storage.

Four screening rounds compared 21 variants and combinations. Aggressive weight prefetching introduced register spills. Lighter prefetching, alternate IQ sign expansion, changed workgroup ordering and a full-attention shortcut failed to produce consistent additional gains. Reading 9.919 GB of weights per token at 42 tok/s corresponds to about 417 GB/s of useful weight traffic. It excludes KV, other traffic and cache effects. Actual memory bus utilization was not measured.

### Exactness checks

Both graphs produced identical token IDs and all 202,048 FP32 logits at 32 steps per position (45,258,752 scores). An independent record/replay test on separate builds matched all 538 IDs and 108,701,824 FP32 scores bit for bit, with graphs enabled and disabled. It covers 256 tokens of prose, code, arithmetic through the stop token, a 257-token prompt, two window boundaries, and growth from 16,384 to 32,768 KV slots.

All six task checks passed, including 16K and 80K retrieval. For the matrix-vector test, 128 rows per sampled tensor matched GGML dequantization for 256 one-hot inputs and one dense vector. There were zero differing result bits against the reference GPU across 13 formats at 256 threads and 12 applicable formats at 128 threads. Twelve token-selection cases covered ties, signed zeros, NaNs and infinities.

These checks cover the measured inputs. Repeat them after changing compilers or floating-point options because the fused kernel explicitly matches the original compiler's FP32 contraction order.

## Reproduce the checks

Run from the optimized project root, with `tokenizer.json` beside the model. Point `$model` and `$dll` at your local files. Use the same ROCm SDK in both builds. If your SDK location differs from the default, update both copies of `build.ps1` and pass `-Rocm` to the test build scripts. The regular trace takes about 415 MiB and the attention trace takes about 74 MiB.

```powershell
$model = 'path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'
$dll = 'path\to\ggml-base.dll'
$base = '.\build\reference-v0.7.0'
git worktree add --detach $base v0.7.0
$trace = ".\build\raw\trace-$([guid]::NewGuid()).bin"
& "$base\build.ps1" -OutDir build
.\build.ps1 -OutDir build\raw
.\tests\build_raw_checks.ps1 -SourceRoot $base
.\tests\build_raw_checks.ps1 -OutDir build\raw

$old = "$base\build\rdna4_kernels.hsaco"
$new = '.\build\raw\rdna4_kernels.hsaco'
.\build\raw\check_ggml.exe --model $model --dll $dll --hsaco $new --reference-hsaco $old --optimized
& "$base\build\check_decode.exe" $model $old --record $trace
.\build\raw\check_decode.exe $model $new --compare $trace
.\build\raw\check_decode.exe $model $new --compare $trace --no-graphs
$attention = "$trace.attention"
.\build\raw\check_decode.exe $model $old --record $attention --attention
.\build\raw\check_decode.exe $model $new --compare $attention --attention
.\build\raw\tj-rdna4-hip.exe --model $model --no-spec --quality-gate --needles 16,77
.\tests\bench_raw.ps1 -Model $model -Reference "$base\build\tj-rdna4-hip.exe" -Candidate '.\build\raw\tj-rdna4-hip.exe' -Pairs 3
```

The CLI benchmark runs one process at a time, reversing the order each pair. It rejects loop recovery, early termination and changed text. The full-logit test copies scores to the host on every step and is intentionally separate from timing.

These commands compare a clean v0.7.0 checkout with the current build. The context sweeps used a separate experimental harness with the graphs resident on one GPU. Needle depths are approximate. The 77K setting leaves room for the prompt wrapper below 80,000 tokens.
