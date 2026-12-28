# Raw decode on the RX 9070 XT

Use the original Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS GGUF with `--model` and `--no-spec`. Omit `--draft`, `--models-config`, and `--weight-delta`. The startup log should show `draft=none, spec=off`. Build the executable and `rdna4_kernels.hsaco` together. An old module expects 256 threads for every matrix-vector product.

## Streaming weight reads and attention scheduling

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
$base = '.\build\reference-v0.5.0'
git worktree add --detach $base v0.5.0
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
.\build\raw\tj-rdna4-hip.exe --model $model --no-spec --quality-gate --needles 16,80
.\tests\bench_raw.ps1 -Model $model -Reference "$base\build\tj-rdna4-hip.exe" -Candidate '.\build\raw\tj-rdna4-hip.exe' -Pairs 2
```

The CLI benchmark runs one process at a time, reversing the order each pair. It rejects loop recovery, early termination and changed text. The full-logit test copies scores to the host on every step and is intentionally separate from timing.

These commands compare a clean v0.5.0 checkout with the current build. The seven-position sweeps used a separate experimental harness with both graphs resident on one GPU.
