# Raw decode on the RX 9070 XT

Use the original Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS GGUF with `--model` and `--no-spec`. Omit `--draft`, `--models-config` and `--weight-delta`. Check for `draft=none, spec=off`. Build the executable and `rdna4_kernels.hsaco` together. Older modules expect 256 threads for every matrix-vector product.

## Milestones

Prose decode went from 39.787 to 45.591 tok/s over four revisions, and one-token launches fell from 1,044 to 631. Each paired CLI comparison used one Windows RX 9070 XT, the same 183-token prompt and identical 256-token passages. Timing covers the 255 steps after prefill. Compare rates within each session because GPU clocks and desktop load vary.

- **v0.5.0, 39.787 → 42.235 tok/s (+6.15%).** The baseline was `eddae14` with local changes. Smaller 64-row tiles for the 6,656- and 19,968-row projections, fused attention gates and residual/RMS updates, and a two-pass argmax cut launches from 1,044 to 787. Argmax keeps the first ID on ties and retains full logits.
- **v0.6.0, 43.887 → 45.317 tok/s (+3.26%).** Selected weight reads became non-temporal, dequantization loops were unrolled, and adjacent waves process both KV heads in a full-attention split. Earlier V loads and new sliding-window scheduling preserve the FP32 operation order. IQ3_XXS and IQ2_S kept their cache policies.
- **v0.7.0, 44.917 → 45.973 tok/s (+2.35%).** Stream wide 8- and 16-byte reads, including IQ3_XXS, and cache narrow scales and high bits. IQ2_S keeps its existing policy. IQ4_XS caches scales and alternates policy across adjacent 32-byte planes. Of 206 kernels, 201 were byte-identical. The other five (Q2_K, Q3_K, IQ3_XXS, IQ3_S and IQ4_XS) changed only 30 load hints.
- **After v0.7.0, 45.052 → 45.591 tok/s (+1.20%, 3/3 pairs, 22.196 → 21.934 ms/token).** Pair Q/K and gate/V projections in 128-row tiles and feed their partials directly into Q/K normalization and KV writes. The sliding path preserves wave reduction order and rounds the two rotary products separately. This saves three launches per layer across 52 layers (787 → 631). It requires unpatched one-token decode with Q8_0 K/V and draft features off. Prefill, verification and context capacity are unchanged.

## Context-length sweep

Each cell is baseline → candidate in tok/s within that release’s comparison. Each row timed paired warmed graphs for 32 greedy steps with the same prefilled prefix and alternating order. Throughput is the reciprocal of median latency. The v0.5.0 sweep used eight pairs per position. Later sweeps used six.

| Starting tokens | v0.5.0 | v0.6.0 | v0.7.0 | Post-v0.7.0 |
|---:|---:|---:|---:|---:|
| 256 | 39.75 → 41.89 | 43.48 → 45.00 | 45.35 → 46.12 | 45.75 → 46.30 |
| 2,047 | 39.37 → 42.02 | 42.75 → 43.87 | 44.40 → 44.85 | 45.43 → 45.99 |
| 2,303 | 39.03 → 41.41 | 43.23 → 44.21 | 44.52 → 45.31 | 44.99 → 45.48 |
| 16,384 | 40.52 → 42.20 | 42.80 → 43.69 | 44.12 → 44.86 | 44.77 → 45.42 |
| 40,960 | | | | 43.85 → 44.39 |
| 79,968 | | | | 41.93 → 42.33 |
| 81,920 | 39.21 → 40.62 | 40.87 → 42.25 | 42.45 → 43.15 | |
| 145,408 | 38.25 → 39.59 | 39.40 → 40.52 | 40.87 → 41.85 | |
| 294,880 | 33.58 → 34.91 | 37.67 → 37.90 | 37.82 → 38.62 | |

The first three milestones won 56/56, 38/42 and 42/42 pairs. The v0.6.0 gain at the context limit was inconclusive (3/6). Post-v0.7.0 won 54/60 including an extra 12 pairs each at 256 and 79,968 (45.87 → 46.54 and 43.46 → 43.92 tok/s). Fused normalization won 41/60 over pairing alone, with a 0.24% median paired gain. The latest sweep ended at exactly 80,000 tokens. At the v0.5.0 maximum allocation, DXGI reported 12.335 GiB local and at most 0.095 GiB non-local.

## Bitwise checks

The sweeps matched every token and all 202,048 FP32 logits per step. Exact replay matched 538 raw steps with HIP graphs on and off, plus 96 attention outputs covering prompt chunks and verify16 across the 2,048-token window and 2,304-slot ring. Raw traces cover prose, code, arithmetic, window boundaries and KV growth. The latest sweep and replays matched 826 IDs and 166,891,648 scores.

GGML checks passed 13/13 formats at 256 threads and 12/12 applicable formats at 128 threads, plus 12 argmax cases and six task checks including 16K and 80K retrieval. The `--optimized` checker also matched all 2,396,160 FP32 partials from 104 projection pairs and checked Q, gate, K, V and scales at 12 positions through 79,999. Earlier 206-kernel builds reported zero spills and zero private storage. Repeat the checks after compiler or floating-point option changes.

## Radeon GPU Profiler

Each column averages two captures starting at dispatch 6,600, spanning one graph’s launch count and possibly crossing a token boundary. v0.7.0 values show the captures for both comparisons, in order.

| AMD counter | v0.6.0 | v0.7.0 | Post-v0.7.0 |
|---|---:|---:|---:|
| Memory unit busy | 91.63% | 93.15% / 93.14% | 89.51% |
| Memory unit stalled | 18.68% | 12.59% / 12.64% | 14.08% |
| L2 hit rate | 60.89% | 69.36% / 69.35% | 69.36% |
| VRAM fetched | 10.467 GB | 10.095 GB / 10.095 GB | 10.118 GB |
| VRAM written | 0.098 GB | 0.078 GB / 0.078 GB | 0.107 GB |

v0.7.0 reduced read traffic and stall time. The latest comparison saw nearly unchanged reads, more stalls and zero PCIe bytes on both builds. Measure throughput with profiling disabled. The engine’s `--profile` synchronizes each launch.

On Windows 11, extract the [AMD Radeon Developer Tool Suite](https://gpuopen.com/rgp/) and point `$rdp` at the [Radeon Developer Panel CLI](https://gpuopen.com/manuals/rdp_manual/radeon_developer_panel_cli/) executable. Use the engine’s HIP runtime path, one model process and a fresh output name per capture.

```powershell
$rdp = 'path\to\RadeonDeveloperPanelCLI.exe'
$model = 'path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'
python tests\profile_raw.py capture --rdp $rdp --model $model --exe build\tj-rdna4-hip.exe --out build\decode.rgp
python tests\profile_raw.py report build\decode.rgp
```

The default is `--count 631`. Pass `--count 787` for v0.7.0. Adjust `--start` and `--count` for other graphs or loading sequences and check the timeline in RGP. The report accepts multiple uncompressed AMD RDF v3 traces from RDP CLI 1.0 and runs without a GPU. The adjacent `.rdp.log` records capture status and clock restoration.

## Reproduce the checks

Run from the project root with `tokenizer.json` beside the model. Set `$model` and `$dll` to local files. Use the same ROCm SDK in both builds. For a custom SDK path, update both copies of `build.ps1` and pass `-Rocm` to the test builds. Raw and attention traces take about 415 MiB and 74 MiB.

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

The CLI benchmark alternates fresh processes and rejects loop recovery, early termination and changed text. Context sweeps used a separate resident-graph harness. Timing excludes model load, prefill, cache allocation, graph capture and logit copies. The 77K needle leaves space for the prompt wrapper under 80,000 tokens.
