# Switching between text conversations

Resend full history to the same loaded model. Reuse matches token IDs and leaves at least one prompt token for logits.

Engine TTFT on a Windows RX 9070 XT includes restore and suffix prefill. Cold and return matched 202,048 first-step FP32 logits bitwise and six generated IDs.

| Mode | Prompt tokens | Reused tokens | Cold | Return |
|---|---:|---:|---:|---:|
| Raw | 3,072 | 2,816 | 1,574 ms | 164 ms |
| Raw | 3,109 | 3,072 | 1,717 ms | 165 ms |
| DFlash | 4,096 | 3,840 | 2,146 ms | 167 ms |
| DFlash | 4,133 | 4,096 | 2,296 ms | 160 ms |
| DFlash | 12,605 | 12,544 | 6,775 ms | 195 ms |

Snapshots pair native full-attention KV/scales with sliding-window state at committed 256-token boundaries. Inactive snapshots use `--context-cache-mib N` (default 2304 MiB, LRU, zero disables). `--kv-cache-dir` enables disk persistence capped by `--kv-cache-mib`. `EngineConfig::cold_prefix_only` restricts the checker to uninterrupted prefill. Serving also caches pages from short turns, decode and verification.

Run from the repository root with a free GPU and `tokenizer.json` beside the GGUF.

```powershell
$model = 'path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'
$draft = 'path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf'
.\build.ps1 -OutDir build\chat-tests
.\tests\build_raw_checks.ps1 -ChatSwitch -OutDir build\chat-tests
$module = '.\build\chat-tests\rdna4_kernels.hsaco'
.\build\chat-tests\check_chat_switch.exe --model $model --hsaco $module --tokens 3072
.\build\chat-tests\check_chat_switch.exe --model $model --hsaco $module --draft $draft --tokens 4096 --long-tokens 12605
```
