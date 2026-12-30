# Switching between text conversations

Keep the same model loaded and send the full conversation history with each request. No session ID is required. The server compares the actual token IDs before restoring anything. A change near the start of a conversation, such as a changed system message, can prevent reuse.

## Time to first token

These are individual cold and return measurements on a Windows RX 9070 XT using the original Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS GGUF. Two synthetic conversation histories alternated on the same loaded model. Time starts at the call to the generation engine and ends at the first generated token, including cache selection, copying and suffix prefill. Model loading, tokenization and network time are excluded.

| Mode | Prompt tokens | Reused tokens | Cold | Return |
|---|---:|---:|---:|---:|
| Raw | 3,072 | 2,816 | 1,574 ms | 164 ms |
| Raw | 3,109 | 3,072 | 1,717 ms | 165 ms |
| DFlash | 4,096 | 3,840 | 2,146 ms | 167 ms |
| DFlash | 4,133 | 4,096 | 2,296 ms | 160 ms |
| DFlash | 12,605 | 12,544 | 6,775 ms | 195 ms |

Cold and restored runs matched all 202,048 first-step FP32 logits bit for bit and the six generated token IDs. The test also covers appended text, a return after a short request, a hot continuation containing generated tokens, and a one-token edit near the start that must miss. For this comparison, `check_chat_switch` selects `EngineConfig::cold_prefix_only`. Its switch and restart checks use only checkpoints produced by uninterrupted page prefill.

## What is cached

The live model keeps one active GPU cache. On a switch, the engine saves full-attention keys, values and scales in their native layout, paired with the sliding window at a committed 256-token boundary. Normal serving includes pages completed by short turns, decode and verification. A return must leave at least one prompt token for logits. Appending text can therefore reuse a full page that ended at the previous prompt length. Short batches and generated tokens can round differently from a cold prefill.

The default 2,304 MiB RAM budget covers inactive snapshots, with least recently used entries evicted first. The live checkpoint, an earlier prompt window and temporary transfers can require additional RAM. A missing draft window still allows target reuse. DFlash can propose again after 2,048 contiguous new rows have been injected. Image requests and sessions with strict memory admission use the existing live cache.

Use `--context-cache-mib N` to change the RAM budget. Zero disables the RAM tier. With `--kv-cache-dir` enabled, hot checkpoints are persisted on a switch. Cold checkpoints are written on RAM eviction or session shutdown. Disk storage is limited by `--kv-cache-mib`. Changing model IDs destroys the resident session. The disk cache separates model, patch and configured draft identities and keeps live page variants separate from cold pages.

## Run the comparison

Use a free GPU. Run these PowerShell commands from the project directory and point the variables at local files. The tokenizer must be beside the GGUF.

```powershell
$model = 'path\to\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf'
$draft = 'path\to\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf'
.\build.ps1 -OutDir build\chat-tests
.\tests\build_raw_checks.ps1 -ChatSwitch -OutDir build\chat-tests
$module = '.\build\chat-tests\rdna4_kernels.hsaco'
.\build\chat-tests\check_chat_switch.exe --model $model --hsaco $module --tokens 3072
.\build\chat-tests\check_chat_switch.exe --model $model --hsaco $module --draft $draft --tokens 4096 --long-tokens 12605
```
