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

Cold and restored runs matched all 202,048 first-step FP32 logits bit for bit and the six generated token IDs. The test also covers appended text, a return after a short request, a hot continuation containing generated tokens, and a one-token edit near the start that must miss.

## What is cached

The live model keeps one active GPU cache. When a different prompt needs its pages, the engine saves the full-attention keys, values and scales in their native layout. It pairs these with the sliding attention and optional draft windows from the same prompt boundary. Complete 256-token prefill pages can be replayed, leaving at least one prompt token to compute the next output. Generated tokens and short prefill tails can use different arithmetic. The engine retains an earlier complete prefix if needed and recomputes the rest on return.

The least recently used inactive conversations are discarded first. The default budget of 2,304 MiB covers inactive snapshots. The live checkpoint, an earlier aligned window during a hot continuation and temporary transfers can require additional RAM. Repeated returns can retain a copy of the active full-attention pages if they fit. Allocation pressure, an oversized entry or missing draft state can result in a cold prefill. The cache does not create conversation files. Image requests and sessions with strict memory admission use the existing live cache.

Use `--context-cache-mib N` when starting the server to change the budget in MiB. Zero disables inactive snapshots. Changing model IDs destroys the session, even when both entries use the same GGUF with different patches.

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
