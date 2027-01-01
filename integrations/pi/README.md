# Fast Compact for Pi

The [extension](fast-compact.ts) targets Pi 1.12.0 and server v3.4.0.

- **Checkpoint.** Replay a confirmed cached prefix with checkpoint instructions, preserve the output budget and disable tool calls. Cache misses or incomplete checkpoints fall back to Pi.
- **Background prefill.** After manual compaction, prepare saved history with current instructions and skills. The next request sends full history for token matching.

1. [Start the server](../../README.md#build--run-windows--rocm). Set provider `tj-rdna4-hip`, API `openai-completions` and base URL `http://127.0.0.1:8095/v1`.
2. Copy `fast-compact.ts` to `~/.pi/agent/extensions/`, run `/reload`, then `/compact`. Check `[PREFILL]` and the next `[HTTP]` line’s `cached` and `pre`.

`POST /v1/chat/prefill` warms matching text-only, non-streaming requests for the active model when idle. Usage includes `prompt_tokens`, `completion_tokens` (0), `muse_cached` and `muse_prefill_ms`. `/status` keeps prior chat usage. On `POST /v1/chat/completions`, `muse_preserve_tool_prefix` with `tool_choice` set to `"none"` preserves tool definitions and blocks tool calls.

In a 128,238-token session, native compaction took 98.65 s and background preparation 19.92 s. After a 60 s pause, the RX 9070 XT reused 37,818/37,839 tokens (145 ms prefill, 2.15 s TTFT, 4.40 s total vs ~23.8 s without preparation, single runs).

Offline tests from the repo root require Node 24, global `@earendil-works/pi-coding-agent@1.12.0`, a C++20 compiler (`g++.exe` or `CXX`) and the Muse tokenizer.

```powershell
$env:PI_PACKAGE = Join-Path (npm root -g) '@earendil-works/pi-coding-agent'
$env:MUSE_TOKENIZER = 'C:\models\Muse-Glimmer-1.5-30B-GGUF\tokenizer.json'
node --test tests/test_fast_compact.mjs
```
