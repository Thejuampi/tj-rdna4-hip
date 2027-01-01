# Fast Compact for Pi

The optional [extension](fast-compact.ts) targets Pi 1.12.0 and the local OpenAI-compatible server in v3.4.0. It uses two independent optimizations.

- When the previous request has a confirmed, recent cache entry, the extension replays its prefix and appends checkpoint instructions. It preserves the model output budget and disables tool calls. Missing coverage, a cache miss or an incomplete checkpoint returns control to Pi’s native compactor.
- After a manual compact, Pi returns control to the editor. The extension prepares the saved conversation with the current project instructions and skills while you type. It skips automatic retries and pending messages. The first actual request still sends the complete conversation and the server validates the shared tokens.

## Setup

1. Build and start the [server](../../README.md#build--run-windows--rocm). Configure Pi with provider ID `tj-rdna4-hip`, API `openai-completions`, and a loopback base URL such as `http://127.0.0.1:8095/v1`.
2. Copy `fast-compact.ts` to `~/.pi/agent/extensions/`. Keep only one copy there. Run `/reload` in Pi.
3. Run `/compact` during a conversation. Look for `[PREFILL]` on the server, then check `cached` and `pre` on the first `[HTTP]` line of the next turn. Another chat, a model change or a changed prompt can reduce reuse.

The extension sends conversation content to the configured local endpoint. Background preparation uses GPU time and the same cache policy as chat. With persistent KV enabled, cache pages may be written to disk. Remove the extension and run `/reload` to disable both optimizations.

## Server interface

`POST /v1/chat/prefill` takes a non-streaming, text-only chat request for the active model. Use the same messages, tools and reasoning settings as the next turn. The server declines background work when busy. A successful response contains the usage object, including `prompt_tokens`, `completion_tokens` (zero), `muse_cached` and `muse_prefill_ms`. It leaves the previous chat usage in `/status`.

For a checkpoint request to `POST /v1/chat/completions`, setting `muse_preserve_tool_prefix` to `true` with `tool_choice` set to `"none"` keeps the previous tool definitions in the prompt while blocking tool output routes. The default behavior of `tool_choice` stays unchanged.

## Measured behavior

On an RX 9070 XT, a 128,238-token session took 98.65 s to compact using Pi’s native fallback with disk cache hits. Preparing the new conversation took another 19.92 s of GPU time in the background. With a 60 s gap between compaction and the next message, the server reused 37,818 of 37,839 input tokens. Foreground prefill took 145 ms, visible text arrived in 2.15 s and the answer finished in 4.40 s. An earlier run without preparation took about 23.8 s for the same question. These are single-run measurements. Sending immediately can include the remaining preparation time.

## Offline integration tests

Run from the repository root with Node 24, a global npm installation of `@earendil-works/pi-coding-agent@1.12.0` and a C++20 compiler on PATH (`g++.exe` or set `CXX`). Set `MUSE_TOKENIZER` to the absolute path of the Muse tokenizer. Tests build the CPU renderer and mock HTTP.

```powershell
$env:PI_PACKAGE = Join-Path (npm root -g) '@earendil-works/pi-coding-agent'
$env:MUSE_TOKENIZER = 'C:\models\Muse-Glimmer-1.5-30B-GGUF\tokenizer.json'
node --test tests/test_fast_compact.mjs
```
