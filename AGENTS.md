# Strict tj-rdna-hip rules (RDNA4 / gfx1201 / Windows WDDM)

These rules apply to **every** session and agent, including Codex CLI / Astra. Reject any change that violates even one rule.

## 1. No hardcoded models or projectors
- Never filter, validate, or branch on model or projector strings (e.g., `"muse-glimmer-1.5"`) in `src/`.
- Validate all vision compatibility by **structure and configuration**. Require `output_width == H`, `required_caps == 0`, `actual_device == config.device`, a memory plan that matches the device, and a `media_marker` that matches `projector.media_marker` (default `"<__media__>"`).
- Keep all upstream compatibility aliases in `vision/overlay.py` alongside the generic dispatch (`clip_projector_type_from_string`).

## 2. Quality, precision, and required gates
- Never trade precision, quality, or verification criteria for speed (`tok/s`).
- Maintain `< 0.001` parity with `ggml-base.dll` (13/13 types), pass `5/5` `--quality-gate` checks, and keep **0 VGPR/SGPR spills** in the HSACO (`audit_hsaco`).
- Never loosen thresholds, tolerances, or assertions in verification tests or scripts to make a change pass.

## 3. WDDM VRAM residency (`NON_LOCAL < 0.1 GiB`) and no hidden global hacks
- Allocate large tensors first. **Never** unload or reallocate `output.weight` / `g_head`. Free `d_tmp` immediately.
- Every `restore_after_vision()` or late allocation path must synchronize and verify `vram_nonlocal_usage <= kMaxNonLocalVramBytes` before decode.
- Change global environment variables (e.g., `GPU_RESOURCE_CACHE_SIZE`) only in modes that need them. Never silently overwrite an explicit user override.
- Never patch precision flags (e.g., `GGML_VK_DISABLE_F16`) behind the scenes. Expose all precision policies through configuration (`projector.vulkan_fp16`) with a documented safe default (`false` -> FP32 on `gfx1201`).

## 4. Text-only parity and HTTP contract
- For requests without images, preserve the text-only path, existing kernels, model IDs, and HTTP contract exactly.
- `ModelSession::has_projector()` reports only resident (`eager`) projectors. `on_demand` models retain 2-slot batching and hot-swap in text-only requests.
- For client validation errors (JSON, base64, MIME/magic header, size/count limits), return **HTTP 4xx** **before** opening an SSE `200 OK` stream, queueing the request, or unloading weights, even when the client sends `"vision_progress": true`.

## 5. AMD LLVM compiler (`gfx1201`)
- Always compile kernels with `-O3`. Never use `-mcumode`, `-misched=*`, or forced occupancy. They cause VGPR spills.
- Build host code as C++20 with `-O3 -march=native`.

## 6. Formal verification and required test suites
- For **KV prefix reuse, `RingWrites`, DFlash shed/reload, `archive_prefix`, rewind, or vision offload**, run TLC (`tests/run_batch_tlc.ps1` and/or `tests/run_vision_tlc.ps1`) and verify *safety* and *speculation availability*.
- For **serving / HTTP / chat**, run `tests/run_qa_protocol.ps1` (`-Wall -Wextra -Werror`) and run `tests/test_pi_shape.py` (`top_k=0, top_p=0.95`, multi-turn) at the release gate.
- For **vision (`src/vision_session.*`, `vision/*`, `src/model_registry.*`)**, run `vision/test_cpu.py` and `tests/run_on_demand_vision.ps1`.
- For **performance experiments**, read and update `EXPERIMENTS.md` before and after testing or discarding changes.

## 7. Workspace hygiene and operational limits
- Clean up temporary git worktrees and gigabytes of leftover data in `G:\dev\tmp`.
- Keep `models.config.json` in sync with local client configurations (e.g., `maxTokens` in Pi's `models.json`).
- Never kill or restart running servers, overwrite binaries in use, or run `git push` without explicit user approval.

## 8. Stable UI layout (permanent rule)
- Hover must never change the layout. Never insert or remove hover-dependent nodes from the layout. Always reserve a fixed-height slot or use overlays outside the layout flow.
- For every new UI, verify that neighboring controls' bounds stay the same with and without hover.
