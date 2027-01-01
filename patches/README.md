# Weight-Delta Patches (`GLMDLT01`)

Low-rank pre-postnorm weight-delta sidecars loaded by `tj-rdna4-hip` via `--weight-delta <file>` or the optional `"weight_delta"` field in `models.config.json`.

## `glimmer-1.5-svd-ultra-v3.patch`

The v3.5.0 server configuration preloads `glimmer obliterated 1.5 ultra`. Ultra uses the same base GGUF, 34 projection records and factor values as the unit patch below. It doubles every active gain. The patch is 853,688 bytes and its SHA-256 is `e3f314d9584c8ec1b84cb8503029de44cbad6d71a0d6cb0e8de4b3bca1cad8b7`.

To use the original projection strength, select `glimmer obliterated 1.5`. To run the unpatched weights, select `glimmer 1.5`. Reasoning effort is a separate request setting.

## `glimmer-1.5-svd-unit-v1.patch`

- **Size:** 853,688 bytes (`0.81 MiB`)
- **SHA-256:** `05B89E5023BBD81B625FE6F96E9FB8480F4C2BEFAFFDD00F91FCBC313FEC144D`
- **Target base model (applied at runtime to pristine base weights):**
  - [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) — `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (`12,627,774,976` bytes, SHA-256 `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762`)
- **Derived from (SVD-denoised weight diff `ΔW = W_ablit − W_base`):**
  - [uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF](https://huggingface.co/uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF) — `Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_XXS.gguf`

### Why this patch exists

The quantized third-party abliterated GGUF carries 18–92% relative L2 weight distortion across 104 re-quantized tensors, causing severe verbatim repetition loops. SVD analysis of `ΔW` revealed a clean rank-2 directional subspace in middle layers (`19–42`, `> 0.90` cross-branch cosine, up to `10.58×` above the Marchenko–Pastur noise edge) buried under **98.09%** quantization noise energy.

This patch extracts only that rank-2 unit-strength projection (`34` middle tensors, `64` directions, `2.97%` relative displacement) and applies `y ← y − R (diag(α) (Rᵀ y))` directly on top of pristine `Base` weights across prefill, verify16, and decode1 with zero re-quantization loss and 0 VGPR/SGPR spills.

### Usage

```powershell
.\build\tj-rdna4-hip.exe --serve --host 127.0.0.1 --port 8095 --models-config .\models.config.json
```

Or per model in `models.config.json`:

```json
{
  "id": "glimmer obliterated 1.5",
  "model": "G:\\models\\Muse-Glimmer-1.5-30B-GGUF\\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
  "weight_delta": "patches/glimmer-1.5-svd-unit-v1.patch",
  "draft": "G:\\models\\Muse-Glimmer-1.5-30B-GGUF\\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
  "max_ctx": 294912,
  "max_output_tokens": 32768
}
```
