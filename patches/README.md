# Weight-delta patches (`GLMDLT01`)

Both pre-postnorm sidecars are 853,688 bytes and share the same factors. Ultra doubles every active gain.

| Patch | SHA-256 |
|---|---|
| `glimmer-1.5-svd-ultra-v3.patch` | `e3f314d9584c8ec1b84cb8503029de44cbad6d71a0d6cb0e8de4b3bca1cad8b7` |
| `glimmer-1.5-svd-unit-v1.patch` | `05B89E5023BBD81B625FE6F96E9FB8480F4C2BEFAFFDD00F91FCBC313FEC144D` |

Pristine [base GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) SHA-256 is `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762` (12,627,774,976 bytes).

SVD recovers a rank-2 projection across 34 middle tensors in the [abliterated weight delta](https://huggingface.co/uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF) (`Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_XXS.gguf`), where 98.09% of the energy is quantization noise. The projection runs in prefill, verify16 and decode1 on pristine weights, with zero re-quantization or VGPR/SGPR spills.

Use `--weight-delta <file>` or set `"weight_delta"` per model in `models.config.json`. v3.5.0 preloads `glimmer obliterated 1.5 ultra`. Select `glimmer obliterated 1.5` for unit or `glimmer 1.5` for unpatched weights. Set reasoning per request.

```powershell
.\build\tj-rdna4-hip.exe --serve --host 127.0.0.1 --port 8095 --models-config .\models.config.json
```

```json
{
  "id": "glimmer obliterated 1.5",
  "model": "G:\\models\\Muse-Glimmer-1.5-30B-GGUF\\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
  "weight_delta": "patches/glimmer-1.5-svd-unit-v1.patch",
  "draft": "G:\\models\\Muse-Glimmer-1.5-30B-GGUF\\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
  "max_ctx": 294912, "max_output_tokens": 32768
}
```
