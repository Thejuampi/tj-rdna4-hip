# Reglas estrictas de tj-rdna-hip (RDNA4 / gfx1201 / Windows WDDM)

Estas reglas aplican a **toda** sesión y agente (incluyendo Codex CLI / Astra). Si un cambio viola una sola regla, se rechaza.

## 1. Zero hardcoding de modelos y proyectores
- Prohibido filtrar, validar o ramificar por strings de modelo o proyector (`"muse-glimmer-1.5"`, etc.) en `src/`.
- Toda compatibilidad visual se valida por **estructura y configuración**: `output_width == H`, `required_caps == 0`, `actual_device == config.device`, plan de memoria acorde al dispositivo y `media_marker` coincidente con `projector.media_marker` (default `"<__media__>"`).
- Cualquier alias de compatibilidad upstream queda confinado a `vision/overlay.py` junto al despacho genérico (`clip_projector_type_from_string`).

## 2. Calidad, precisión y gates innegociables
- Nunca sacrificar precisión, calidad ni criterios de verificación por velocidad (`tok/s`).
- Mantener paridad `< 0.001` vs `ggml-base.dll` (13/13 tipos), `5/5` `--quality-gate` y **0 VGPR/SGPR spills** en el HSACO (`audit_hsaco`).
- Prohibido relajar umbrales, tolerancias o aserciones en tests/scripts de verificación para hacer pasar un cambio.

## 3. WDDM VRAM residency (`NON_LOCAL < 0.1 GiB`) y cero hacks globales ocultos
- Alocar primero los tensores grandes (`output.weight` / `g_head` **nunca** se descarga ni re-aloca) y liberar `d_tmp` inmediatamente.
- Toda ruta de `restore_after_vision()` o alocación tardía debe sincronizar y verificar `vram_nonlocal_usage <= kMaxNonLocalVramBytes` antes de entrar a decode.
- Prohibido mutar variables de entorno globales (p. ej. `GPU_RESOURCE_CACHE_SIZE`) fuera del modo que realmente las necesita o sobreescribir silenciosamente un override explícito del usuario.
- Prohibido parchear flags de precisión (p. ej. `GGML_VK_DISABLE_F16`) de forma oculta; toda política de precisión debe exponerse por configuración (`projector.vulkan_fp16`) con default seguro documentado (`false` -> FP32 en `gfx1201`).

## 4. Paridad de texto puro y contrato HTTP
- Sin imágenes, el camino de texto puro, los kernels existentes, los IDs de modelo y el contrato HTTP deben permanecer idénticos.
- `ModelSession::has_projector()` reporta solo proyectores residentes (`eager`); los modelos `on_demand` conservan 2-slot batching y hot-swap en texto puro.
- Errores de validación de cliente (JSON, base64, MIME/magic header, límites de tamaño/cantidad) deben devolver **HTTP 4xx** **antes** de abrir SSE `200 OK`, encolar o descargar pesos — incluso cuando el cliente envíe `"vision_progress": true`.

## 5. Compilador AMD LLVM (`gfx1201`)
- Kernels siempre con `-O3`. Prohibido `-mcumode`, `-misched=*` u occupancy forzado (introducen VGPR spills).
- Host C++20 con `-O3 -march=native`.

## 6. Verificación formal y suites obligatorias
- **KV prefix reuse, `RingWrites`, DFlash shed/reload, `archive_prefix`, rewind u offload visual:** correr TLC (`tests/run_batch_tlc.ps1` y/o `tests/run_vision_tlc.ps1`) validando *safety* y *disponibilidad de especulación*.
- **Serving / HTTP / chat:** correr `tests/run_qa_protocol.ps1` (`-Wall -Wextra -Werror`) y, en gate de release, `tests/test_pi_shape.py` (`top_k=0, top_p=0.95`, multi-turno).
- **Visión (`src/vision_session.*`, `vision/*`, `src/model_registry.*`):** correr `vision/test_cpu.py` y `tests/run_on_demand_vision.ps1`.
- **Experimentos de rendimiento:** leer y actualizar `EXPERIMENTS.md` antes y después de probar o descartar cambios.

## 7. Higiene y límites operativos
- No dejar git worktrees temporales ni gigabytes en `G:\dev\tmp`.
- Mantener alineado `models.config.json` con configuraciones locales de clientes (p. ej. `maxTokens` en Pi `models.json`).
- Nunca matar ni reiniciar servidores activos, sobrescribir binarios en uso ni ejecutar `git push` sin autorización explícita del usuario.

## 8. UI: layout estable (regla permanente)
- Prohibido que el layout cambie al pasar el mouse (hover): ningún nodo condicional de hover puede insertarse o retirarse del layout. Reservar siempre espacio fijo (slot de altura constante) o usar overlays que no ocupan layout.
- Toda UI nueva debe verificar que las rects de los controles vecinos no cambian entre hover y no-hover.
