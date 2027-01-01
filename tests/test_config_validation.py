#!/usr/bin/env python3
"""Black-box tests for native JSON validation; no GPU or model files required."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe: Path, config: dict, *args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix="tj-rdna4-config-") as temp:
        path = Path(temp) / "models.config.json"
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return subprocess.run(
            [str(exe), "--validate-config", "--models-config", str(path), *args],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test_config_validation.py PATH_TO_ENGINE_EXE", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1]).resolve()
    if not exe.is_file():
        print(f"engine executable not found: {exe}", file=sys.stderr)
        return 2

    base = {
        "server": {"enabled": True, "host": "127.0.0.1", "port": 18095, "lazy_load": True, "max_slots": 1},
        "kv_cache": {"enabled": True, "directory": "kv-cache", "max_mib": 30720, "context_cache_mib": 2304},
        "sampling": {"temperature": 0.6, "top_p": 0.8, "top_k": 20, "reasoning_effort": "medium", "spec_sample": "wmma"},
        "default_model": "test-model",
        "models": [{"id": "test-model", "model": "model.gguf", "tokenizer": "tokenizer.json", "draft": "draft.gguf", "max_ctx": 32768, "initial_kv_tokens": 8192, "fp32_scales": True, "use_spec": True, "use_graphs": True, "sampling_defaults": {"temperature": 0.7}}],
    }

    valid = run(exe, base)
    assert valid.returncode == 0, valid.stdout + valid.stderr
    assert "[CONFIG] valid" in valid.stdout, valid.stdout
    assert "server.enabled=true" in valid.stdout, valid.stdout
    assert "initial_kv_tokens=8192" in valid.stdout, valid.stdout
    assert "fp32_scales=true" in valid.stdout, valid.stdout

    overridden = run(exe, base, "--no-lazy-load", "--init-kv", "4096", "--no-fp32-scales")
    assert overridden.returncode == 0, overridden.stdout + overridden.stderr
    assert "lazy_load=false" in overridden.stdout, overridden.stdout
    assert "initial_kv_tokens=4096" in overridden.stdout, overridden.stdout
    assert "fp32_scales=false" in overridden.stdout, overridden.stdout

    bad_model = json.loads(json.dumps(base))
    bad_model["models"][0]["init_kv_tokenz"] = 4096
    result = run(exe, bad_model)
    assert result.returncode != 0 and "unknown model field" in result.stderr, result.stdout + result.stderr

    bad_sampling = json.loads(json.dumps(base))
    bad_sampling["models"][0]["sampling_defaults"]["temperatur"] = 0.5
    result = run(exe, bad_sampling)
    assert result.returncode != 0 and "unknown sampling_defaults field" in result.stderr, result.stdout + result.stderr

    bad_range = json.loads(json.dumps(base))
    bad_range["models"][0]["initial_kv_tokens"] = 65536
    result = run(exe, bad_range)
    assert result.returncode != 0 and "initial_kv_tokens" in result.stderr, result.stdout + result.stderr

    bad_cli_range = run(exe, base, "--init-kv", "65536")
    assert bad_cli_range.returncode != 0 and "initial_kv_tokens" in bad_cli_range.stderr, bad_cli_range.stdout + bad_cli_range.stderr

    small = json.loads(json.dumps(base))
    small["models"][0]["max_ctx"] = 4096
    del small["models"][0]["initial_kv_tokens"]
    result = run(exe, small)
    assert result.returncode == 0 and "initial_kv_tokens=4096" in result.stdout, result.stdout + result.stderr

    result = run(exe, base, "--serve")
    assert result.returncode == 0 and "server.enabled=true" in result.stdout, result.stdout + result.stderr
    no_server = json.loads(json.dumps(base))
    no_server["server"]["enabled"] = False
    result = run(exe, no_server, "--serve")
    assert result.returncode == 0 and "server.enabled=true" in result.stdout, result.stdout + result.stderr

    import shutil
    with tempfile.TemporaryDirectory(prefix="tj-rdna4-no-config-") as temp:
        sandbox_exe = Path(temp) / exe.name
        shutil.copyfile(exe, sandbox_exe)
        result = subprocess.run([str(sandbox_exe), "--validate-config"], capture_output=True, text=True, timeout=30)
        assert result.returncode != 0 and "requires --models-config" in result.stderr, result.stdout + result.stderr
    print("PASS: valid config, CLI precedence, strict model/sampling keys, and KV bounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
