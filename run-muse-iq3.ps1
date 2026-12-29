& (Join-Path $PSScriptRoot "build\tj-rdna4-hip.exe") `
  --serve --host 127.0.0.1 --port 8095 `
  --models-config (Join-Path $PSScriptRoot "models.config.json") `
  --kv-cache-dir (Join-Path $PSScriptRoot "kv_cache") `
  --kv-cache-mib 8192
