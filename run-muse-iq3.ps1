& (Join-Path $PSScriptRoot "build\tj-rdna4-hip.exe") `
  --serve --host 127.0.0.1 --port 8095 `
  --model G:\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft G:\models\Muse-Glimmer-1.5-30B-GGUF\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --max-ctx 294912
