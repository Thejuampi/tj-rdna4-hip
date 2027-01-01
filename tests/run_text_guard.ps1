# Offline text gate. No server, model weights or GPU access.
[CmdletBinding()]
param(
  [string]$OutDir = 'build\text-guard',
  [string]$Tokenizer = $env:MUSE_TOKENIZER,
  [string]$PiPackage = $env:PI_PACKAGE,
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [switch]$Formal
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$Tokenizer) {
  $config = Get-Content -LiteralPath "$root/models.config.json" -Raw | ConvertFrom-Json
  $Tokenizer = Join-Path (Split-Path -Parent $config.models[0].model) 'tokenizer.json'
}
if (!$PiPackage) { $PiPackage = Join-Path $env:APPDATA 'npm/node_modules/@earendil-works/pi-coding-agent' }
$saved = $env:PI_PACKAGE, $env:MUSE_TOKENIZER, $env:CXX
try {
  & python -IB "$PSScriptRoot/test_text_guard.py"
  if ($LASTEXITCODE) { throw 'GPU comparison negative controls failed' }
  $env:PI_PACKAGE = (Resolve-Path -LiteralPath $PiPackage).Path
  $env:MUSE_TOKENIZER = (Resolve-Path -LiteralPath $Tokenizer).Path
  if (!$env:CXX) { $env:CXX = Join-Path $Rocm 'lib/llvm/bin/clang++.exe' }
  & node --test "$PSScriptRoot/test_fast_compact.mjs"
  if ($LASTEXITCODE) { throw 'Pi text/compact regression' }
  $opts = @{ Rocm = $Rocm; OutDir = $OutDir }
  & "$PSScriptRoot/run_qa_protocol.ps1" @opts -Tokenizer $env:MUSE_TOKENIZER -CheckUltra
  # Prefix replay was already compiled and run by run_qa_protocol.
  & "$PSScriptRoot/run_batch_runtime.ps1" @opts -Cases batch_admission,batch_kv,batch_runtime
  & "$PSScriptRoot/run_batch_http.ps1" @opts
  & "$PSScriptRoot/run_fast_sampled_spec.ps1" @opts
  & "$PSScriptRoot/run_disk_kv_cache.ps1" @opts
  if ($Formal) {
    & pwsh -NoProfile -File "$PSScriptRoot/run_batch_tlc.ps1"
    if ($LASTEXITCODE) { throw 'Batch KV formal checks failed' }
    & pwsh -NoProfile -File "$PSScriptRoot/run_vision_tlc.ps1"
    if ($LASTEXITCODE) { throw 'Vision formal checks failed' }
  }
  Write-Host 'PASS offline text gate. GPU throughput and residency require a separate replay.'
} finally {
  $env:PI_PACKAGE, $env:MUSE_TOKENIZER, $env:CXX = $saved
}
