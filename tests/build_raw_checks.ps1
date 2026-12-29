param(
  [switch]$ChatSwitch,
  [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $SourceRoot).Path
$dest = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $dest
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$flags = @(
  '--target=x86_64-pc-windows-msvc', '-O3', '-march=native', '-std=c++20', '-DNDEBUG',
  '-D__HIP_PLATFORM_AMD__=1', '-DWIN32_LEAN_AND_MEAN', '-DNOMINMAX',
  '-I', (Join-Path $root 'src'), '-I', (Join-Path $Rocm 'include')
)
$library = Join-Path $Rocm 'lib\amdhip64.lib'
if (!$ChatSwitch) {
  & $compiler @flags (Join-Path $PSScriptRoot 'check_ggml.cpp') (Join-Path $root 'src\gguf_reader.cpp') $library -o (Join-Path $dest 'check_ggml.exe')
  if ($LASTEXITCODE) { throw 'GGML checker build failed' }
}

# Match the engine's loader configuration. The vision build includes weights.cpp
# and draft.cpp inside engine.cpp. Older snapshots build them individually.
$sources = @('common', 'engine', 'gguf_reader', 'safetensors', 'weight_delta',
             'npz_reader', 'tokenizer', 'chat_template', 'sampler')
if (Test-Path -LiteralPath (Join-Path $root 'src\suffix_draft.cpp')) {
  $sources += 'suffix_draft'
}
if (Test-Path -LiteralPath (Join-Path $root 'src\vision_session.cpp')) {
  $flags += @('-DRDNA4_HAS_VISION_SESSION=1','-DRDNA4_HAS_DRAFT=1')
  $sources += 'memory_admission'
} else {
  $sources += @('weights', 'draft')
}
$files = $sources | ForEach-Object { Join-Path $root "src\$_.cpp" }
$check = if ($ChatSwitch) { 'check_chat_switch' } else { 'check_decode' }
& $compiler @flags (Join-Path $PSScriptRoot "$check.cpp") @files $library -ldxgi -ld3d11 -lpsapi -lws2_32 -o (Join-Path $dest "$check.exe")
if ($LASTEXITCODE) { throw "$check build failed" }
Write-Output "Built $check in $dest"
