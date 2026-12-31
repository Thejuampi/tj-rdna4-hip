param(
  [string]$Model,
  [string]$ReferenceRoot,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
if (!$Model) {
  $Model = (Get-Content -Raw -LiteralPath (Join-Path $root 'models.config.json') | ConvertFrom-Json).models[0].model
}
$patch = Join-Path $root 'patches\glimmer-1.5-svd-unit-v1.patch'
function Invoke-DispatchReplay([string]$source, [string]$name, [string[]]$extra) {
  $src = Join-Path $source 'src'
  $exe = Join-Path $dest "$name.exe"
  # Compile the real private dispatch bodies. Deliberately link no HIP runtime.
  $flags = @('--target=x86_64-pc-windows-msvc', '-O2', '-std=c++20', '-Werror',
             '-fno-access-control', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN',
             '-D__HIP_PLATFORM_AMD__=1', '-I', $src, '-I', (Join-Path $Rocm 'include'))
  $inputs = @('gguf_reader.cpp','safetensors.cpp','weight_delta.cpp') | ForEach-Object { Join-Path $src $_ }
  if ($extra -notcontains '-DREPLAY_V090') {
    $inputs += @('model_registry.cpp','sampler.cpp','chat_template.cpp') | ForEach-Object { Join-Path $src $_ }
  }
  $unit = if ($name -eq 'replay_batch2') { 'replay_batch2.cpp' } else { 'replay_dispatch.cpp' }
  & $compiler @flags @extra (Join-Path $PSScriptRoot $unit) @inputs -o $exe
  if ($LASTEXITCODE) { throw "$name build failed" }
  & $exe $Model $patch $root
  if ($LASTEXITCODE) { throw "$name failed" }
}
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $dest 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  if ($ReferenceRoot) {
    Invoke-DispatchReplay (Resolve-Path -LiteralPath $ReferenceRoot).Path 'replay_v090' @('-DREPLAY_V090')
  }
  Invoke-DispatchReplay $root 'replay_dispatch' @()
  Invoke-DispatchReplay $root 'replay_batch2' @()
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
