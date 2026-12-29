param(
  [switch]$NeedlesOnly,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $dest 'test_prefill_wmma_attn.exe'
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $dest 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  # Host AVX2/FMA only. The shader build and its flags are independent.
  & $compiler --target=x86_64-pc-windows-msvc -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror (Join-Path $PSScriptRoot 'test_prefill_wmma_attn.cpp') -o $exe
  if ($LASTEXITCODE) { throw 'CPU prefill test build failed' }
  $options = @()
  $log = 'prefill_cpu.log'
  if ($NeedlesOnly) { $options += '--needles-only'; $log = 'prefill_needles.log' }
  & $exe @options | Tee-Object -FilePath (Join-Path $dest $log)
  if ($LASTEXITCODE) { throw 'CPU prefill test failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
