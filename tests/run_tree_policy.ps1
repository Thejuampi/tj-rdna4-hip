# CPU only. Set RDNA4_TREE_TRACE to a private, fresh file during a reject
# generation, then pass that file here with -Trace. It contains prompt IDs.
param(
  [string]$Trace,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'replay_tree_policy.exe'
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  $flags = @('--target=x86_64-pc-windows-msvc', '-O3', '-march=native', '-std=c++20',
             '-DNDEBUG', '-Wall', '-Wextra', '-Werror', '-I', (Join-Path $root 'src'))
  & $compiler @flags (Join-Path $PSScriptRoot 'replay_tree_policy.cpp') (Join-Path $root 'src\suffix_draft.cpp') (Join-Path $root 'src\tokenizer.cpp') -o $exe
  if ($LASTEXITCODE) { throw 'Tree policy CPU build failed' }
  if ($Trace) { & $exe (Resolve-Path -LiteralPath $Trace).Path } else { & $exe }
  if ($LASTEXITCODE) { throw 'Tree policy CPU replay failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
