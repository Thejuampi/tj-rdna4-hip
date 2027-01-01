# Exercises the deployed CPU DLL and tokenizer, without loading the decoder or using HIP.
param(
  [Parameter(Mandatory)][string]$Projector,
  [Parameter(Mandatory)][string]$Image,
  [string]$Tokenizer,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
if (!$Tokenizer) { $Tokenizer = Join-Path (Split-Path -Parent $Projector) 'tokenizer.json' }
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'test_on_demand_vision.exe'
$files = @('tests/test_on_demand_vision.cpp','src/vision_session.cpp','src/tokenizer.cpp','src/chat_template.cpp') |
  ForEach-Object { Join-Path $root $_ }
& $compiler --target=x86_64-pc-windows-msvc -std=c++20 -O2 -DNOMINMAX -DWIN32_LEAN_AND_MEAN -I "$root/src" @files -o $exe
if ($LASTEXITCODE) { throw 'CPU vision test build failed' }
& $exe (Resolve-Path -LiteralPath $Tokenizer).Path (Resolve-Path -LiteralPath $Projector).Path (Resolve-Path -LiteralPath $Image).Path
if ($LASTEXITCODE) { throw 'CPU vision regression' }
