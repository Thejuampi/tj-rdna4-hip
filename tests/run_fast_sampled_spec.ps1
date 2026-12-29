param(
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'test_fast_sampled_spec.exe'
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  # No HIP headers, runtime, model, or device initialization.
  $flags = @('--target=x86_64-pc-windows-msvc', '-O3', '-march=native', '-std=c++20',
             '-DNDEBUG', '-Wall', '-Wextra', '-Werror', '-I', (Join-Path $root 'src'))
  & $compiler @flags (Join-Path $PSScriptRoot 'test_fast_sampled_spec.cpp') (Join-Path $root 'src\sampler.cpp') -o $exe
  if ($LASTEXITCODE) { throw 'CPU sampled verification test build failed' }
  & $exe
  if ($LASTEXITCODE) { throw 'CPU sampled verification tests failed' }

  # Use HIP type declarations for Engine's header, but link only CPU code.
  $replay = Join-Path $build 'replay_sampled_engine.exe'
  $flags = @('--target=x86_64-pc-windows-msvc', '-O2', '-std=c++20', '-Werror',
             '-fno-access-control', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN',
             '-D__HIP_PLATFORM_AMD__=1', '-I', (Join-Path $root 'src'), '-I', (Join-Path $Rocm 'include'))
  $sources = @('sampler', 'suffix_draft', 'tokenizer', 'gguf_reader', 'safetensors') |
    ForEach-Object { Join-Path $root "src\$_.cpp" }
  & $compiler @flags (Join-Path $PSScriptRoot 'replay_sampled_engine.cpp') @sources -o $replay
  if ($LASTEXITCODE) { throw 'CPU engine replay build failed' }
  & $replay
  if ($LASTEXITCODE) { throw 'CPU engine replay failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
