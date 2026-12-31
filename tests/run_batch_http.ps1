param(
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [string]$OutDir = 'build'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $build
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'test_batch_http.exe'
$files = @('tests\test_batch_scheduler.cpp','tests\test_batch_http.cpp','src\server.cpp',
           'src\batch_scheduler.cpp','src\chat_turn.cpp','src\model_registry.cpp',
           'src\chat_template.cpp','src\sampler.cpp','src\tokenizer.cpp') |
         ForEach-Object { Join-Path $root $_ }
# common.h needs SDK declarations. This executable has no HIP runtime or engine.
$flags = @('--target=x86_64-pc-windows-msvc','-std=c++20','-O0','-Wall','-Wextra','-Werror',
           '-D__HIP_PLATFORM_AMD__=1','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',
           '-I',(Join-Path $root 'src'),'-isystem',(Join-Path $Rocm 'include'))
& $compiler @flags @files -lws2_32 -o $exe
if ($LASTEXITCODE) { throw 'CPU batch HTTP build failed' }
& $exe
if ($LASTEXITCODE) { throw 'CPU batch HTTP tests failed' }
