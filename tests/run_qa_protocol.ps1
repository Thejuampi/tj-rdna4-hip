param(
  [string]$Tokenizer,
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [string]$OutDir = 'build',
  [switch]$CheckUltra
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
if (!$Tokenizer) {
  $config = Get-Content -LiteralPath (Join-Path $root 'models.config.json') -Raw | ConvertFrom-Json
  $Tokenizer = Join-Path (Split-Path -Parent $config.models[0].model) 'tokenizer.json'
}
$Tokenizer = (Resolve-Path -LiteralPath $Tokenizer).Path
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'test_qa_protocol.exe'
$files = @('tests\test_qa_protocol.cpp', 'tests\test_server_hardening.cpp', 'src\server.cpp', 'src\chat_turn.cpp', 'src\batch_scheduler.cpp', 'src\chat_template.cpp',
           'src\sampler.cpp', 'src\tokenizer.cpp') | ForEach-Object { Join-Path $root $_ }
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  $flags = @('--target=x86_64-pc-windows-msvc', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
             '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-I', (Join-Path $root 'src'))
  $configTest = Join-Path $build 'test_config.exe'
  $configFiles = @('tests\test_config.cpp', 'src\model_registry.cpp', 'src\sampler.cpp',
                   'src\chat_template.cpp') | ForEach-Object { Join-Path $root $_ }
  # common.h supplies context limits. Only SDK headers are needed, no HIP library.
  & $compiler @flags -D__HIP_PLATFORM_AMD__=1 -isystem (Join-Path $Rocm 'include') @configFiles -o $configTest
  if ($LASTEXITCODE) { throw 'CPU config test build failed' }
  if ($CheckUltra) { & $configTest (Join-Path $root 'models.config.json') }
  else { & $configTest }
  if ($LASTEXITCODE) { throw 'CPU config tests failed' }

  & $compiler @flags @files -lws2_32 -o $exe
  if ($LASTEXITCODE) { throw 'CPU protocol test build failed' }
  & $exe $Tokenizer
  if ($LASTEXITCODE) { throw 'CPU protocol tests failed' }

  # Exercise Engine::generate itself. Device calls are stubbed in this test
  # translation unit. Link no HIP library, as in the dispatch replay.
  $prefix = Join-Path $build 'test_prefix_replay.exe'
  $inputs = @('tests\test_prefix_replay.cpp', 'src\gguf_reader.cpp', 'src\safetensors.cpp',
              'src\sampler.cpp', 'src\suffix_draft.cpp', 'src\tokenizer.cpp') | ForEach-Object { Join-Path $root $_ }
  $replayFlags = $flags | Where-Object { $_ -notin '-Wall','-Wextra' }
  & $compiler @replayFlags -fno-access-control -D__HIP_PLATFORM_AMD__=1 -I (Join-Path $Rocm 'include') @inputs -o $prefix
  if ($LASTEXITCODE) { throw 'CPU prefix replay build failed' }
  & $prefix
  if ($LASTEXITCODE) { throw 'CPU prefix replay failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
