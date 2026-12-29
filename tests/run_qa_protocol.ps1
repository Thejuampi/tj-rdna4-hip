param(
  [string]$Tokenizer,
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build'
if (!$Tokenizer) {
  $config = Get-Content -LiteralPath (Join-Path $root 'models.config.json') -Raw | ConvertFrom-Json
  $Tokenizer = Join-Path (Split-Path -Parent $config.models[0].model) 'tokenizer.json'
}
$Tokenizer = (Resolve-Path -LiteralPath $Tokenizer).Path
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $build 'test_qa_protocol.exe'
$files = @('tests\test_qa_protocol.cpp', 'src\server.cpp', 'src\chat_template.cpp',
           'src\sampler.cpp', 'src\tokenizer.cpp') | ForEach-Object { Join-Path $root $_ }
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  $flags = @('--target=x86_64-pc-windows-msvc', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
             '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-I', (Join-Path $root 'src'))
  & $compiler @flags @files -lws2_32 -o $exe
  if ($LASTEXITCODE) { throw 'CPU protocol test build failed' }
  & $exe $Tokenizer
  if ($LASTEXITCODE) { throw 'CPU protocol tests failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
