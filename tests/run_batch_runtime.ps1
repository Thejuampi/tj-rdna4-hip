param(
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [string[]]$Cases = @('batch_admission','batch_kv','batch_runtime','prefix_replay')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'batch-temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  # HIP declarations only. Link no HIP library and run no model or GPU tools.
  $flags = @('--target=x86_64-pc-windows-msvc','-O2','-std=c++20','-Werror',
             '-fno-access-control','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN',
             '-D__HIP_PLATFORM_AMD__=1','-I',(Join-Path $root 'src'),'-I',(Join-Path $Rocm 'include'))
  $objects = foreach ($unit in 'gguf_reader','safetensors','sampler','suffix_draft','tokenizer') {
    $obj = Join-Path $env:TEMP "$unit.obj"
    & $compiler @flags -c (Join-Path $root "src/$unit.cpp") -o $obj
    if ($LASTEXITCODE) { throw "$unit compilation failed" }
    $obj
  }
  foreach ($case in $Cases) {
    $exe = Join-Path $build "test_$case.exe"
    $sources = @((Join-Path $PSScriptRoot "test_$case.cpp"))
    if ($case -eq 'batch_admission') { $sources += Join-Path $root 'src/memory_admission.cpp' }
    & $compiler @flags @sources @objects -o $exe
    if ($LASTEXITCODE) { throw "CPU $case build failed" }
    & $exe
    if ($LASTEXITCODE) { throw "CPU $case failed ($LASTEXITCODE)" }
  }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
}
