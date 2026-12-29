param(
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [switch]$Portable,
  [switch]$Timing
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root $OutDir
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$savedTemp, $savedTmp = $env:TEMP, $env:TMP
try {
  $env:TEMP = $env:TMP = Join-Path $build 'temp'
  $null = New-Item -ItemType Directory -Force -Path $env:TEMP
  $tempRoot = (Resolve-Path -LiteralPath $env:TEMP).Path
  $scratch = Join-Path $tempRoot ('disk-kv-' + [guid]::NewGuid().ToString('N'))
  $flags = @('--target=x86_64-pc-windows-msvc', '-std=c++20', '-O3', '-Wall', '-Wextra', '-Werror',
             '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', '-I', (Join-Path $root 'src'))
  if (!$Portable) { $flags += '-march=native' }
  $exe = Join-Path $build 'test_disk_kv_cache.exe'
  & $compiler @flags (Join-Path $PSScriptRoot 'test_disk_kv_cache.cpp') (Join-Path $root 'src\disk_kv_cache.cpp') -o $exe
  if ($LASTEXITCODE) { throw 'Disk KV CPU build failed' }
  $timingArgs = @()
  if ($Timing) {
    $model = (Get-Content -Raw -LiteralPath (Join-Path $root 'models.config.json') | ConvertFrom-Json).models[0]
    $timingArgs = @($model.model, $model.draft)
  }
  & $exe $scratch $root @timingArgs
  if ($LASTEXITCODE) { throw 'Disk KV CPU tests failed' }
} finally {
  $env:TEMP, $env:TMP = $savedTemp, $savedTmp
  if ($scratch -and (Test-Path -LiteralPath $scratch)) {
    $created = (Resolve-Path -LiteralPath $scratch).Path
    if ((Split-Path -Parent $created) -eq $tempRoot -and (Split-Path -Leaf $created) -match '^disk-kv-[0-9a-f]{32}$') {
      Remove-Item -LiteralPath $created -Recurse -Force
    }
  }
}
