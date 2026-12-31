# Build only by default. -Run is reserved for an isolated GPU window.
param(
  [switch]$Run,
  [switch]$Bench,
  [switch]$SkipBuild,
  [ValidateRange(1,10000)][int]$Repeats = 20,
  [ValidateRange(0,290816)][int]$LongPosition = 0,
  [string]$Model,
  [string]$Draft,
  [string[]]$WeightDelta,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $dest
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$flags = @('--target=x86_64-pc-windows-msvc','-O3','-march=native','-std=c++20','-DNDEBUG',
  '-D__HIP_PLATFORM_AMD__=1','-DWIN32_LEAN_AND_MEAN','-DNOMINMAX','-fno-access-control',
  '-DRDNA4_HAS_VISION_SESSION=1','-DRDNA4_HAS_DRAFT=1',
  '-I',(Join-Path $root 'src'),'-I',(Join-Path $Rocm 'include'))
# check_batch2 includes engine.cpp and batch_gpu.inl for the frozen Phase 0 branch.
$files = @('common','gguf_reader','safetensors','weight_delta','npz_reader','tokenizer',
           'chat_template','sampler','suffix_draft','memory_admission') |
  ForEach-Object { Join-Path $root "src\$_.cpp" }
if (!$SkipBuild) {
  foreach ($name in 'check_batch2','bench_batch2') {
    $exe = Join-Path $dest "$name.exe"
    & $compiler @flags (Join-Path $PSScriptRoot "$name.cpp") @files (Join-Path $Rocm 'lib\amdhip64.lib') -ldxgi -ld3d11 -lpsapi -lws2_32 -o $exe
    if ($LASTEXITCODE) { throw "$name build failed" }
    Write-Output "Built $exe"
  }
}
if (!$Run) { return }
$entry = (Get-Content -Raw -LiteralPath (Join-Path $root 'models.config.json') | ConvertFrom-Json).models[0]
if (!$Model) { $Model = $entry.model }
if (!$Draft) { $Draft = $entry.draft }
if (!$WeightDelta) {
  $WeightDelta = @('glimmer-1.5-svd-unit-v1.patch','glimmer-1.5-thinkingless.patch') |
    ForEach-Object { Join-Path $root "patches\$_" }
}
$originalPath = $env:PATH
$originalPair = $env:TJ_DFLASH_PROPOSE_PAIR
$originalGroup = $env:TJ_DFLASH_GROUPED_INJECT
try {
  $env:PATH = (Join-Path $Rocm 'bin') + ';' + $env:PATH
  $env:TJ_DFLASH_PROPOSE_PAIR = '1'
  $env:TJ_DFLASH_GROUPED_INJECT = '5'
  foreach ($patch in (@('') + $WeightDelta)) {
    foreach ($graphs in $false,$true) {
      $options = @($Model,$Draft,(Join-Path $dest 'rdna4_kernels.hsaco'),'--long',$LongPosition)
      if ($patch) { $options += @('--weight-delta',$patch) }
      if (!$graphs) { $options += '--no-graphs' }
      & (Join-Path $dest 'check_batch2.exe') @options
      if ($LASTEXITCODE) { throw "Parity failed graphs=$graphs delta=$patch" }
      if ($Bench -and $Draft -ne '-') {
        & (Join-Path $dest 'bench_batch2.exe') @options --repeats $Repeats
        if ($LASTEXITCODE) { throw "Benchmark failed graphs=$graphs delta=$patch" }
      }
    }
  }
} finally {
  $env:PATH = $originalPath
  $env:TJ_DFLASH_PROPOSE_PAIR = $originalPair
  $env:TJ_DFLASH_GROUPED_INJECT = $originalGroup
}
