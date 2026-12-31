# Compile only by default. During the offline GPU window, use -Run -Abba
# for 0/10/10/0 or -Run -Group 5 for the two five-matrix launches.
param(
  [switch]$Run,
  [switch]$Abba,
  [ValidateSet(0,5,10)][int]$Group = 10,
  [ValidateRange(1,10000)][int]$Repeats = 20,
  [switch]$NoGraphs,
  [string]$Model,
  [string]$Draft,
  [string]$WeightDelta,
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $dest
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$exe = Join-Path $dest 'bench_draft_pipeline.exe'
$flags = @('--target=x86_64-pc-windows-msvc', '-O3', '-march=native', '-std=c++20', '-DNDEBUG',
           '-D__HIP_PLATFORM_AMD__=1', '-DWIN32_LEAN_AND_MEAN', '-DNOMINMAX',
           '-DRDNA4_HAS_VISION_SESSION=1', '-DRDNA4_HAS_DRAFT=1', '-fno-access-control',
           '-I', (Join-Path $root 'src'), '-I', (Join-Path $Rocm 'include'))
$files = @('common','engine','gguf_reader','safetensors','weight_delta','npz_reader','tokenizer',
           'chat_template','sampler','suffix_draft','memory_admission') |
  ForEach-Object { Join-Path $root "src\$_.cpp" }
& $compiler @flags (Join-Path $PSScriptRoot 'bench_draft_pipeline.cpp') @files (Join-Path $Rocm 'lib\amdhip64.lib') -ldxgi -ld3d11 -lpsapi -lws2_32 -o $exe
if ($LASTEXITCODE) { throw 'Draft pipeline benchmark build failed' }
Write-Output "Built $exe"
if (!$Run) { return }

if (!$Model -or !$Draft) {
  $entry = (Get-Content -Raw -LiteralPath (Join-Path $root 'models.config.json') | ConvertFrom-Json).models[0]
  if (!$Model) { $Model = $entry.model }
  if (!$Draft) { $Draft = $entry.draft }
}
$options = @($Model, $Draft, (Join-Path $dest 'rdna4_kernels.hsaco'), $Repeats)
if ($NoGraphs) { $options += '--no-graphs' }
if ($WeightDelta) { $options += @('--weight-delta', $WeightDelta) }
$previous = $env:TJ_DFLASH_GROUPED_INJECT
$oldPath = $env:PATH
try {
  $env:PATH = (Join-Path $Rocm 'bin') + ';' + $oldPath
  $order = if ($Abba) { 0,$Group,$Group,0 } else { $Group }
  foreach ($size in $order) {
    $env:TJ_DFLASH_GROUPED_INJECT = "$size"
    & $exe @options
    if ($LASTEXITCODE) { throw "Draft benchmark failed for group $size" }
  }
} finally {
  $env:TJ_DFLASH_GROUPED_INJECT = $previous
  $env:PATH = $oldPath
}
