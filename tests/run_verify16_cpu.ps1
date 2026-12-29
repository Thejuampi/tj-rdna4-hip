param(
  [string]$Model = '',
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$Model) { $Model = (Get-Content (Join-Path $root models.config.json) -Raw | ConvertFrom-Json).models[0].model }
$out = (New-Item -Force -ItemType Directory (Join-Path $root "$OutDir\verify16_cpu")).FullName
$env:TMP = $env:TEMP = $out
$kernels = Join-Path $root 'src\kernels'
# Compile the actual raw emitters and lane-major repacker/reader as host C++.
# Skip all GPU entry points. Only the identity register pin in raw16 is removed.
$hip = Get-Content -LiteralPath (Join-Path $kernels 'ggml_kernels.hip') -Raw
function Get-HostSection([string]$StartText, [string]$StopText) {
  $i = $hip.IndexOf($StartText, [StringComparison]::Ordinal)
  if ($i -lt 0) { throw "Missing $StartText" }
  $j = $hip.IndexOf($StopText, $i, [StringComparison]::Ordinal)
  if ($j -le $i) { throw "Missing $StopText" }
  return $hip.Substring($i, $j - $i)
}
$raw = Get-HostSection '#include "ggml_tables.h"' '// 1. Decode1 GEMV'
$lanes = Get-HostSection '// Lane-major formats use' '// Decode shares only the IQ table.'
$lanes = $lanes.Replace('asm("" : "+v"(off));', '')
Set-Content -LiteralPath (Join-Path $out 'r16.inc') -Value ($raw + $lanes + '} // namespace ggml_hip')
$hip = Get-Content -LiteralPath (Join-Path $kernels 'longctx_attn.hip') -Raw
$attn = Get-HostSection 'namespace lc {' 'template<bool IsQ8, bool Verify'
Set-Content -LiteralPath (Join-Path $out 'attention.inc') -Value ($attn + '} // namespace lc')
$hip = Get-Content -LiteralPath (Join-Path $kernels 'raw_decode.hip') -Raw
$pick = Get-HostSection 'namespace raw_pick {' 'template<bool Final>'
$passes = Get-HostSection '// The graph launches ceil(n/1024)' '#include "../sample_topk.h"'
Set-Content -LiteralPath (Join-Path $out 'pick.inc') -Value ($pick + '} // namespace raw_pick' + "`n" + $passes)
$cc = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
$flags = @('--target=x86_64-pc-windows-msvc','-O3','-march=native','-std=c++20','-ffp-contract=off',
           '-Wall','-Wextra','-Werror','-DNOMINMAX','-I',$kernels,'-I',(Join-Path $root 'src'),'-I',$out)
$exe = Join-Path $out 'verify16_cpu.exe'
& $cc @flags (Join-Path $PSScriptRoot 'verify16_cpu.cpp') (Join-Path $root 'src\gguf_reader.cpp') -o $exe
if ($LASTEXITCODE) { throw 'CPU checker build failed' }
& $exe $Model
if ($LASTEXITCODE) { throw "CPU verification failed with exit code $LASTEXITCODE" }
