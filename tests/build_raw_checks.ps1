param(
  [switch]$ChatSwitch,
  [switch]$SampleTree,
  [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
  [string]$OutDir = 'build',
  [string]$Rocm = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python315\Lib\site-packages\_rocm_sdk_core'),
  [switch]$AuditIsa
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $SourceRoot).Path
$dest = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $dest
$compiler = Join-Path $Rocm 'lib\llvm\bin\clang++.exe'
if ($env:RDNA4_HOST_CXX) { $compiler = $env:RDNA4_HOST_CXX }
$flags = @(
  '--target=x86_64-pc-windows-msvc', '-O3', '-march=native', '-std=c++20', '-DNDEBUG',
  '-D__HIP_PLATFORM_AMD__=1', '-DWIN32_LEAN_AND_MEAN', '-DNOMINMAX',
  '-I', (Join-Path $root 'src'), '-I', (Join-Path $Rocm 'include')
)
$library = Join-Path $Rocm 'lib\amdhip64.lib'
if ((!$ChatSwitch -and !$SampleTree) -or $AuditIsa) {
  # Standalone host tool. No HIP imports and no device initialization.
  $audit = Join-Path $dest 'audit_hsaco.exe'
  $timer = [Diagnostics.Stopwatch]::StartNew()
  & $compiler --target=x86_64-pc-windows-msvc -O3 -march=native -std=c++20 -Wall -Wextra -Werror (Join-Path $PSScriptRoot 'audit_hsaco.cpp') -o $audit
  if ($LASTEXITCODE) { throw 'HSACO auditor build failed' }
  Write-Output ("Built audit_hsaco in {0:N3}s" -f $timer.Elapsed.TotalSeconds)
  $main = Join-Path $dest 'rdna4_kernels.hsaco'
  $delta = Join-Path $dest 'weight_delta.hsaco'
  $options = @()
  if ($AuditIsa) {
    $llvm = Join-Path $Rocm 'lib\llvm\bin'
    foreach ($name in 'rdna4_kernels','weight_delta') {
      $module = Join-Path $dest "$name.hsaco"
      $elf = Join-Path $dest "$name.elf"
      $isa = Join-Path $dest "$name.isa"
      & (Join-Path $llvm 'clang-offload-bundler.exe') -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx1201 "-input=$module" "-output=$elf"
      if ($LASTEXITCODE) { throw "gfx1201 extraction failed for $name" }
      & (Join-Path $llvm 'llvm-objdump.exe') -d --no-show-raw-insn $elf > $isa
      if ($LASTEXITCODE) { throw "gfx1201 disassembly failed for $name" }
      $flag = if ($name -eq 'weight_delta') { '--delta-isa' } else { '--isa' }
      $options += @($flag, $isa)
    }
  }
  if ($AuditIsa -or (Test-Path -LiteralPath $main) -or (Test-Path -LiteralPath $delta)) {
    & $audit @options $main $delta
    if ($LASTEXITCODE) { throw 'HSACO audit failed' }
  }
}
if (!$ChatSwitch -and !$SampleTree) {
  & $compiler @flags (Join-Path $PSScriptRoot 'check_ggml.cpp') (Join-Path $root 'src\gguf_reader.cpp') $library -o (Join-Path $dest 'check_ggml.exe')
  if ($LASTEXITCODE) { throw 'GGML checker build failed' }
}

# Match the engine's loader configuration. The vision build includes weights.cpp
# and draft.cpp inside engine.cpp. Older snapshots build them individually.
$sources = @('common', 'engine', 'gguf_reader', 'safetensors', 'weight_delta',
             'npz_reader', 'tokenizer', 'chat_template', 'sampler')
if (Test-Path -LiteralPath (Join-Path $root 'src\suffix_draft.cpp')) {
  $sources += 'suffix_draft'
}
if (Test-Path -LiteralPath (Join-Path $root 'src\vision_session.cpp')) {
  $flags += @('-DRDNA4_HAS_VISION_SESSION=1','-DRDNA4_HAS_DRAFT=1')
  $sources += 'memory_admission'
} else {
  $sources += @('weights', 'draft')
}
$files = $sources | ForEach-Object { Join-Path $root "src\$_.cpp" }
if ($SampleTree) { $flags += '-fno-access-control' }
$check = if ($SampleTree) { 'check_sample_tree' } elseif ($ChatSwitch) { 'check_chat_switch' } else { 'check_decode' }
& $compiler @flags (Join-Path $PSScriptRoot "$check.cpp") @files $library -ldxgi -ld3d11 -lpsapi -lws2_32 -o (Join-Path $dest "$check.exe")
if ($LASTEXITCODE) { throw "$check build failed" }
Write-Output "Built $check in $dest"
