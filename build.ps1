param(
  [switch]$KernelsOnly,
  [switch]$HostOnly,
  [switch]$CoreOnly,
  [string]$OutDir = "build"
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$pythonRocm = @(
  "$env:LOCALAPPDATA\Programs\Python",
  "$env:APPDATA\Python"
)
$rocm = $null
if ($env:ROCM_PATH) { $rocm = $env:ROCM_PATH }
elseif ($env:HIP_PATH) { $rocm = $env:HIP_PATH }
else {
  foreach ($pythonRoot in $pythonRocm) {
    if (-not (Test-Path -LiteralPath $pythonRoot)) { continue }
    $sdk = Get-ChildItem -LiteralPath $pythonRoot -Directory -ErrorAction SilentlyContinue | ForEach-Object {
      Join-Path $_.FullName 'Lib\site-packages\_rocm_sdk_core'
    } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($sdk) { $rocm = $sdk; break }
  }
  if (-not $rocm) {
    $rocm = 'C:\Program Files\AMD\ROCm'
  }
}
$hipcc = Join-Path $rocm 'bin\hipcc.exe'
$clangxx = if ($env:RDNA4_HOST_CXX) { $env:RDNA4_HOST_CXX } else { Join-Path $rocm 'lib\llvm\bin\clang++.exe' }
if (-not $HostOnly -and -not (Test-Path -LiteralPath $hipcc)) { throw "ROCm HIP compiler not found: $hipcc. Set ROCM_PATH or HIP_PATH." }
if (-not $KernelsOnly -and -not (Test-Path -LiteralPath $clangxx)) { throw "Host C++ compiler not found: $clangxx. Set RDNA4_HOST_CXX or ROCM_PATH." }
$buildDir = Join-Path $root $OutDir
New-Item -ItemType Directory -Force $buildDir | Out-Null

# 1. Compile device kernels -> rdna4_kernels.hsaco (gfx1201)
if (-not $HostOnly) {
  $hipSrc = Join-Path $root "src\kernels\rdna4_kernels.hip"
  $hsaco = Join-Path $buildDir "rdna4_kernels.hsaco"
  $t0 = [Diagnostics.Stopwatch]::StartNew()
  & $hipcc "--rocm-device-lib-path=$(Join-Path $rocm 'lib\llvm\amdgcn\bitcode')" --genco --offload-arch=gfx1201 -O3 -std=c++20 $hipSrc -o $hsaco
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $hsaco)) { throw "Kernel build failed: $hipSrc" }
  Write-Host ("built {0} ({1} bytes) in {2:N1}s" -f $hsaco, (Get-Item $hsaco).Length, $t0.Elapsed.TotalSeconds)

  # Keep the weight-delta kernel in its own module.
  $deltaSrc = Join-Path $root "src\kernels\weight_delta.hip"
  $deltaModule = Join-Path $buildDir "weight_delta.hsaco"
  & $hipcc "--rocm-device-lib-path=$(Join-Path $rocm 'lib\llvm\amdgcn\bitcode')" --genco --offload-arch=gfx1201 -O3 -std=c++20 $deltaSrc -o $deltaModule
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $deltaModule)) { throw "Kernel build failed: $deltaSrc" }
  Write-Host ("built {0} ({1} bytes)" -f $deltaModule, (Get-Item $deltaModule).Length)
}

# 2. Compile host C++20 engine with clang++.exe (pure host pass, ~3s builds!)
if (-not $KernelsOnly) {
  $sources = @(
    "src\common.cpp",
    "src\safetensors.cpp",
    "src\gguf_reader.cpp",
    "src\weights.cpp",
    "src\weight_delta.cpp",
    "src\engine.cpp",
    "src\suffix_draft.cpp",
    "src\main.cpp"
  ) | ForEach-Object { Join-Path $root $_ }

  $optSources = @("src\tokenizer.cpp", "src\chat_template.cpp", "src\sampler.cpp", "src\quality_gate.cpp", "src\npz_reader.cpp", "src\draft.cpp", "src\server.cpp", "src\chat_turn.cpp", "src\batch_scheduler.cpp", "src\model_registry.cpp", "src\memory_admission.cpp", "src\vision_session.cpp")
  $defines = @()
  if (-not $CoreOnly) {
    foreach ($rel in $optSources) {
      $full = Join-Path $root $rel
      if (Test-Path $full) {
        $sources += $full
        $name = [IO.Path]::GetFileNameWithoutExtension($rel).ToUpperInvariant()
        $defines += "-DRDNA4_HAS_$name=1"
      }
    }
    # The strict activation transaction in engine.cpp also covers the two legacy loaders.
    if ($defines -contains "-DRDNA4_HAS_VISION_SESSION=1") {
      $sources = $sources | Where-Object { [IO.Path]::GetFileName($_) -notin @("weights.cpp", "draft.cpp") }
    }
  }

  $exe = Join-Path $buildDir "tj-rdna4-hip.exe"
  $t0 = [Diagnostics.Stopwatch]::StartNew()
  $hArgs = @(
    "--target=x86_64-pc-windows-msvc",
    "-O3", "-march=native", "-std=c++20", "-DNDEBUG",
    "-D__HIP_PLATFORM_AMD__=1",
    "-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX",
    "-I", (Join-Path $root "src"),
    "-I", (Join-Path $rocm "include")
  ) + $defines + $sources + @(
    "-o", $exe,
    (Join-Path $rocm "lib\amdhip64.lib"),
    "-lws2_32", "-ldxgi", "-ld3d11", "-lpsapi"
  )
  & $clangxx @hArgs
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exe)) { throw "Host build failed" }
  $visionDir = Join-Path $root "vision\build\vision"
  if (Test-Path -LiteralPath (Join-Path $visionDir "rdna4_vision.dll")) {
    $visionOut = Join-Path $buildDir "vision"
    New-Item -ItemType Directory -Force -Path $visionOut | Out-Null
    Copy-Item -Path (Join-Path $visionDir "*") -Destination $visionOut -Recurse -Force
  }
  Write-Host ("built {0} ({1} bytes) in {2:N1}s" -f $exe, (Get-Item $exe).Length, $t0.Elapsed.TotalSeconds)
}
