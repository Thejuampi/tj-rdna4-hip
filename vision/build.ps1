param(
    [string]$LlamaRoot = 'G:\dev\repos\llama.cpp',
    [string]$OutDir = (Join-Path $PSScriptRoot '..\build\vision'),
    [string]$Python = 'C:\Users\Juan\AppData\Local\Programs\Python\Python315\python.exe',
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot '.build'
$build = Join-Path $LlamaRoot 'build'
$mtmd = Join-Path $LlamaRoot 'tools\mtmd'
$src = Join-Path $PSScriptRoot '..\src'
New-Item -ItemType Directory -Force $work | Out-Null
$cache = @{}
foreach ($line in (Get-Content -LiteralPath "$build\CMakeCache.txt")) {
    if ($line -match '^(\w+):\w+=(.*)$') { $cache[$Matches[1]] = $Matches[2] }
}
$clang = $cache.CMAKE_CXX_COMPILER
if ($clang -ne 'G:/dev/tools/llvm-mingw-20260812-ucrt-x86_64/bin/clang++.exe' -or
    $cache.BUILD_SHARED_LIBS -ne 'OFF' -or $cache.GGML_CPU -ne 'ON' -or
    $cache.GGML_VULKAN -ne 'ON' -or $cache.GGML_BACKEND_DL -ne 'OFF') {
    throw 'Expected the pinned static LLVM-MinGW CPU/Vulkan build of llama.cpp'
}
$readobj = Join-Path (Split-Path $clang) 'llvm-readobj.exe'
$flags = @('-std=gnu++17', '-O3', '-DNDEBUG', '-D_WIN32_WINNT=0x0A00', '-DWINVER=0x0A00',
    '-D_CRT_SECURE_NO_WARNINGS', '-DGGML_USE_CPU', '-DGGML_USE_VULKAN', '-DMTMD_VIDEO', '-DRV_BUILD_DLL',
    '-pthread',
    "-I$work", "-I$PSScriptRoot", "-I$src", "-I$mtmd", "-I$mtmd\models",
    "-I$LlamaRoot\include", "-I$LlamaRoot\vendor", "-I$LlamaRoot\ggml\include", "-I$LlamaRoot\ggml\src")
$vkflags = @("-I$build\ggml\src\ggml-vulkan", '-isystem', $cache.Vulkan_INCLUDE_DIR)
# Match the shader feature defines used to compile the archive.
$entry = Select-String -Path "$build\build.ninja" -Pattern '^build ggml/src/ggml-vulkan/.*/ggml-vulkan\.cpp\.obj:' -Context 0,2
$defs = $entry.Context.PostContext | Where-Object { $_ -match '^\s*DEFINES = ' }
if (!$defs) { throw 'Missing ggml-vulkan compiler defines in build.ninja' }
$vkflags += (($defs -replace '^\s*DEFINES = ', '') -split ' ') | Where-Object { $_ -notin $flags }
$libs = @("$build\tools\mtmd\libmtmd.a", "$build\ggml\src\ggml.a", "$build\ggml\src\ggml-cpu.a",
    "$build\ggml\src\ggml-vulkan\ggml-vulkan.a", "$build\ggml\src\ggml-base.a",
    "$build\vendor\hash\libvendor-hash.a", $cache.OpenMP_omp_LIBRARY, $cache.Vulkan_LIBRARY)
$oldTemp = $env:TEMP, $env:TMP, $env:TMPDIR
try {
    $env:TEMP = $env:TMP = $env:TMPDIR = $work
    & $Python -IB "$PSScriptRoot\overlay.py" $LlamaRoot
    if ($LASTEXITCODE) { throw 'Vision source overlay failed' }
    $objects = @()
    $common = @($PSCommandPath, "$src\vision_abi.h", "$PSScriptRoot\bridge.h", "$build\CMakeCache.txt")
    foreach ($unit in 'allocator', 'scheduler', 'clip_bridge', 'mtmd-image', 'muse-glimmer', 'decode', 'vision_dll', 'vulkan_bridge') {
        $inputFile = if ($unit -eq 'allocator') { "$work\allocator.c" }
                     elseif ($unit -in 'scheduler','mtmd-image','muse-glimmer') { "$work\$unit.cpp" }
                     else { "$PSScriptRoot\$unit.cpp" }
        $deps = $common + $inputFile
        $options = $flags
        $compiler = $clang
        switch ($unit) {
            'allocator' {
                $compiler = $cache.CMAKE_C_COMPILER
                $options = ($flags -replace 'gnu\+\+17','gnu11') + '-DGGML_SCHED_MAX_COPIES=4'
            }
            'scheduler' { $options += '-DGGML_SCHED_MAX_COPIES=4' }
            'vulkan_bridge' {
                $options += $vkflags
                $deps += @('vulkan','matmul','matvec','flash','dispatch') | ForEach-Object { "$work\$_.inc" }
                $deps += "$build\ggml\src\ggml-vulkan\ggml-vulkan-shaders.hpp"
            }
            'clip_bridge' { $deps += "$work\clip.inc" }
            'vision_dll'  { $deps += "$work\mtmd.inc" }
        }
        $obj = "$work\$unit.obj"
        $objects += $obj
        $latest = (Get-Item -LiteralPath $deps | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1).LastWriteTimeUtc
        if ($Rebuild -or !(Test-Path -LiteralPath $obj) -or (Get-Item -LiteralPath $obj).LastWriteTimeUtc -lt $latest) {
            Write-Output "Compiling $(Split-Path -Leaf $inputFile)"
            & $compiler @options -c $inputFile -o $obj
            if ($LASTEXITCODE) { throw "Compilation failed for $unit" }
        }
    }
    $dll = "$work\rdna4_vision.dll"
    & $clang -shared -pthread '-Wl,--gc-sections,--exclude-all-symbols,--no-undefined' @objects @libs -o $dll
    if ($LASTEXITCODE) { throw 'Vision DLL link failed' }
    $exports = & $readobj --coff-exports $dll
    if ($LASTEXITCODE -or @($exports | Where-Object { $_ -match '^\s+Name:' }).Count -ne 1 -or
        !($exports -match '^\s+Name: rdna4_vision_get_api$')) { throw 'Unexpected DLL export table' }
    $dest = (New-Item -ItemType Directory -Force $OutDir).FullName
    foreach ($name in 'libc++.dll', 'libomp.dll', 'libunwind.dll') {
        Copy-Item -LiteralPath "$build\bin\$name" -Destination $dest -Force
    }
    Copy-Item -LiteralPath $dll -Destination $dest -Force
    Write-Output "Built $dest\rdna4_vision.dll ($((Get-Item -LiteralPath $dll).Length) bytes)"
    $exports | Where-Object { $_ -match '^\s+(Name|Ordinal|RVA):' }
} finally {
    $env:TEMP, $env:TMP, $env:TMPDIR = $oldTemp
}
