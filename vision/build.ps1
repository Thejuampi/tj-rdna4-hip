param(
    [string]$LlamaRoot = $env:RDNA4_LLAMA_ROOT,
    [string]$OutDir = (Join-Path $PSScriptRoot '..\build\vision'),
    [string]$Python = $env:RDNA4_PYTHON,
    [string]$LlvmMingw = $env:RDNA4_LLVM_MINGW,
    [string]$VulkanSdk = $env:VULKAN_SDK,
    [string]$CMake = $env:RDNA4_CMAKE,
    [string]$Ninja = $env:RDNA4_NINJA,
    [switch]$Bootstrap,
    [switch]$RebuildLlama,
    [switch]$Portable,
    [switch]$Rebuild,
    [switch]$Download,
    [string]$DownloadUrl = $env:RDNA4_VISION_URL,
    [string]$ReleaseTag = 'latest',
    [string]$Repo = $(if ($env:RDNA4_VISION_REPO) { $env:RDNA4_VISION_REPO } else { 'Thejuampi/tj-rdna4-hip' }),
    [string]$ExpectedSha256 = $env:RDNA4_VISION_SHA256,
    [string]$PackageZip = ''
)
$ErrorActionPreference = 'Stop'

$PinnedLlamaCommit = '9731ad3f29da96f588711a0d1eb08cf210721e16'
$PinnedLlamaRepo = 'https://github.com/ggml-org/llama.cpp.git'
$PinnedLlvmMingwTag = '20260812'
$PinnedLlvmMingwUrl = "https://github.com/mstorsjo/llvm-mingw/releases/download/$PinnedLlvmMingwTag/llvm-mingw-$PinnedLlvmMingwTag-ucrt-x86_64.zip"
$RequiredDlls = @('rdna4_vision.dll', 'libc++.dll', 'libomp.dll', 'libunwind.dll')
$RuntimeDlls = @('libc++.dll', 'libomp.dll', 'libunwind.dll')

$work = Join-Path $PSScriptRoot '.build'
New-Item -ItemType Directory -Force $work | Out-Null

Add-Type -AssemblyName System.IO.Compression.FileSystem

function Assert-HttpsUrl([string]$Url, [string]$Label) {
    if ($Url -notmatch '^https://') {
        throw "$Label must use https:// (got: $Url)"
    }
}

function Expand-SafeZip([string]$ZipPath, [string]$DestDir) {
    $destFull = [IO.Path]::GetFullPath($DestDir).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    New-Item -ItemType Directory -Force $destFull | Out-Null
    $zip = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $norm = $entry.FullName -replace '\\', '/'
            if ($norm.StartsWith('/') -or $norm -match '^[A-Za-z]:' -or ($norm -split '/') -contains '..') {
                throw "Unsafe path in archive: $($entry.FullName)"
            }
            $target = [IO.Path]::GetFullPath((Join-Path $destFull ($norm -replace '/', [IO.Path]::DirectorySeparatorChar)))
            if (-not $target.StartsWith($destFull + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Archive entry escapes destination: $($entry.FullName)"
            }
            if ($norm.EndsWith('/') -or [string]::IsNullOrEmpty($entry.Name)) {
                New-Item -ItemType Directory -Force $target | Out-Null
                continue
            }
            $parent = Split-Path -Parent $target
            if ($parent) { New-Item -ItemType Directory -Force $parent | Out-Null }
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
        }
    } finally {
        $zip.Dispose()
    }
}

function Find-Python([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit -PathType Leaf)) {
            throw "Python not found at: $Explicit"
        }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    foreach ($name in @('python', 'python3')) {
        $cmds = Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue
        foreach ($cmd in $cmds) {
            if ($cmd.Source -like '*\WindowsApps\*') { continue }
            $out = & $cmd.Source -c 'import sys; print(sys.version_info[0])' 2>$null
            if ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq '3') {
                return $cmd.Source
            }
        }
    }
    $localFallback = 'C:\Users\Juan\AppData\Local\Programs\Python\Python315\python.exe'
    if (Test-Path -LiteralPath $localFallback -PathType Leaf) {
        return $localFallback
    }
    throw 'Python 3 not found. Pass -Python <path> or set RDNA4_PYTHON.'
}

function Resolve-LlamaRoot([string]$Explicit) {
    if ($Explicit) { return $Explicit }
    $localDefault = 'G:\dev\repos\llama.cpp'
    if (Test-Path -LiteralPath $localDefault -PathType Container) {
        return $localDefault
    }
    return (Join-Path $PSScriptRoot '.deps\llama.cpp')
}

function Test-MingwClang([string]$ClangPath) {
    if (-not $ClangPath -or -not (Test-Path -LiteralPath $ClangPath -PathType Leaf)) { return $false }
    $machine = & $ClangPath -dumpmachine 2>$null
    return ($LASTEXITCODE -eq 0 -and "$machine".Trim() -match 'x86_64.*(mingw|windows-gnu)')
}

function Find-LlvmMingw([string]$Explicit) {
    if ($Explicit) {
        $clangPath = Join-Path $Explicit 'bin\clang++.exe'
        if (-not (Test-Path -LiteralPath $clangPath -PathType Leaf)) {
            throw "LLVM-MinGW clang++.exe not found at: $clangPath"
        }
        return $Explicit
    }
    $candidates = @(
        'G:\dev\tools\llvm-mingw-20260812-ucrt-x86_64',
        (Join-Path $PSScriptRoot ".deps\llvm-mingw-$PinnedLlvmMingwTag-ucrt-x86_64")
    )
    foreach ($dir in $candidates) {
        if (Test-Path -LiteralPath (Join-Path $dir 'bin\clang++.exe') -PathType Leaf) {
            return $dir
        }
    }
    $pathClangs = Get-Command clang++.exe -CommandType Application -All -ErrorAction SilentlyContinue
    foreach ($cmd in $pathClangs) {
        if (Test-MingwClang $cmd.Source) {
            $binDir = Split-Path -Parent $cmd.Source
            return (Split-Path -Parent $binDir)
        }
    }
    return $null
}

function Find-CMake([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit -PathType Leaf)) {
            throw "CMake not found at: $Explicit"
        }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $cmd = Get-Command cmake -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $toolDirs = Get-ChildItem -Path 'G:\dev\tools\cmake-*\bin\cmake.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1
    if ($toolDirs) { return $toolDirs.FullName }
    $pf = 'C:\Program Files\CMake\bin\cmake.exe'
    if (Test-Path -LiteralPath $pf -PathType Leaf) { return $pf }
    return $null
}

function Find-Ninja([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit -PathType Leaf)) {
            throw "Ninja not found at: $Explicit"
        }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $cmd = Get-Command ninja -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $local = 'G:\dev\tools\ninja\ninja.exe'
    if (Test-Path -LiteralPath $local -PathType Leaf) { return $local }
    return $null
}

function Find-VulkanSdk([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath (Join-Path $Explicit 'Include\vulkan\vulkan.h') -PathType Leaf)) {
            throw "Vulkan SDK headers not found under: $Explicit"
        }
        return $Explicit
    }
    foreach ($base in @('C:\VulkanSDK', 'G:\dev\tools\VulkanSDK')) {
        if (Test-Path -LiteralPath $base -PathType Container) {
            $sdk = Get-ChildItem -LiteralPath $base -Directory -ErrorAction SilentlyContinue |
                Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'Include\vulkan\vulkan.h') -PathType Leaf } |
                Sort-Object Name -Descending | Select-Object -First 1
            if ($sdk) { return $sdk.FullName }
        }
    }
    return $null
}

if ($Download) {
    if ($Bootstrap -or $RebuildLlama -or -not [string]::IsNullOrWhiteSpace($PackageZip)) {
        throw '-Download cannot be combined with -Bootstrap, -RebuildLlama, or -PackageZip.'
    }
    $dlDir = Join-Path $work 'download'
    New-Item -ItemType Directory -Force $dlDir | Out-Null
    $zipPath = $null
    if ($DownloadUrl) {
        if (Test-Path -LiteralPath $DownloadUrl -PathType Leaf) {
            $zipPath = (Resolve-Path -LiteralPath $DownloadUrl).Path
        } else {
            Assert-HttpsUrl $DownloadUrl '-DownloadUrl'
            $zipPath = Join-Path $dlDir 'vision-bundle.zip'
            Write-Output "Downloading $DownloadUrl"
            Invoke-WebRequest -Uri $DownloadUrl -OutFile $zipPath -UseBasicParsing
        }
    } else {
        $apiUrl = if ($ReleaseTag -eq 'latest') {
            "https://api.github.com/repos/$Repo/releases/latest"
        } else {
            "https://api.github.com/repos/$Repo/releases/tags/$ReleaseTag"
        }
        $release = $null
        try {
            $release = Invoke-RestMethod -Uri $apiUrl -Headers @{
                'User-Agent' = 'tj-rdna4-hip-vision-build'
                'Accept'     = 'application/vnd.github+json'
            }
        } catch {
            throw "Failed to query GitHub release ($apiUrl): $($_.Exception.Message)"
        }
        $asset = $release.assets | Where-Object { $_.name -match '(?i)vision.*\.zip$' } | Select-Object -First 1
        if (-not $asset) {
            $tagLabel = if ($release.tag_name) { $release.tag_name } else { $ReleaseTag }
            throw ("No prebuilt vision ZIP asset is published for release '$tagLabel' on $Repo yet.`n" +
                   "To generate all 4 DLLs from source:`n" +
                   "  pwsh -File vision/build.ps1 -Bootstrap`n" +
                   "To install from a custom bundle:`n" +
                   "  pwsh -File vision/build.ps1 -Download -DownloadUrl <https-url-or-local-zip>")
        }
        Assert-HttpsUrl $asset.browser_download_url 'Release asset URL'
        $zipPath = Join-Path $dlDir $asset.name
        Write-Output "Downloading $($asset.name) from $($release.tag_name)"
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -UseBasicParsing
        if (-not $ExpectedSha256) {
            $shaAsset = $release.assets | Where-Object { $_.name -eq "$($asset.name).sha256" } | Select-Object -First 1
            if ($shaAsset) {
                Assert-HttpsUrl $shaAsset.browser_download_url 'Checksum asset URL'
                $shaText = (Invoke-WebRequest -Uri $shaAsset.browser_download_url -UseBasicParsing).Content
                if ($shaText -is [byte[]]) { $shaText = [Text.Encoding]::UTF8.GetString($shaText) }
                if ("$shaText" -match '(?i)\b([0-9a-f]{64})\b') {
                    $ExpectedSha256 = $Matches[1]
                }
            }
        }
    }

    if ($ExpectedSha256) {
        $want = $ExpectedSha256.Trim().ToLowerInvariant()
        if ($want -notmatch '^[0-9a-f]{64}$') {
            throw "Invalid -ExpectedSha256 value (expected 64 hex chars): $ExpectedSha256"
        }
        $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash.ToLowerInvariant()
        if ($got -ne $want) {
            throw "SHA-256 mismatch for $zipPath (expected $want, got $got)"
        }
        Write-Output "Verified SHA-256: $got"
    }

    $stage = Join-Path $work 'download-stage'
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    $stageFull = [IO.Path]::GetFullPath($stage).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    New-Item -ItemType Directory -Force $stageFull | Out-Null

    $found = @{}
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $norm = $entry.FullName -replace '\\', '/'
            if ($norm.StartsWith('/') -or $norm -match '^[A-Za-z]:' -or ($norm -split '/') -contains '..') {
                throw "Unsafe path in archive: $($entry.FullName)"
            }
            if ($norm.EndsWith('/') -or [string]::IsNullOrEmpty($entry.Name)) { continue }
            $parts = $norm -split '/'
            $leaf = $parts[-1].ToLowerInvariant()
            $allowed = ($parts.Count -eq 1) -or ($parts.Count -eq 2 -and $parts[0].ToLowerInvariant() -eq 'vision')
            if ($allowed -and ($RequiredDlls -contains $leaf)) {
                if ($found.ContainsKey($leaf)) {
                    throw "Duplicate entry for $leaf in archive ($($found[$leaf]) and $($entry.FullName))"
                }
                $target = [IO.Path]::GetFullPath((Join-Path $stageFull $leaf))
                if (-not $target.StartsWith($stageFull + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
                    throw "Archive entry escapes stage directory: $($entry.FullName)"
                }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
                $found[$leaf] = $entry.FullName
            }
        }
    } finally {
        $zip.Dispose()
    }

    $missing = @($RequiredDlls | Where-Object { -not $found.ContainsKey($_) })
    if ($missing.Count -gt 0) {
        throw "Archive is missing required vision DLL(s): $($missing -join ', ')"
    }

    $dest = (New-Item -ItemType Directory -Force $OutDir).FullName
    foreach ($name in $RequiredDlls) {
        Copy-Item -LiteralPath (Join-Path $stageFull $name) -Destination (Join-Path $dest $name) -Force
    }
    Write-Output "Installed vision DLLs to $dest"
    foreach ($name in $RequiredDlls) {
        $p = Join-Path $dest $name
        Write-Output ("  {0} ({1} bytes)" -f $name, (Get-Item -LiteralPath $p).Length)
    }
    $visionHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $dest 'rdna4_vision.dll')).Hash.ToLowerInvariant()
    Write-Output "rdna4_vision.dll SHA-256: $visionHash"
    return
}

$Python = Find-Python $Python
$LlamaRoot = Resolve-LlamaRoot $LlamaRoot
$build = Join-Path $LlamaRoot 'build'
$mtmd = Join-Path $LlamaRoot 'tools\mtmd'
$src = Join-Path $PSScriptRoot '..\src'
$reqLibs = @(
    'tools\mtmd\libmtmd.a',
    'ggml\src\ggml.a',
    'ggml\src\ggml-cpu.a',
    'ggml\src\ggml-vulkan\ggml-vulkan.a',
    'ggml\src\ggml-base.a',
    'vendor\hash\libvendor-hash.a'
)

if ($Bootstrap -or $RebuildLlama) {
    $depsDir = Join-Path $PSScriptRoot '.deps'
    New-Item -ItemType Directory -Force $depsDir | Out-Null

    $LlvmMingw = Find-LlvmMingw $LlvmMingw
    if (-not $LlvmMingw) {
        $mingwZip = Join-Path $depsDir "llvm-mingw-$PinnedLlvmMingwTag-ucrt-x86_64.zip"
        Assert-HttpsUrl $PinnedLlvmMingwUrl 'LLVM-MinGW URL'
        Write-Output "Downloading LLVM-MinGW $PinnedLlvmMingwTag"
        Invoke-WebRequest -Uri $PinnedLlvmMingwUrl -OutFile $mingwZip -UseBasicParsing
        Write-Output "Extracting LLVM-MinGW to $depsDir"
        Expand-SafeZip $mingwZip $depsDir
        Remove-Item -LiteralPath $mingwZip -Force -ErrorAction SilentlyContinue
        $LlvmMingw = Join-Path $depsDir "llvm-mingw-$PinnedLlvmMingwTag-ucrt-x86_64"
        if (-not (Test-Path -LiteralPath (Join-Path $LlvmMingw 'bin\clang++.exe') -PathType Leaf)) {
            throw "Extracted LLVM-MinGW is missing bin\clang++.exe under $LlvmMingw"
        }
    }

    if (-not (Test-Path -LiteralPath $LlamaRoot)) {
        $gitCmd = Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $gitCmd) {
            throw 'Git not found. Install Git or pass -LlamaRoot <path>.'
        }
        New-Item -ItemType Directory -Force $LlamaRoot | Out-Null
        Write-Output "Fetching llama.cpp at $PinnedLlamaCommit into $LlamaRoot"
        & $gitCmd.Source -C $LlamaRoot init
        if ($LASTEXITCODE) { throw 'git init failed' }
        & $gitCmd.Source -C $LlamaRoot remote add origin $PinnedLlamaRepo
        if ($LASTEXITCODE) { throw 'git remote add failed' }
        & $gitCmd.Source -C $LlamaRoot fetch --depth 1 origin $PinnedLlamaCommit
        if ($LASTEXITCODE) { throw "git fetch failed for $PinnedLlamaCommit" }
        & $gitCmd.Source -C $LlamaRoot checkout --detach FETCH_HEAD
        if ($LASTEXITCODE) { throw 'git checkout failed' }
    }

    $missingLibs = @($reqLibs | Where-Object { -not (Test-Path -LiteralPath (Join-Path $build $_) -PathType Leaf) })
    if ($RebuildLlama -or -not (Test-Path -LiteralPath "$build\CMakeCache.txt" -PathType Leaf) -or $missingLibs.Count -gt 0) {
        $CMake = Find-CMake $CMake
        $Ninja = Find-Ninja $Ninja
        $VulkanSdk = Find-VulkanSdk $VulkanSdk
        $missingTools = @()
        if (-not $CMake) { $missingTools += 'CMake' }
        if (-not $Ninja) { $missingTools += 'Ninja' }
        if (-not $VulkanSdk) { $missingTools += 'Vulkan SDK' }
        if ($missingTools.Count -gt 0) {
            throw ("Missing required build tool(s): $($missingTools -join ', ').`n" +
                   "Install them (for example: winget install Kitware.CMake Ninja-build.Ninja KhronosGroup.VulkanSDK) or pass -CMake / -Ninja / -VulkanSdk.")
        }
        $nativeFlag = if ($Portable) { 'OFF' } else { 'ON' }
        $cCompiler = (Join-Path $LlvmMingw 'bin\clang.exe') -replace '\\', '/'
        $cxxCompiler = (Join-Path $LlvmMingw 'bin\clang++.exe') -replace '\\', '/'
        $ninjaPath = $Ninja -replace '\\', '/'
        $oldVulkan = $env:VULKAN_SDK
        try {
            $env:VULKAN_SDK = $VulkanSdk
            Write-Output "Configuring llama.cpp (GGML_NATIVE=$nativeFlag)"
            & $CMake -S $LlamaRoot -B $build -G Ninja `
                '-DCMAKE_BUILD_TYPE=Release' `
                "-DCMAKE_C_COMPILER=$cCompiler" `
                "-DCMAKE_CXX_COMPILER=$cxxCompiler" `
                "-DCMAKE_MAKE_PROGRAM=$ninjaPath" `
                '-DBUILD_SHARED_LIBS=OFF' `
                '-DGGML_CPU=ON' `
                '-DGGML_VULKAN=ON' `
                '-DGGML_BACKEND_DL=OFF' `
                '-DGGML_OPENMP=ON' `
                "-DGGML_NATIVE=$nativeFlag" `
                '-DGGML_SCHED_MAX_COPIES=4' `
                '-DLLAMA_BUILD_COMMON=ON' `
                '-DLLAMA_BUILD_TOOLS=ON' `
                '-DLLAMA_BUILD_TESTS=OFF' `
                '-DLLAMA_BUILD_EXAMPLES=OFF' `
                '-DLLAMA_BUILD_SERVER=OFF' `
                '-DMTMD_VIDEO=ON' `
                '-DCMAKE_C_FLAGS=-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00' `
                '-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00'
            if ($LASTEXITCODE) { throw 'llama.cpp CMake configure failed' }
            Write-Output 'Building llama.cpp target mtmd'
            & $CMake --build $build --target mtmd
            if ($LASTEXITCODE) { throw 'llama.cpp mtmd build failed' }
        } finally {
            $env:VULKAN_SDK = $oldVulkan
        }
    }
}

$cachePath = Join-Path $build 'CMakeCache.txt'
if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) {
    throw "Missing $cachePath. Run 'pwsh -File vision/build.ps1 -Bootstrap' to fetch and build dependencies, or pass -LlamaRoot <path> to a built static LLVM-MinGW llama.cpp."
}

$cache = @{}
foreach ($line in (Get-Content -LiteralPath $cachePath)) {
    if ($line -match '^(\w+):\w+=(.*)$') { $cache[$Matches[1]] = $Matches[2] }
}

$clang = $cache.CMAKE_CXX_COMPILER
if (-not (Test-MingwClang $clang)) {
    throw "CMAKE_CXX_COMPILER must be an x86_64 LLVM-MinGW/windows-gnu clang++ executable (got: '$clang')."
}
$expectedCache = [ordered]@{
    BUILD_SHARED_LIBS = 'OFF'
    GGML_CPU          = 'ON'
    GGML_VULKAN       = 'ON'
    GGML_BACKEND_DL   = 'OFF'
}
foreach ($key in $expectedCache.Keys) {
    if ($cache[$key] -ne $expectedCache[$key]) {
        throw "Incompatible llama.cpp CMakeCache: $key=$($cache[$key]) (expected $($expectedCache[$key]))."
    }
}
$readobj = Join-Path (Split-Path -Parent $clang) 'llvm-readobj.exe'
if (-not (Test-Path -LiteralPath $readobj -PathType Leaf)) {
    throw "llvm-readobj.exe not found next to $clang"
}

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
    $common = @($PSCommandPath, "$src\vision_abi.h", "$PSScriptRoot\bridge.h", $cachePath)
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
    $clangBin = Split-Path -Parent $clang
    foreach ($name in $RuntimeDlls) {
        $srcDll = Join-Path $clangBin $name
        if (-not (Test-Path -LiteralPath $srcDll -PathType Leaf)) {
            $srcDll = Join-Path $build "bin\$name"
        }
        if (-not (Test-Path -LiteralPath $srcDll -PathType Leaf)) {
            throw "Required runtime DLL not found in $clangBin or $build\bin: $name"
        }
        Copy-Item -LiteralPath $srcDll -Destination (Join-Path $dest $name) -Force
    }
    Copy-Item -LiteralPath $dll -Destination (Join-Path $dest 'rdna4_vision.dll') -Force
    Write-Output "Built $dest\rdna4_vision.dll ($((Get-Item -LiteralPath $dll).Length) bytes)"
    $exports | Where-Object { $_ -match '^\s+(Name|Ordinal|RVA):' }

    if (-not [string]::IsNullOrWhiteSpace($PackageZip)) {
        $zipOut = [IO.Path]::GetFullPath($PackageZip)
        $zipParent = Split-Path -Parent $zipOut
        if ($zipParent) { New-Item -ItemType Directory -Force $zipParent | Out-Null }
        if (Test-Path -LiteralPath $zipOut) { Remove-Item -LiteralPath $zipOut -Force }
        $archive = [IO.Compression.ZipFile]::Open($zipOut, [IO.Compression.ZipArchiveMode]::Create)
        try {
            foreach ($name in $RequiredDlls) {
                [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                    $archive,
                    (Join-Path $dest $name),
                    $name,
                    [IO.Compression.CompressionLevel]::Optimal
                ) | Out-Null
            }
        } finally {
            $archive.Dispose()
        }
        $zipHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipOut).Hash.ToLowerInvariant()
        $shaFile = "$zipOut.sha256"
        [IO.File]::WriteAllText($shaFile, "$zipHash  $(Split-Path -Leaf $zipOut)`n", (New-Object Text.UTF8Encoding($false)))
        Write-Output "Packaged $zipOut ($((Get-Item -LiteralPath $zipOut).Length) bytes)"
        Write-Output "SHA-256: $zipHash ($shaFile)"
    }
} finally {
    $env:TEMP, $env:TMP, $env:TMPDIR = $oldTemp
}
