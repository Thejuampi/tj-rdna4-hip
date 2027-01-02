$hostAddr     = if ($env:TJ_HOST)          { $env:TJ_HOST }          else { "127.0.0.1" }
$port         = if ($env:TJ_PORT)          { $env:TJ_PORT }          else { "8095" }
$maxSlots     = if ($env:TJ_MAX_SLOTS)     { $env:TJ_MAX_SLOTS }     else { "2" }
$specSample   = if ($env:TJ_SPEC_SAMPLE)   { $env:TJ_SPEC_SAMPLE }   else { "reject" }
$modelsConfig = if ($env:TJ_MODELS_CONFIG) { $env:TJ_MODELS_CONFIG } else { Join-Path $PSScriptRoot "models.config.json" }
$kvCacheDir   = if ($env:TJ_KV_CACHE_DIR)  { $env:TJ_KV_CACHE_DIR }  else { Join-Path $PSScriptRoot "kv_cache" }
$targetMib    = if ($env:TJ_KV_CACHE_MIB)  { [int]$env:TJ_KV_CACHE_MIB } else { 32768 }
$ctxCacheArgs = @()
if ($env:TJ_CONTEXT_CACHE_MIB) {
  $ctxCacheArgs = @("--context-cache-mib", "$($env:TJ_CONTEXT_CACHE_MIB)")
} else {
  try {
    $totalRam = (Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory
    if ($totalRam -ge 28GB) {
      $ctxCacheArgs = @("--context-cache-mib", "8192")
    }
  } catch {}
}

$kvArgs = @()
if ($kvCacheDir -and $targetMib -gt 0) {
  try {
    $driveRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($kvCacheDir))
    $driveInfo = [System.IO.DriveInfo]::new($driveRoot)
    $existingBytes = 0L
    if (Test-Path -LiteralPath $kvCacheDir) {
      $existingBytes = (Get-ChildItem -LiteralPath $kvCacheDir -File -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum).Sum
      if (-not $existingBytes) { $existingBytes = 0L }
    }
    $reserveBytes = 4GB
    $usableMib = [int][Math]::Floor((($driveInfo.AvailableFreeSpace + $existingBytes) - $reserveBytes) / 1MB)
    $kvCacheMib = [Math]::Min($targetMib, $usableMib)
    if ($kvCacheMib -ge 256) {
      if ($kvCacheMib -lt $targetMib) {
        Write-Warning "Disk space low on $driveRoot; capping NVMe KV cache to $kvCacheMib MiB (target $targetMib MiB)."
      }
      $kvArgs = @("--kv-cache-dir", $kvCacheDir, "--kv-cache-mib", "$kvCacheMib")
    } else {
      Write-Warning "Insufficient disk space on $driveRoot for NVMe KV cache; starting without persistent disk KV cache."
    }
  } catch {
    Write-Warning "Could not query free disk space for '$kvCacheDir' ($($_.Exception.Message)); starting without persistent disk KV cache."
  }
}

& (Join-Path $PSScriptRoot "build\tj-rdna4-hip.exe") `
  --serve --host $hostAddr --port $port `
  --max-slots $maxSlots `
  --models-config $modelsConfig `
  @kvArgs `
  @ctxCacheArgs `
  --spec-sample=$specSample `
  @args
