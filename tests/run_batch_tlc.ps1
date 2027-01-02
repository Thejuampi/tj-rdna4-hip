# -Charts also generates Statechart reports for the negative controls.
param([switch]$BaselineOnly, [switch]$Charts)
$ErrorActionPreference = 'Stop'
$scratch = [IO.Path]::GetTempPath()
$env:TMP = $env:TEMP = if ($scratch -like 'G:*') { $scratch } else { 'G:/dev/tmp' }
$env:JAVA = 'G:/dev/jdks/jdk-28/bin/java.exe'
$env:TLA2TOOLS = 'G:/dev/caches/formal-tools/tlc-1.7.4/tla2tools.jar'
$chart = 'C:/Users/Juan/.codex/pstack-codex-0.15.51/skills/statechart/scripts/statechart.ts'
$base = Join-Path $PSScriptRoot 'formal/EngineBatchKV'
$dir = Join-Path $env:TEMP ('batch-kv-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory $dir
Write-Output $dir
$root = Split-Path -Parent $PSScriptRoot
git -C $root rev-parse HEAD | Set-Content "$dir/revision.txt"
git -C $root status --short | Add-Content "$dir/revision.txt"
Get-FileHash "$root/src/batch*", "$root/src/engine.*", "$root/src/weights.*", "$root/src/memory_admission.*", "$base*" |
  Select-Object Hash, Path | Format-List | Out-File "$dir/sources.txt"
$cases = [ordered]@{
  none = ''; Pool = 'NoAliasing'; Ring = 'TargetRingSound'; Switch = 'LeaseSafety'
  Pressure = 'ResizePeak'; Cache = 'DiskAtomicity'; position = 'CrossSlotIsolation'
  offset = 'FeatureIsolation'; early = 'ArchivePinSound'; mappedOnly = 'AggregateCapacity'
  stale = 'GraphLifetime'; bypass = 'BarrierSafety'; rng = 'RNGIsolation'
  writeShared = 'SharedReadOnly'; freeShared = 'PageConservation'; doubleCharge = 'AdmissionExact'
  smallDraftRing = 'DraftAvailableAfterRewind'; overwriteAnchor = 'AnchorSurvivesInternalRounds'
  eager = 'WindowBound'; skipMap = 'WindowMapped'; wipeHot = 'HotRollback'; untrimmed = 'TrimBeforeCheck'
  skipShed = 'PostGrowRecovery'; skipRecheck = 'PostGrowRecovery'
  ignoreHardCap = 'PressureStopsLaunch'; skipLaunchRecheck = 'PressureStopsLaunch'
  wipeCleanStop = 'CleanStopPreservesKV'
  wipeCleanCancel = 'CleanCancelPreservesKV'
  earlyTrim = 'ReclaimSafe'; logicalOnly = 'ReclaimSafe'; lateBound = 'ReclaimSafe'
  projectedReload = 'ReloadRechecked'
  creditRetired = 'TierSafe'; forcePadding = 'TierSafe'; mapSpare = 'TierSafe'
}
$names = if ($BaselineOnly) { 'none' } else { $cases.Keys }
# Each case has its own TLC working files. Check the first counterexample
# directly, without Statechart's extra runs for subsequent violations.
$passed = $names | ForEach-Object -ThrottleLimit 8 -Parallel {
  $ErrorActionPreference = 'Stop'
  $case = $_
  $base = $using:base
  $expected = ($using:cases)[$case]
  $out = Join-Path $using:dir $case
  $cfg = "$base-$case.cfg"
  if (!(Test-Path -LiteralPath $cfg)) {
    $cfg = "$out.cfg"
    (Get-Content -Raw "$base.cfg").Replace('Bug = "none"', ('Bug = "' + $case + '"')) | Set-Content $cfg
    Add-Content -LiteralPath $cfg -Value 'INVARIANT CleanCancelPreservesKV'
  }
  if ($case -eq 'none' -or $using:Charts) {
    $null = & 'G:/nodejs/node.exe' --disable-warning=ExperimentalWarning $using:chart "$base.tla" --config $cfg --view "$base.view.mjs" --out $out
    if ($LASTEXITCODE -ne [int]($case -ne 'none')) { throw "Unexpected verdict for $case" }
  } else {
    $null = New-Item -ItemType Directory $out
    Copy-Item -LiteralPath "$base.tla" -Destination "$out/EngineBatchKV.tla"
    Copy-Item -LiteralPath $cfg -Destination "$out/EngineBatchKV.cfg"
    & $env:JAVA '-XX:+UseParallelGC' '-XX:TieredStopAtLevel=1' '-Xmx512m' "-Djava.io.tmpdir=$out" `
      -cp $env:TLA2TOOLS tlc2.TLC -workers 1 -fp 0 -lncheck final -metadir "$out/states" `
      "$out/EngineBatchKV.tla" > "$out/tlc.out"
    if ($LASTEXITCODE -ne 12) { throw "Expected invariant violation for $case, got TLC exit $LASTEXITCODE" }
  }
  if ($expected -and !(Select-String -Quiet -LiteralPath "$out/tlc.out" -Pattern "^Error: Invariant $expected is violated\.$")) {
    throw "Missing expected violation for $case ($expected)"
  }
  $case
}
foreach ($case in $names) {
  if ($case -notin $passed) { throw "Failed $case. See $dir/$case" }
  if ($case -eq 'none') {
    $stats = Select-String -LiteralPath "$dir/none/tlc.out" -Pattern '^(\d+) states generated, (\d+) distinct states found, 0 states left on queue\.$'
    if (!$stats -or [int]$stats.Matches[0].Groups[2].Value -ge 30000) { throw 'Incomplete or oversized baseline' }
    Write-Output "PASS baseline $($stats.Line)"
    Get-Content -LiteralPath "$dir/none/report.md" -Tail 1
  } else {
    Write-Output "PASS $case $($cases[$case])"
  }
}
