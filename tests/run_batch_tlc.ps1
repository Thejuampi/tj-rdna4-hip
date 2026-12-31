param([switch]$BaselineOnly)
$ErrorActionPreference = 'Stop'
$env:TMP = $env:TEMP = 'G:/dev/tmp'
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
}
foreach ($case in $cases.Keys) {
  $out = Join-Path $dir $case
  $cfg = "$base-$case.cfg"
  if (!(Test-Path -LiteralPath $cfg)) {
    $cfg = "$out.cfg"
    (Get-Content -Raw "$base.cfg").Replace('Bug = "none"', ('Bug = "' + $case + '"')) | Set-Content $cfg
  }
  & 'G:/nodejs/node.exe' --disable-warning=ExperimentalWarning $chart "$base.tla" --config $cfg --view "$base.view.mjs" --out $out
  if ($LASTEXITCODE -ne [int]($case -ne 'none')) { throw "Unexpected verdict for $case" }
  if ($case -ne 'none' -and !(Select-String -Quiet -LiteralPath "$out/report.md" -Pattern "^## $($cases[$case]) breaks$")) {
    throw "Missing expected violation for $case"
  }
  if ($BaselineOnly) { break }
}
