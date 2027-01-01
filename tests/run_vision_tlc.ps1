# Keep charts and shortest counterexamples outside the repository.
$ErrorActionPreference = 'Stop'
$env:JAVA ??= 'G:/dev/jdks/jdk-28/bin/java.exe'
$env:TLA2TOOLS ??= 'G:/dev/caches/formal-tools/tlc-1.7.4/tla2tools.jar'
$chart = $env:STATECHART_CLI ?? (Join-Path $HOME '.agents/skills/statechart/scripts/statechart.ts')
$dir = Join-Path ([IO.Path]::GetTempPath()) ('vision-tlc-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory $dir
Write-Output $dir
$cases = [ordered]@{
  VisionDraft = [ordered]@{
    http = 'HttpProtected'
    direct = 'DirectProtected'
    single = 'SoloPressure'
    latency = 'SoloWatchdog'
  }
  VisionSwap = [ordered]@{
    stale = 'ValidGraphs'
    leak = 'ReleaseBeforeRestore'
    bypass = 'NoPartialDecoder'
  }
}
foreach ($model in $cases.Keys) {
  $base = Join-Path $PSScriptRoot "formal/$model"
  $null = & node --disable-warning=ExperimentalWarning $chart "$base.tla" `
    --config "$base.cfg" --view "$base.view.mjs" --out "$dir/$model"
  if ($LASTEXITCODE -ne 0) { throw "Statechart failed for $model in $dir" }
  Get-Content "$dir/$model/report.md"
  foreach ($fault in $cases[$model].Keys) {
    $out = Join-Path $dir "$model-$fault"
    $null = New-Item -ItemType Directory $out
    Copy-Item "$base.tla" "$out/$model.tla"
    (Get-Content -Raw "$base.cfg").Replace('Fault = "none"', ('Fault = "' + $fault + '"')) |
      Set-Content "$out/$model.cfg"
    & $env:JAVA '-XX:+UseParallelGC' '-XX:TieredStopAtLevel=1' '-Xmx512m' "-Djava.io.tmpdir=$out" `
      -cp $env:TLA2TOOLS tlc2.TLC -workers 1 -fp 0 -metadir "$out/states" `
      "$out/$model.tla" > "$out/tlc.out"
    $rule = $cases[$model][$fault]
    if ($LASTEXITCODE -ne 12 -or !(Select-String -Quiet -Path "$out/tlc.out" -Pattern "^Error: Invariant $rule is violated\.$")) {
      throw "Missing counterexample for $fault ($rule) in $out"
    }
    Write-Output "PASS $fault $rule"
  }
}
