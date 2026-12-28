# Time the CLI generation loop with an independent model load per sample.
# Run check_decode separately to verify every score without timing host copies.
param(
  [Parameter(Mandatory)][string]$Model,
  [Parameter(Mandatory)][string]$Reference,
  [Parameter(Mandatory)][string]$Candidate,
  [ValidateRange(1,100)][int]$Pairs = 4,
  [ValidateRange(2,4096)][int]$MaxNew = 256,
  [string]$PromptText = 'Write a scene in literary prose about a lighthouse keeper restoring a map after a storm. Keep the details concrete, vary sentence length, avoid headings and lists, and write at least 600 words.'
)
$ErrorActionPreference = 'Stop'
function Get-MedianLatency([double[]]$Values) {
  $sorted = @($Values | Sort-Object)
  $mid = [int][Math]::Floor($sorted.Length / 2)
  return ($sorted[$mid] + $sorted[$sorted.Length - 1 - $mid]) / 2
}
$apps = @{ ref = (Resolve-Path -LiteralPath $Reference).Path
           opt = (Resolve-Path -LiteralPath $Candidate).Path }
$times = @{ ref = @(); opt = @() }
$expected = $null
for ($pair = 0; $pair -lt $Pairs; ++$pair) {
  $order = if ($pair % 2) { 'opt','ref' } else { 'ref','opt' }
  foreach ($key in $order) {
    $exe = $apps[$key]
    $log = & $exe --model $Model --no-spec --prompt $PromptText --max-new $MaxNew
    if ($LASTEXITCODE) { throw "$key failed with exit code $LASTEXITCODE" }
    if (!($log -match '^\[MODEL\].*draft=none, spec=off') -or ($log -match '^\[ESCAPE\]')) {
      throw "Expected uninterrupted greedy generation for $key"
    }
    $gen = @($log -match '^\[GEN\]')
    if ($gen.Count -ne 1 -or $gen[0] -notmatch 'prompt=(\d+) gen=(\d+).* decode=([\d.]+)ms') {
      throw "Missing generation stats for $key"
    }
    $n = [int]$Matches[1]
    $count = [int]$Matches[2]
    $ms = [double]::Parse($Matches[3], [Globalization.CultureInfo]::InvariantCulture)
    if ($count -ne $MaxNew -or $ms -le 0) { throw "Incomplete sample $key ($count tokens)" }
    $start = [Array]::IndexOf($log, 'OUT_TEXT:') + 1
    if ($start -lt 1 -or $start -ge $log.Length) { throw "No output for $key" }
    $body = $log[$start..($log.Length-1)] -join [Environment]::NewLine
    if ($null -eq $expected) { $expected = $body }
    if (![string]::Equals($expected, $body, [StringComparison]::Ordinal)) { throw "Text changed in $key, pair $pair" }
    # The prefill supplies the first generated token.
    $latency = $ms / ($count - 1)
    $times[$key] += $latency
    'pair={0} build={1} prompt={2} output={3} ms/token={4:F4} tok/s={5:F3}' -f ($pair+1),$key,$n,$count,$latency,(1000/$latency)
  }
}
$a = Get-MedianLatency $times.ref
$b = Get-MedianLatency $times.opt
'Identical output. Median {0:F3} to {1:F3} ms/token, {2:F3} to {3:F3} tok/s ({4:+0.00;-0.00;0.00}%)' -f $a,$b,(1000/$a),(1000/$b),(100*($a/$b-1))
