# Default is CPU-only. -Slots labels an explicitly requested benchmark against
# an already-running server. Restart with the matching --max-slots between runs.
[CmdletBinding(DefaultParameterSetName='CPU')]
param(
  [Parameter(ParameterSetName='Benchmark',Mandatory)][ValidateSet(1,2)][int]$Slots,
  [Parameter(ParameterSetName='Benchmark',Mandatory)][string]$Model,
  [Parameter(ParameterSetName='Benchmark')][string]$BaseUrl = 'http://127.0.0.1:8090/v1',
  [Parameter(ParameterSetName='Benchmark')][ValidateRange(1,16)][int]$Clients = 2,
  [Parameter(ParameterSetName='Benchmark')][int]$Rounds = 3,
  [Parameter(ParameterSetName='Benchmark')][int]$MaxTokens = 512,
  [string]$OutDir = 'build'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if ($PSCmdlet.ParameterSetName -eq 'CPU') {
  & (Join-Path $PSScriptRoot 'run_qa_protocol.ps1') -OutDir $OutDir
  & (Join-Path $PSScriptRoot 'run_batch_http.ps1') -OutDir $OutDir
  return
}
$build = Join-Path $root $OutDir
$null = New-Item -ItemType Directory -Force -Path $build
$options = @('--slots',$Slots,'--model',$Model,'--base-url',$BaseUrl,'--clients',$Clients,
             '--rounds',$Rounds,'--max-tokens',$MaxTokens,'--out',(Join-Path $build "batch-b$Slots.json"))
if ($Slots -eq 2) {
  $baseline = Join-Path $build 'batch-b1.json'
  if (!(Test-Path -LiteralPath $baseline)) { throw 'Run the same workload with -Slots 1 first.' }
  $options += @('--baseline',$baseline)
}
& python -IB (Join-Path $PSScriptRoot 'bench_concurrent.py') @options
if ($LASTEXITCODE) { throw 'Concurrent HTTP benchmark failed' }
