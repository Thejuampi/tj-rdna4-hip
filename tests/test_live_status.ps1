param(
  [string]$BaseUrl = 'http://127.0.0.1:18095',
  [ValidateRange(32,512)][int]$MaxTokens = 128,
  [ValidateRange(30,500)][int]$PollMilliseconds = 100
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$config = Get-Content (Join-Path $root 'models.config.json') -Raw | ConvertFrom-Json
$model = $config.default_model
if (!$model) { throw 'models.config.json has no default_model' }
$payload = @{
  model = $model
  messages = @(@{ role = 'user'; content = 'Vysvetli v cestine v osmi bodech, proc je prubezne mereni rychlosti generovani uzitecne. Kazdy bod rozved jednou vetou.' })
  max_tokens = $MaxTokens
  temperature = 0
  stream = $false
} | ConvertTo-Json -Depth 8 -Compress

$job = Start-Job -ArgumentList $BaseUrl, $payload -ScriptBlock {
  param($url, $body)
  Invoke-RestMethod -Uri "$url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 300
}
$sawActive = $false
$sawPrefill = $false
$sawDecode = $false
$sawLiveRate = $false
$maxObservedTokens = 0
$maxLiveRate = 0.0
$deadline = (Get-Date).AddMinutes(5)
try {
  while ((Get-Date) -lt $deadline -and $job.State -in @('NotStarted','Running')) {
    $status = Invoke-RestMethod -Uri "$BaseUrl/status" -TimeoutSec 5
    if (!$status.current) { throw '/status does not expose current telemetry' }
    if ($status.current.active) {
      $sawActive = $true
      if ($status.current.phase -eq 'prefill') { $sawPrefill = $true }
      if ($status.current.phase -eq 'decode') {
        $sawDecode = $true
        $maxObservedTokens = [Math]::Max($maxObservedTokens, [int]$status.current.completion_tokens)
        if ([double]$status.current.'response_token/s' -gt 0) { $sawLiveRate = $true; $maxLiveRate = [Math]::Max($maxLiveRate, [double]$status.current.'response_token/s') }
      }
    }
    Start-Sleep -Milliseconds $PollMilliseconds
  }
  if ($job.State -eq 'Running') { Stop-Job $job; throw 'Generation timed out' }
  $response = Receive-Job $job -ErrorAction Stop
  $final = Invoke-RestMethod -Uri "$BaseUrl/status" -TimeoutSec 5
  foreach ($key in @('proposed_tokens','accepted_tokens','acceptance_rate','verify_count')) {
    if (!$final.dflash.PSObject.Properties.Name.Contains($key)) { throw "DFlash metric missing: $key" }
  }
  if (!$sawActive) { throw 'Did not observe current.active=true' }
  if (!$sawDecode -or $maxObservedTokens -lt 2) { throw 'Did not observe live decode token progress' }
  if (!$sawLiveRate) { throw 'Did not observe a non-zero rolling response_token/s' }
  [pscustomobject]@{
    result = 'PASS'
    model = $model
    saw_active = $sawActive
    saw_prefill = $sawPrefill
    saw_decode = $sawDecode
    live_response_token_per_second = $sawLiveRate
    max_live_response_token_per_second = [Math]::Round($maxLiveRate, 2)
    max_live_completion_tokens = $maxObservedTokens
    completion_tokens = $response.usage.completion_tokens
    final_response_token_per_second = $response.usage.'response_token/s'
    dflash_proposed_tokens = $final.dflash.proposed_tokens
    dflash_accepted_tokens = $final.dflash.accepted_tokens
    dflash_acceptance_rate = $final.dflash.acceptance_rate
    dflash_verify_count = $final.dflash.verify_count
  } | Format-List
} finally {
  if ($job.State -eq 'Running') { Stop-Job $job }
  Remove-Job $job -Force -ErrorAction SilentlyContinue
}
