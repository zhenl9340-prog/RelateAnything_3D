param([ValidateRange(1024,65535)][int]$LocalPort=18787)
$ErrorActionPreference='Stop'
$taskReports=Join-Path $PSScriptRoot '../reports/comparison-20261029-01'
New-Item -ItemType Directory -Force -Path $taskReports | Out-Null
$taskProbe=[System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,$LocalPort)
try {$taskProbe.Start()} catch {throw "Local port $LocalPort is occupied. If the viewer already works, keep that tunnel; otherwise choose -LocalPort 18788."} finally {$taskProbe.Stop()}
$taskArguments=@('-N','-L',"127.0.0.1:${LocalPort}:127.0.0.1:18787",'-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','gpu-79')
$taskProcess=Start-Process -FilePath (Get-Command ssh).Source -ArgumentList $taskArguments -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $taskReports "ssh-forward-$LocalPort.log")
$taskRecord=[pscustomobject]@{Pid=$taskProcess.Id;LocalPort=$LocalPort;RemotePort=18787;HostAlias='gpu-79';Url="http://127.0.0.1:$LocalPort";StartedUtc=[DateTime]::UtcNow.ToString('o')}
$taskRecord | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskReports "local-forward-$LocalPort.json") -Encoding UTF8
$taskReady=$false
foreach($taskAttempt in 1..10){
  try {$taskIndex=Invoke-RestMethod -Uri "$($taskRecord.Url)/data/index.json" -TimeoutSec 3;if($taskIndex.checks.matched_A_predictions -eq $true){$taskReady=$true;break}}catch{}
  Start-Sleep -Milliseconds 500
}
if(-not $taskReady){
  if(-not $taskProcess.HasExited){$taskProcess.Kill()}
  throw 'Viewer did not respond. Check gpu-79 connectivity and the remote HTTP server described in docs/adapt3d/comparison-results.md.'
}
$taskRecord
