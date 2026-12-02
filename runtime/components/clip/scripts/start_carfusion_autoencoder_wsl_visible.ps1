$ErrorActionPreference = "Stop"

$repoRoot = "C:\workspace\clip"
$wslRepoRoot = "/workspace/clip"
$logPath = "C:\workspace\clip\outputs\carfusion_2ddet_autoencoder_live.log"

Set-Location $repoRoot
New-Item -ItemType Directory -Force -Path (Split-Path $logPath) | Out-Null

Write-Host "[launcher] starting WSL autoencoder pipeline" -ForegroundColor Cyan
Write-Host "[launcher] repo: $repoRoot"
Write-Host "[launcher] log : $logPath"
Write-Host ""

wsl.exe --cd $wslRepoRoot bash scripts/run_carfusion_autoencoder_wsl.sh

$exitCode = $LASTEXITCODE
Write-Host ""
Write-Host "[launcher] pipeline finished with exit code $exitCode" -ForegroundColor Yellow
Write-Host "[launcher] press Enter to close this window"
[void][System.Console]::ReadLine()
exit $exitCode
