Set-Location (Join-Path $PSScriptRoot "frontend")

if (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Port 5173 already occupied. Check existing frontend." -ForegroundColor Yellow
    return
}

Write-Host "Starting RHD Frontend..." -ForegroundColor Green

npm run dev -- --port 5173 --strictPort
