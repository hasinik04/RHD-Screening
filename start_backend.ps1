Set-Location $PSScriptRoot

$keys = @(
    "RHD_SMTP_EMAIL",
    "RHD_SMTP_PASSWORD",
    "RHD_SMTP_HOST",
    "RHD_SMTP_PORT",
    "RHD_RESET_BASE_URL"
)

foreach ($key in $keys) {
    $value = [Environment]::GetEnvironmentVariable($key, "User")

    if (-not $value) {
        Write-Host "ERROR: $key missing" -ForegroundColor Red
        return
    }

    [Environment]::SetEnvironmentVariable($key, $value, "Process")
}

if (Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Port 8001 already occupied. Check existing backend." -ForegroundColor Yellow
    return
}

Write-Host "Starting RHD Backend..." -ForegroundColor Green

& ".\.venv\Scripts\python.exe" -m uvicorn backend.main:app --port 8001
