$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
Write-Host "Starting Vietnamese Traffic Sign Recognition Portal at http://127.0.0.1:5050 ..." -ForegroundColor Green
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    & $VenvPython "$ProjectRoot\backend\main.py"
} else {
    python "$ProjectRoot\backend\main.py"
}
