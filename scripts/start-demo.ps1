$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
Write-Host "Starting Vietnamese Traffic Sign Recognition Portal at http://127.0.0.1:5050 ..." -ForegroundColor Green
& "$ProjectRoot\.venv\Scripts\python.exe" "$ProjectRoot\backend\main.py"
