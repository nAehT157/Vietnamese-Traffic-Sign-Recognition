# ============================================================================
# Train YOLOv8s 82 lớp trên bộ external_train (Hugging Face, 82 classes)
#
# Cách chạy:
#   powershell -ExecutionPolicy Bypass -File scripts\train_82.ps1
# ============================================================================

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Data = Join-Path $Root "preprocessing_output\data_82.yaml"
$Log = Join-Path $Root "training_82.log"

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:CUDA_VISIBLE_DEVICES = "0"

if (-not (Test-Path $Python)) { throw "Không tìm thấy Python venv" }
if (-not (Test-Path $Data)) { throw "Không tìm thấy $Data" }

$running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*train_yolo_focal.py*" })
if ($running.Count -gt 0) {
    Write-Host "Đã có training đang chạy. Dừng."
    exit 1
}

Write-Host "GPU:"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

$utf8 = New-Object System.Text.UTF8Encoding($false)
$writer = New-Object System.IO.StreamWriter($Log, $false, $utf8)
$writer.AutoFlush = $true
$writer.WriteLine("===== TRAIN 82 CLASSES $(Get-Date -Format o) =====")
$writer.WriteLine("Data: $Data")
$writer.Dispose()

& $Python "scripts\train_yolo_focal.py" `
    --data $Data `
    --base-model yolov8s.pt `
    --epochs 60 `
    --batch 8 `
    --workers 2 `
    --lr0 0.01 `
    --focal-gamma 1.5 `
    --max-class-weight 4.0 `
    --patience 20 `
    --name vn_traffic_yolov8s_82 2>&1 |
    ForEach-Object {
        Write-Host $_
        [System.IO.File]::AppendAllText($Log, "$_`r`n", $utf8)
    }

$code = $LASTEXITCODE
[System.IO.File]::AppendAllText($Log, "===== END exit=$code $(Get-Date -Format o) =====`r`n", $utf8)
exit $code
