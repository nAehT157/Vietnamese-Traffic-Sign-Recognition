@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong VN-TSR Web Portal & RESTful API tai http://127.0.0.1:5050 ...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" backend\main.py
) else (
    python backend\main.py
)
pause
