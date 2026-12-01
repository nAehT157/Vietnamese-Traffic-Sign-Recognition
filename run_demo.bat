@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong VN-TSR Web Portal & RESTful API tai http://127.0.0.1:5050 ...
".venv\Scripts\python.exe" backend\main.py
pause

# .\.venv\Scripts\python.exe backend\main.py