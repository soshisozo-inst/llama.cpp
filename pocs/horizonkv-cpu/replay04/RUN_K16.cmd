@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
where python.exe >nul 2>nul
if not errorlevel 1 (
  python -u launcher.py
) else (
  py -3 -u launcher.py
)
echo.
pause
