@echo off
cd /d "%~dp0"
set "PYEXE=%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo ========================================================
echo   Autonomous FPV RC Car — REAL CAR MODE (172.16.11.1)
echo   Make sure your PC is connected to the RC Car WiFi!
echo   Browser will open automatically once server is ready...
echo ========================================================
"%PYEXE%" start.py --source car --open
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error. Press any key to close.
    pause
)
