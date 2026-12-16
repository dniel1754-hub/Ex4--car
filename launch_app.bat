@echo off
cd /d "%~dp0"
set "PYEXE=%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo ========================================================
echo   Autonomous FPV RC Car — SIMULATOR MODE
echo   Waiting for server to initialize... browser will open automatically!
echo ========================================================
"%PYEXE%" start.py --source sim --track course_mat --open
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error. Press any key to close.
    pause
)
