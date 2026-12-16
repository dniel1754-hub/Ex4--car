@echo off
cd /d "%~dp0"
set "PYEXE=%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo Launching FPV Simulator (course_mat) - Press Q in the video window to quit...
"%PYEXE%" run_sim.py --track course_mat --duration 60 --show --realtime
echo.
pause
