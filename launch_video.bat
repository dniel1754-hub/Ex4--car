@echo off
cd /d "%~dp0"
set "PYEXE=%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo Launching Real Course Mat Video Overlay - Press Q in the video window to quit...
"%PYEXE%" run_video.py --input videos/2026110811251900.mp4 --show --realtime
echo.
pause
