@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.runtime\pythonw.exe" (
    echo First-time setup is needed. Starting setup now...
    call "%~dp0Setup-For-New-PC.bat"
    if errorlevel 1 exit /b 1
)
if not exist "%~dp0Yolo-Weights\yolo11m.pt" (
    echo The AI model is missing. Starting setup to download it...
    call "%~dp0Setup-For-New-PC.bat"
    if errorlevel 1 exit /b 1
)
start "Car Counting System" "%~dp0.runtime\pythonw.exe" "%~dp0app.py"
exit /b 0
