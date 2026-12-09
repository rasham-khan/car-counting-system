@echo off
setlocal
title First-Time Setup - Car Counting System
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup-For-New-PC.ps1"
if errorlevel 1 (
    echo.
    echo Setup did not finish. Read SETUP-LOG.txt in this folder for details.
    echo If setup stopped during a download, check your internet connection and run this file again.
    pause
    exit /b 1
)
echo.
echo Setup is complete. Use the new desktop shortcut: Car Counting System.
pause
exit /b 0
