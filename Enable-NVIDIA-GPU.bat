@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.runtime\python.exe" (
    echo Run Setup-For-New-PC.bat first.
    pause
    exit /b 1
)
echo Installing CUDA-enabled PyTorch for NVIDIA GPU support...
"%~dp0.runtime\python.exe" -m pip install --upgrade --force-reinstall --no-deps torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
"%~dp0.runtime\python.exe" -c "import torch,sys; print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected'); sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto failed
echo GPU support is installed. Select Auto or GPU in the app.
pause
exit /b 0
:failed
echo GPU setup failed. Confirm an NVIDIA GPU and current NVIDIA driver are installed.
echo You can still use CPU mode.
pause
exit /b 1
