$ErrorActionPreference = 'Stop'
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonHome = Join-Path $AppDir '.runtime'
$PythonExe = Join-Path $PythonHome 'python.exe'
$ModelDir = Join-Path $AppDir 'Yolo-Weights'
$ModelPath = Join-Path $ModelDir 'yolo11m.pt'
$LogPath = Join-Path $AppDir 'SETUP-LOG.txt'
$InstallerPath = Join-Path $AppDir 'python-3.13.17-amd64.exe'
$PythonInstallerUrl = 'https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe'
$CompleteMarker = Join-Path $AppDir '.first_setup_complete'
$Launcher = Join-Path $AppDir 'Start-Car-Counting-System.bat'

function Invoke-AppPython {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & $PythonExe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "A setup command failed (exit code $LASTEXITCODE): python $($Arguments -join ' ')"
    }
}

try {
    Start-Transcript -Path $LogPath -Append | Out-Null
    Write-Host 'CAR COUNTING SYSTEM - FIRST-TIME SETUP' -ForegroundColor Cyan
    Write-Host 'This installs a private Python runtime, CPU libraries, and the YOLO11m model in this folder.'
    Write-Host 'No administrator password or preinstalled Python is required.'

    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'This package requires 64-bit Windows.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $AppDir 'app.py'))) {
        throw 'app.py is missing. Extract the entire Chapter 11 folder before running setup.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $AppDir 'trackers'))) {
        throw 'The trackers folder is missing. Extract the entire Chapter 11 folder before running setup.'
    }

    New-Item -ItemType Directory -Path $ModelDir -Force | Out-Null
    if ((Test-Path -LiteralPath $CompleteMarker) -and (Test-Path -LiteralPath $PythonExe) -and (Test-Path -LiteralPath $ModelPath)) {
        Write-Host 'This computer is already set up. Checking the desktop shortcut.' -ForegroundColor Green
    } else {
        if (-not (Test-Path -LiteralPath $PythonExe)) {
            Write-Host 'Step 1 of 4: Downloading Python 3.13.17 from python.org...' -ForegroundColor Yellow
            Invoke-WebRequest -Uri $PythonInstallerUrl -OutFile $InstallerPath
            Write-Host 'Installing the private Python runtime into this folder...'
            $Arguments = "/quiet InstallAllUsers=0 TargetDir=`"$PythonHome`" Include_pip=1 Include_tcltk=1 Include_test=0 PrependPath=0 Shortcuts=0 Include_launcher=0 Include_exe=1"
            $Process = Start-Process -FilePath $InstallerPath -ArgumentList $Arguments -Wait -PassThru
            if (($Process.ExitCode -ne 0) -and ($Process.ExitCode -ne 3010)) {
                throw "Python setup returned exit code $($Process.ExitCode)."
            }
            if (-not (Test-Path -LiteralPath $PythonExe)) {
                throw 'Python installer finished but python.exe was not found in the local runtime folder.'
            }
        } else {
            Write-Host 'Step 1 of 4: Private Python runtime is already installed.' -ForegroundColor Green
        }

        Write-Host 'Step 2 of 4: Installing CPU version of PyTorch...' -ForegroundColor Yellow
        Invoke-AppPython -Arguments @('-m', 'pip', 'install', '--upgrade', 'pip')
        Invoke-AppPython -Arguments @('-m', 'pip', 'install', 'torch', 'torchvision', '--index-url', 'https://download.pytorch.org/whl/cpu')

        Write-Host 'Step 3 of 4: Installing the car counting application libraries...' -ForegroundColor Yellow
        Invoke-AppPython -Arguments @('-m', 'pip', 'install', '-r', (Join-Path $AppDir 'requirements.txt'))

        if (-not (Test-Path -LiteralPath $ModelPath)) {
            Write-Host 'Step 4 of 4: Downloading the YOLO11m car detection model...' -ForegroundColor Yellow
            Push-Location $ModelDir
            try {
                Invoke-AppPython -Arguments @('-c', "from ultralytics import YOLO; YOLO('yolo11m.pt')")
            } finally {
                Pop-Location
            }
        } else {
            Write-Host 'Step 4 of 4: YOLO11m model is already present.' -ForegroundColor Green
        }

        if (-not (Test-Path -LiteralPath $ModelPath)) {
            throw 'The model download did not create Yolo-Weights\yolo11m.pt. Check internet access and try setup again.'
        }
        Set-Content -LiteralPath $CompleteMarker -Value (Get-Date -Format o) -Encoding ASCII
    }

    $Desktop = [Environment]::GetFolderPath('Desktop')
    if ($Desktop -and (Test-Path -LiteralPath $Launcher)) {
        $ShortcutPath = Join-Path $Desktop 'Car Counting System.lnk'
        $Shell = New-Object -ComObject WScript.Shell
        $Shortcut = $Shell.CreateShortcut($ShortcutPath)
        $Shortcut.TargetPath = $Launcher
        $Shortcut.WorkingDirectory = $AppDir
        $Shortcut.Description = 'Open the Multi-Road AI Car Counting System'
        $Shortcut.Save()
        Write-Host "Desktop shortcut created: $ShortcutPath" -ForegroundColor Green
    }

    if (Test-Path -LiteralPath $InstallerPath) {
        Remove-Item -LiteralPath $InstallerPath -Force
    }
    Write-Host ''
    Write-Host 'SETUP COMPLETE. Double-click the desktop shortcut to open the app.' -ForegroundColor Green
    Write-Host 'First-time downloads require internet. Later runs do not need internet unless you choose another model.'
    Stop-Transcript | Out-Null
    exit 0
} catch {
    Write-Host ''
    Write-Host "SETUP FAILED: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Setup log: $LogPath"
    try { Stop-Transcript | Out-Null } catch { }
    exit 1
}
