@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "CONFIG=%PROJECT_ROOT%config\site.yaml"
set "PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Project virtual environment not found.
    echo Run: powershell -ExecutionPolicy Bypass -File "tools\setup_windows.ps1"
    pause
    exit /b 1
)
if not exist "%CONFIG%" (
    echo Windows site config not found: "%CONFIG%"
    echo Run: powershell -ExecutionPolicy Bypass -File "tools\setup_windows.ps1"
    pause
    exit /b 1
)

cd /d "%PROJECT_ROOT%"
"%PYTHON%" -c "import sys; assert sys.version_info[:2] == (3, 13), 'Windows capture requires Python 3.13'"
if errorlevel 1 (
    echo Project .venv must use 64-bit Python 3.13. Rerun tools\setup_windows.ps1.
    pause
    exit /b 1
)
powershell -NoProfile -Command "$s=try { Invoke-RestMethod -Uri 'http://127.0.0.1:8080/api/status' -TimeoutSec 2 } catch { $null }; if ($null -eq $s) { exit 1 }; if (($s.supported_modes -contains 'automatic') -and ($s.supported_modes -contains 'manual')) { exit 0 } else { exit 2 }"
set "DASHBOARD_CHECK=%ERRORLEVEL%"
if "%DASHBOARD_CHECK%"=="0" (
    echo Conveyor Recorder is already running on http://127.0.0.1:8080. Opening the existing dashboard.
    start "" "http://127.0.0.1:8080"
    exit /b 0
)
if "%DASHBOARD_CHECK%"=="2" (
    echo An older Conveyor Recorder is answering on port 8080 and does not advertise Automatic/Manual mode support.
    echo Stop that old instance from its original terminal with Ctrl+C, then rerun this launcher.
    pause
    exit /b 1
)
powershell -NoProfile -Command "$listener = Get-NetTCPConnection -State Listen -LocalPort 8080 -ErrorAction SilentlyContinue; if ($listener) { exit 0 } else { exit 1 }"
if not errorlevel 1 (
    echo Port 8080 is already in use, but no Conveyor Recorder dashboard answered its status request.
    echo Not starting another camera process. Identify the port owner or change dashboard.port in config\site.yaml.
    pause
    exit /b 1
)
"%PYTHON%" run.py --config "%CONFIG%" --open-dashboard
if errorlevel 1 (
    echo Conveyor Recorder exited with an error.
    pause
)
