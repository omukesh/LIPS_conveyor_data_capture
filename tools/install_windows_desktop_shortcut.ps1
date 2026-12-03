$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$target = Join-Path $projectRoot "run_windows.bat"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$config = Join-Path $projectRoot "config\site.yaml"
$stopScript = Join-Path $PSScriptRoot "stop_windows.ps1"
$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "Conveyor Recorder.lnk"
$stopShortcutPath = Join-Path $desktop "Stop Conveyor Recorder.lnk"

if (-not (Test-Path $target)) {
    throw "Launcher not found: $target"
}
if (-not (Test-Path $python) -or -not (Test-Path $config)) {
    throw "Run tools\setup_windows.ps1 before installing the desktop shortcut."
}
if (-not (Test-Path $stopScript)) {
    throw "Safe-stop script not found: $stopScript"
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $env:ComSpec
$shortcut.Arguments = "/c `"$target`""
$shortcut.WorkingDirectory = $projectRoot
$shortcut.Description = "Start the conveyor recorder and dashboard"
$shortcut.Save()

$stopShortcut = $shell.CreateShortcut($stopShortcutPath)
$stopShortcut.TargetPath = (Get-Command powershell.exe).Source
$stopShortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$stopScript`""
$stopShortcut.WorkingDirectory = $projectRoot
$stopShortcut.Description = "Safely stop the conveyor recorder and close any active event"
$stopShortcut.Save()

Write-Output "Desktop start shortcut created: $shortcutPath"
Write-Output "Desktop stop shortcut created: $stopShortcutPath"
