$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
$template = Join-Path $projectRoot "config\windows_site.yaml.example"
$siteConfig = Join-Path $projectRoot "config\site.yaml"

if (-not (Test-Path $template)) {
    throw "Windows config template not found: $template"
}

$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    $pythonCommand = $pyLauncher.Source
    $pythonArgs = @("-3.13")
} else {
    $pythonCommand = (Get-Command python -ErrorAction Stop).Source
    $pythonArgs = @()
}

& $pythonCommand @pythonArgs -c "import sys; assert sys.version_info[:2] == (3, 13), 'Python 3.13 is required'; assert sys.maxsize > 2**32, '64-bit Python is required'"
if ($LASTEXITCODE -ne 0) {
    throw "Install 64-bit Python 3.13 and rerun this script."
}

if (-not (Test-Path $venvPython)) {
    & $pythonCommand @pythonArgs -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the project-local virtual environment at $venv"
    }
}

& $venvPython -c "import sys; assert sys.version_info[:2] == (3, 13), f'project .venv uses Python {sys.version_info.major}.{sys.version_info.minor}; Python 3.13 is required'"
if ($LASTEXITCODE -ne 0) {
    throw "The existing project .venv is not Python 3.13. Preserve or rename it, then rerun setup to create a Python 3.13 environment."
}

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Could not upgrade pip in the project virtual environment."
}

& $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) {
    throw "Could not install CPU-only PyTorch."
}

& $venvPython -m pip install -r (Join-Path $projectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Could not install requirements.txt."
}

# OpenCV's FFmpeg backend encodes avc1 (H.264) with Cisco's OpenH264 DLL. The version must match the
# one the installed opencv-python was built against (its error message names the file it wants).
$openh264Version = "2.7.0"
$openh264Name = "openh264-$openh264Version-win64.dll"
$openh264Dll = Join-Path $venv "Scripts\$openh264Name"
if (-not (Test-Path $openh264Dll)) {
    $archive = Join-Path $env:TEMP "$openh264Name.bz2"
    Invoke-WebRequest -Uri "http://ciscobinary.openh264.org/$openh264Name.bz2" -OutFile $archive -UseBasicParsing
    $tempDll = Join-Path $env:TEMP $openh264Name
    & $venvPython -I -c "import bz2, sys; open(sys.argv[2], 'wb').write(bz2.open(sys.argv[1]).read())" $archive $tempDll
    if ($LASTEXITCODE -ne 0) {
        throw "Could not decompress $archive"
    }
    $signature = Get-AuthenticodeSignature $tempDll
    if ($signature.Status -ne "Valid" -or $signature.SignerCertificate.Subject -notlike '*O="CISCO SYSTEMS, INC."*') {
        Remove-Item $tempDll, $archive -Force
        throw "Downloaded $openh264Name is not validly signed by Cisco; not installing it."
    }
    Move-Item $tempDll $openh264Dll -Force
    Remove-Item $archive -Force
}

& $venvPython (Join-Path $projectRoot "tools\check_video_codecs.py") --config $template
if ($LASTEXITCODE -ne 0) {
    throw "No configured MP4 codec could write and read a test clip. Resolve the OpenCV codec issue before recording."
}

$sdkDefault = "C:\Users\HP\Downloads\AE450_SDK_2.43.0_4_py36m_win64\AE450_SDK_2.43.0_4_py36m_win64"
$sdkSearchRoot = Read-Host "SDK folder to search for realsense2.dll [$sdkDefault]"
if ([string]::IsNullOrWhiteSpace($sdkSearchRoot)) {
    $sdkSearchRoot = $sdkDefault
}
if (-not (Test-Path $sdkSearchRoot -PathType Container)) {
    throw "SDK folder not found: '$sdkSearchRoot'. Install/extract the licensed LIPSedge SDK or enter its location."
}

$sdkDll = Get-ChildItem -Path $sdkSearchRoot -Filter "realsense2.dll" -File -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $sdkDll) {
    throw "realsense2.dll was not found under '$sdkSearchRoot'. Install/extract the SDK or enter its correct root folder."
}

$sdkPath = $sdkDll.Directory.FullName.Replace("\", "/")
$yaml = Get-Content $template -Raw
$yaml = $yaml.Replace('realsense_bin: "vendor/LIPSedge/bin"', "realsense_bin: `"$sdkPath`"")
[System.IO.File]::WriteAllText($siteConfig, $yaml, (New-Object System.Text.UTF8Encoding -ArgumentList $false))

foreach ($directory in @("data\Recording", "data\state", "data\calibration", "data\exports", "data\logs")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot $directory) | Out-Null
}

$shortcutInstaller = Join-Path $PSScriptRoot "install_windows_desktop_shortcut.ps1"
& $shortcutInstaller
if ($LASTEXITCODE -ne 0) {
    throw "Setup completed, but creating the desktop shortcuts failed. Rerun tools\install_windows_desktop_shortcut.ps1."
}

Write-Output "Setup complete."
Write-Output "Project Python: $venvPython"
Write-Output "Site config: $siteConfig"
Write-Output "Camera SDK DLL: $(Join-Path $sdkPath 'realsense2.dll')"
Write-Output "Desktop start and safe-stop shortcuts are installed."
Write-Output "Next: run run_windows.bat, then use the dashboard at http://127.0.0.1:8080."
