"""Event-triggered RGB-D recording and box analysis for a conveyor, built for the LIPSedge AE400."""
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    # OpenCV's FFmpeg backend loads Cisco's openh264-*.dll (installed into .venv\Scripts by
    # tools\setup_windows.ps1) through the normal DLL search path. A venv's python.exe is only a
    # launcher, so that folder is not searched unless the venv is activated: add it explicitly.
    _scripts = Path(sys.prefix) / "Scripts"
    if any(_scripts.glob("openh264-*.dll")) and str(_scripts) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(_scripts) + os.pathsep + os.environ.get("PATH", "")
