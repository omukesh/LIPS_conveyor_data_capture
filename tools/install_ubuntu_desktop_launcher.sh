#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$HOME/.local/share/applications"
APP_FILE="$APP_DIR/conveyor-recorder.desktop"
STOP_APP_FILE="$APP_DIR/conveyor-recorder-stop.desktop"
DESKTOP_DIR="${XDG_DESKTOP_DIR:-$(xdg-user-dir DESKTOP 2>/dev/null || printf '%s' "$HOME/Desktop")}"

mkdir -p "$APP_DIR"
chmod +x "$PROJECT_ROOT/tools/run_ubuntu.sh"
cat > "$APP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Conveyor Recorder
Comment=Start the conveyor capture dashboard
Exec=$PROJECT_ROOT/tools/run_ubuntu.sh
Path=$PROJECT_ROOT
Terminal=true
Categories=Utility;
EOF
chmod +x "$APP_FILE"

cat > "$STOP_APP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Stop Conveyor Recorder
Comment=Safely stop recording and release the camera
Exec=$PROJECT_ROOT/tools/stop_ubuntu.sh
Path=$PROJECT_ROOT
Terminal=true
Categories=Utility;
EOF
chmod +x "$STOP_APP_FILE"

if [[ -d "$DESKTOP_DIR" ]]; then
    cp "$APP_FILE" "$DESKTOP_DIR/conveyor-recorder.desktop"
    chmod +x "$DESKTOP_DIR/conveyor-recorder.desktop"
    cp "$STOP_APP_FILE" "$DESKTOP_DIR/conveyor-recorder-stop.desktop"
    chmod +x "$DESKTOP_DIR/conveyor-recorder-stop.desktop"
    echo "Desktop launcher created at $DESKTOP_DIR/conveyor-recorder.desktop"
    echo "Desktop stop icon created at $DESKTOP_DIR/conveyor-recorder-stop.desktop"
else
    echo "Application launcher created at $APP_FILE"
    echo "Application stop launcher created at $STOP_APP_FILE"
fi
