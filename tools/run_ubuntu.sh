#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$PROJECT_ROOT/config/ubuntu.yaml}"

if [[ -n "${CONVEYOR_PYTHON:-}" ]]; then
    PYTHON="$CONVEYOR_PYTHON"
elif [[ -x "$HOME/PycharmProjects/focus_algos/cv_venv/bin/python" ]]; then
    PYTHON="$HOME/PycharmProjects/focus_algos/cv_venv/bin/python"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
else
    PYTHON="$(command -v python3 || true)"
fi

if [[ -z "$PYTHON" || ! -x "$PYTHON" ]]; then
    echo "Python 3 was not found. Set CONVEYOR_PYTHON to the project's Python executable." >&2
    exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "Ubuntu site config not found: $CONFIG" >&2
    echo "Copy config/ubuntu.yaml.example to config/ubuntu.yaml and set camera.realsense_bin to the SDK library folder." >&2
    exit 1
fi

cd "$PROJECT_ROOT"
if command -v curl >/dev/null 2>&1; then
    if curl --fail --silent --show-error --max-time 1 http://127.0.0.1:8080/api/status >/dev/null 2>&1; then
        echo "Conveyor Recorder is already running on http://127.0.0.1:8080; not starting a second camera process."
        if command -v xdg-open >/dev/null 2>&1; then
            xdg-open http://127.0.0.1:8080 >/dev/null 2>&1 &
        fi
        exit 0
    fi
fi
if command -v ss >/dev/null 2>&1 && ss -ltn | grep -qE '(^|[[:space:]])[^[:space:]]*:8080[[:space:]]'; then
    echo "Port 8080 is already in use, but no Conveyor Recorder dashboard answered its status request." >&2
    echo "Not starting another camera process. Identify the port owner or change dashboard.port in config/ubuntu.yaml." >&2
    exit 1
fi
exec "$PYTHON" run.py --config "$CONFIG" --open-dashboard
