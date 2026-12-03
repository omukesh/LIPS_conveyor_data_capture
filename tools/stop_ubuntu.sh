#!/usr/bin/env bash
set -euo pipefail

URL="${CONVEYOR_DASHBOARD_URL:-http://127.0.0.1:8080/api/control}"
if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to request safe shutdown." >&2
    exit 1
fi

if ! response="$(curl --fail --silent --show-error --max-time 5 \
    -H 'Content-Type: application/json' \
    -d '{"shutdown_application":true}' \
    "$URL")"; then
    echo "Could not request safe shutdown at $URL. Check whether the recorder is running." >&2
    exit 1
fi
printf '%s\n' "$response"
if [[ "$response" != *"Application is shutting down safely"* ]]; then
    echo "The server did not acknowledge application shutdown. It may be running code from before the Stop application feature; restart it with tools/run_ubuntu.sh and retry." >&2
    exit 1
fi

for _ in {1..30}; do
    if ! curl --fail --silent --max-time 1 "${URL%/api/control}/api/status" >/dev/null 2>&1; then
        echo "Conveyor Recorder stopped; camera should be released."
        exit 0
    fi
    sleep 1
done

echo "Shutdown was acknowledged, but the dashboard is still responding after 30 seconds." >&2
exit 1
