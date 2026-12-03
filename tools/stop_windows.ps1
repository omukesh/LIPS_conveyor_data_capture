$ErrorActionPreference = "Stop"
$uri = "http://127.0.0.1:8080/api/control"

try {
    $result = Invoke-RestMethod -Uri $uri -Method Post -ContentType "application/json" -Body '{"shutdown_application":true}' -TimeoutSec 5
    if ($result.message -ne "Application is shutting down safely") {
        throw "The server did not acknowledge application shutdown. It may be running code from before the Stop application feature; restart it with run_windows.bat and retry."
    }
    Write-Output $result.message
} catch {
    throw "Could not request a verified safe shutdown from the recorder at $uri. $($_.Exception.Message)"
}

$statusUri = "http://127.0.0.1:8080/api/status"
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    try {
        Invoke-RestMethod -Uri $statusUri -TimeoutSec 1 | Out-Null
        Start-Sleep -Seconds 1
    } catch {
        Write-Output "Conveyor Recorder stopped; camera should be released."
        exit 0
    }
}

throw "Shutdown was acknowledged, but the dashboard still responds after 30 seconds."
