$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ApiRoot = Join-Path $RepoRoot "apps\api"
$Python = Join-Path $ApiRoot ".venv314\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment Python not found: $Python"
}

Push-Location $ApiRoot

try {
    Write-Host "Starting MADHU notification worker..."
    & $Python -m app.workers.notification_worker
    $WorkerExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $WorkerExitCode
