$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ApiRoot = Join-Path $RepoRoot "apps\api"
$Python = Join-Path $ApiRoot ".venv314\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Baseline Python environment not found."
}

Push-Location $ApiRoot

try {
    Write-Host "Starting MADHU customer retention worker..."

    & $Python -m app.workers.customer_retention_worker

    $WorkerExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $WorkerExitCode
