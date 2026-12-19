# The one front door to this repo (see smf\__init__.py). Always uses this repo's own .venv, whatever Python is on PATH.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "smf: no virtual environment at $root\.venv"
    Write-Host "Create it once:  python -m venv .venv   then   .venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 2
}
Push-Location $root
try {
    & $python -m smf @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
