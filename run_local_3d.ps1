param(
    [string]$Colmap = $env:SF_COLMAP_BIN,
    [string]$OpenMvs = $env:SF_OPENMVS_BIN,
    [int]$Port = 8021
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Colmap) { $env:SF_COLMAP_BIN = (Resolve-Path -LiteralPath $Colmap).Path }
if (-not $OpenMvs -and (Test-Path -LiteralPath 'data/tools/openmvs')) { $OpenMvs = 'data/tools/openmvs' }
if ($OpenMvs) { $env:SF_OPENMVS_BIN = (Resolve-Path -LiteralPath $OpenMvs).Path }
$env:SF_RECONSTRUCTION_BACKEND = 'local'
python -c "from app.local_reconstruction import executables; executables()"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
