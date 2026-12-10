param(
    [string]$VenvPython = ".venv\Scripts\python.exe",
    [string]$OutputDir = "build\python-runtime"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment Python not found at $VenvPython"
}

$basePrefix = & $VenvPython -c "import sys; print(sys.base_prefix)"
if (-not $basePrefix -or -not (Test-Path $basePrefix)) {
    throw "Could not resolve base Python prefix from $VenvPython"
}

$sitePackages = Join-Path (Split-Path (Split-Path $VenvPython -Parent) -Parent) "Lib\site-packages"
if (-not (Test-Path $sitePackages)) {
    throw "Site-packages not found at $sitePackages"
}

if (Test-Path $OutputDir) {
    Remove-Item -Path $OutputDir -Recurse -Force
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null

Write-Host "Copying base Python runtime from $basePrefix to $OutputDir..."
$null = robocopy $basePrefix $OutputDir /E /XD __pycache__ tcl tk include Scripts /XF *.pdb
if ($LASTEXITCODE -ge 8) {
    throw "robocopy base Python failed with exit code $LASTEXITCODE"
}

$targetSitePackages = Join-Path $OutputDir "Lib\site-packages"
New-Item -ItemType Directory -Path $targetSitePackages -Force | Out-Null

Write-Host "Copying installed dependencies from $sitePackages..."
$null = robocopy $sitePackages $targetSitePackages /E /XD __pycache__ /XF *.pdb
if ($LASTEXITCODE -ge 8) {
    throw "robocopy site-packages failed with exit code $LASTEXITCODE"
}

$bundledPython = Join-Path $OutputDir "python.exe"
if (-not (Test-Path $bundledPython)) {
    throw "Bundled python.exe was not created at $bundledPython"
}

Write-Host "Verifying bundled Python runtime..."
& $bundledPython -c "import fastapi, uvicorn, chromadb, pymupdf, docx, PIL, backend.app.main; print('BUNDLED_PYTHON_OK')"
if ($LASTEXITCODE -ne 0) {
    throw "Bundled Python verification failed"
}
