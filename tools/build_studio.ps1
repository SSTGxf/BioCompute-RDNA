param([string]$Python = "python", [string]$Output = "dist", [Parameter(Mandatory = $true)][string]$Native)
# One-folder PyInstaller build of BioCompute Studio. -Native must contain biocompute.dll and
# biocompute_lm.exe from a platform build (e.g. build\platform\Release).
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $Native = (Resolve-Path $Native).Path
    foreach ($f in @("biocompute.dll", "biocompute_lm.exe")) {
        if (-not (Test-Path (Join-Path $Native $f))) { throw "Missing $f in $Native" }
    }
    & $Python -m pip install pyinstaller pyyaml
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
    & $Python -m PyInstaller --noconfirm --clean --onedir --windowed --name BioCompute-Studio --distpath $Output `
        --paths tools/studio --paths platform/python --hidden-import yaml --hidden-import studio_core `
        --collect-submodules biocompute `
        --add-data "platform/python/biocompute;biocompute" `
        tools/studio/biocompute_studio.py
    if ($LASTEXITCODE -ne 0) { throw "Studio packaging failed" }
    $Dest = Join-Path $Output "BioCompute-Studio"
    Copy-Item (Join-Path $Native "biocompute.dll") $Dest -Force
    Copy-Item (Join-Path $Native "biocompute_lm.exe") $Dest -Force
    Get-ChildItem $Native -Filter "*.dll" | Where-Object { $_.Name -ne "biocompute.dll" } |
        ForEach-Object { Copy-Item $_.FullName $Dest -Force }
    if (Test-Path "tools/control_center.py") { Copy-Item "tools/control_center.py" $Dest -Force }
    Write-Host "BioCompute Studio written to $Dest"
} finally { Pop-Location }
