param([string]$Python = "python", [string]$Output = "dist")
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    & $Python -m pip install pyinstaller pyyaml pywin32
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
    & $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name BioCompute-Control-Center --distpath $Output --hidden-import yaml --hidden-import win32com.client tools/control_center.py
    if ($LASTEXITCODE -ne 0) { throw "Control Center packaging failed" }
    & $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name BioCompute-Control-Center-Extended --distpath $Output --hidden-import yaml --hidden-import win32com.client tools/control_center_extended.py
    if ($LASTEXITCODE -ne 0) { throw "Extended Control Center packaging failed" }
} finally { Pop-Location }
