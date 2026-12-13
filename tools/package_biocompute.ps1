param([string]$Build = "build", [string]$Output = "package", [string]$Python = "python")
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    cmake -S . -B $Build
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
    cmake --build $Build --config Release
    if ($LASTEXITCODE -ne 0) { throw "Native build failed" }
    & "$PSScriptRoot/build_control_center.ps1" -Python $Python -Output dist
    $native = Join-Path $Build "Release"
    if (-not (Test-Path $native)) { $native = $Build }
    New-Item -ItemType Directory -Force $Output | Out-Null
    foreach ($name in @("biocompute_apex_v2","biocompute_apex","biocompute_info","biocompute_tune","biocompute_apex_matrix","biocompute_apex_matrix_low")) {
        Copy-Item (Join-Path $native "$name.exe") $Output -Force
    }
    Copy-Item (Join-Path $Build "*.spv") $Output -Force
    Copy-Item "dist/BioCompute-Control-Center.exe" $Output -Force
    Copy-Item "docs/BIOCOMPUTE-V0941.md" $Output -Force
    Copy-Item "docs/BIOCOMPUTE-V095-DEV.md" $Output -Force
    Copy-Item "docs/BIOCOMPUTE-V0951-RDNA4.md" $Output -Force
    Copy-Item "docs/BIOCOMPUTE-V096.md" $Output -Force
    Write-Host "Package: $Output (select this folder as Build/shader directory)"
} finally { Pop-Location }
