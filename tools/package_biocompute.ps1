param([string]$Build = "build", [string]$Output = "package", [string]$Python = "python", [switch]$SkipControlCenter, [switch]$SkipConfigure, [switch]$Zip)
# Assembles the BioCompute v0.9.7 / Apex Tech V3 Windows hardware-test package:
# Control Center, native executables, compiled SPIR-V, Python tools and tests, docs and the
# single test entry point run_apex_v3_hardware_tests.ps1. Nothing here changes GPU settings.
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    if (-not $SkipConfigure) {
        cmake -S . -B $Build
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
    }
    cmake --build $Build --config Release
    if ($LASTEXITCODE -ne 0) { throw "Native build failed" }
    if (-not $SkipControlCenter) { & "$PSScriptRoot/build_control_center.ps1" -Python $Python -Output dist }
    $native = Join-Path $Build "Release"
    if (-not (Test-Path $native)) { $native = $Build }
    New-Item -ItemType Directory -Force $Output | Out-Null
    $suffix = if ($IsLinux -or $IsMacOS) { "" } else { ".exe" }
    foreach ($name in @("biocompute_apex_v2","biocompute_apex_v3_gemm","biocompute_v22_kernel_test","biocompute_apex","biocompute_info","biocompute_tune","biocompute_apex_matrix","biocompute_apex_matrix_low")) {
        $path = Join-Path $native "$name$suffix"
        if (Test-Path $path) { Copy-Item $path $Output -Force } else { Write-Warning "Not built: $name" }
    }
    Copy-Item (Join-Path $Build "*.spv") $Output -Force
    if (-not (Test-Path (Join-Path $Output "apex_v3_optimizer.spv"))) { throw "Apex V3 shaders missing from build" }
    if (-not $SkipControlCenter) { Copy-Item "dist/BioCompute-Control-Center.exe" $Output -Force }
    $tools = Join-Path $Output "tools"; $tests = Join-Path $Output "tests"; $docs = Join-Path $Output "docs"
    New-Item -ItemType Directory -Force $tools, $tests, $docs | Out-Null
    foreach ($file in @("biocompute_cli.py","compare_v095.py","apex_profile_report.py","catalyst_adapter.py","endurance_report.py","run_apex_v3_hardware_tests.ps1")) { Copy-Item (Join-Path "tools" $file) $tools -Force }
    foreach ($file in @("test_apex_v3.py","test_apex_v095.py","test_apex_v2_resume.py","test_native_integration.py")) { Copy-Item (Join-Path "tests" $file) $tests -Force }
    foreach ($file in @("BIOCOMPUTE-V097.md","BIOCOMPUTE-V096.md","BIOCOMPUTE-V095-DEV.md","BIOCOMPUTE-V0951-RDNA4.md","BIOCOMPUTE-V0941.md")) { Copy-Item (Join-Path "docs" $file) $docs -Force }
    Copy-Item "CHANGELOG.md" $Output -Force
    New-Item -ItemType Directory -Force (Join-Path $Output "shaders") | Out-Null
    Copy-Item "shaders/apex_v3_gemm.comp" (Join-Path $Output "shaders") -Force  # source for catalyst_adapter.py sweeps
    # Trace every report to exact source.
    $commit = (git rev-parse HEAD 2>$null)
    $dirty = (git status --porcelain 2>$null)
    if (-not $commit) { $commit = "unknown" }
    Set-Content -Path (Join-Path $Output "SOURCE_COMMIT.txt") -Value ($commit + $(if ($dirty) { " (uncommitted changes)" } else { "" })) -Encoding ASCII
    @"
BioCompute v0.9.7 / Apex Tech V3 hardware-test package

1. Run at factory GPU settings. Nothing in this package changes clocks, voltage, power or drivers.
2. Quick check (kernels, regression, Sinclair GEMM benchmark):
     powershell -ExecutionPolicy Bypass -File tools\run_apex_v3_hardware_tests.ps1
3. Matched Sinclair training, V2.2 full control vs Apex V3 (100 steps first):
     powershell -ExecutionPolicy Bypass -File tools\run_apex_v3_hardware_tests.ps1 -Train train.u32 -Val val.u32 -Settings sinclair-settings.json -Steps 100 -Experiments full,tuned -StockAttested
4. Send back the evidence folder it prints (report.json and logs).

Requires: AMD driver with Vulkan, Python 3.10+ for the regression and training steps.
See docs\BIOCOMPUTE-V097.md for details and limitations.
"@ | Set-Content -Path (Join-Path $Output "README-HARDWARE-TEST.txt") -Encoding UTF8
    if ($Zip) { Compress-Archive -Path (Join-Path $Output "*") -DestinationPath "$Output.zip" -Force }
    Write-Host "Package: $Output (select this folder as Build/shader directory)"
} finally { Pop-Location }
