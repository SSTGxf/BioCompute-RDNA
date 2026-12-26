param([string]$Build = "build", [string]$Output = "package", [string]$Python = "python", [switch]$SkipControlCenter, [switch]$SkipConfigure, [switch]$Zip)
# Assembles the BioCompute v0.9.7.1 / Apex Tech V3.1 Windows hardware-test package:
# Control Center, native executables, compiled SPIR-V, Python tools and tests, docs and the
# single test entry point run_apex_v31_hardware_tests.ps1. Nothing here changes GPU settings.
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
    foreach ($file in @("biocompute_cli.py","compare_v095.py","apex_profile_report.py","catalyst_adapter.py","apex_compiler.py","sinclair_benchmark.py","endurance_report.py","run_apex_v31_hardware_tests.ps1","run_apex_v3_hardware_tests.ps1")) { Copy-Item (Join-Path "tools" $file) $tools -Force }
    foreach ($file in @("test_apex_v31.py","test_apex_compiler.py","test_apex_v3.py","test_apex_v095.py","test_apex_v2_resume.py","test_native_integration.py")) { Copy-Item (Join-Path "tests" $file) $tests -Force }
    foreach ($file in @("BIOCOMPUTE-V0971.md","BIOCOMPUTE-V097.md","BIOCOMPUTE-V096.md","BIOCOMPUTE-V095-DEV.md","BIOCOMPUTE-V0951-RDNA4.md","BIOCOMPUTE-V0941.md")) { Copy-Item (Join-Path "docs" $file) $docs -Force }
    Copy-Item "CHANGELOG.md" $Output -Force
    New-Item -ItemType Directory -Force (Join-Path $Output "shaders") | Out-Null
    # Shader sources for catalyst_adapter.py sweeps and apex_compiler.py; glslc bundled so the
    # operator does not need the Vulkan SDK (glslc is Apache-2.0, part of the LunarG SDK).
    foreach ($file in @("apex_v3_gemm.comp","apex_v31_gemm_f16.comp")) { Copy-Item (Join-Path "shaders" $file) (Join-Path $Output "shaders") -Force }
    $glslc = $null
    if ($env:VULKAN_SDK) { foreach ($c in @((Join-Path $env:VULKAN_SDK "Bin/glslc.exe"), (Join-Path $env:VULKAN_SDK "bin/glslc"))) { if (Test-Path $c) { $glslc = $c; break } } }
    if (-not $glslc) { $cmd = Get-Command glslc -ErrorAction SilentlyContinue; if ($cmd) { $glslc = $cmd.Source } }
    if ($glslc) { Copy-Item $glslc $tools -Force } else { Write-Warning "glslc not found; hardware tuning and the compiler will need the Vulkan SDK" }
    # Trace every report to exact source.
    $commit = (git rev-parse HEAD 2>$null)
    # Tracked changes only: build outputs (build/, dist/, package/) are not source changes.
    $dirty = (git status --porcelain --untracked-files=no 2>$null)
    if (-not $commit) { $commit = "unknown" }
    Set-Content -Path (Join-Path $Output "SOURCE_COMMIT.txt") -Value ($commit + $(if ($dirty) { " (uncommitted changes)" } else { "" })) -Encoding ASCII
    $cache = Join-Path $Build "CMakeCache.txt"; $info = @("version=0.9.7.1", "apex=V3.1")
    if (Test-Path $cache) { foreach ($k in @("CMAKE_BUILD_TYPE","CMAKE_GENERATOR","CMAKE_CXX_COMPILER","CMAKE_CXX_COMPILER_VERSION","Vulkan_GLSLC_EXECUTABLE","Vulkan_LIBRARY")) { $m = Select-String -Path $cache -Pattern "^$($k):[A-Z]+=(.*)$" | Select-Object -First 1; if ($m) { $info += "$k=$($m.Matches[0].Groups[1].Value)" } } }
    $info += "config=Release"
    if ($glslc) { $info += "glslc=" + ((& $glslc --version 2>$null | Select-Object -First 1) -join "") }
    $info += "packaged_at=" + (Get-Date).ToString("o")
    Set-Content -Path (Join-Path $Output "BUILD_INFO.txt") -Value $info -Encoding ASCII
    @"
BioCompute v0.9.7.1 / Apex Tech V3.1 hardware-test package

1. Run at factory GPU settings. Nothing in this package changes clocks, voltage, fans, power or drivers.
2. From this folder, run ONE command (about 20-40 minutes on an RX 5700 XT):
     powershell -ExecutionPolicy Bypass -File tools\run_apex_v31_hardware_tests.ps1 -StockAttested
   (omit -StockAttested if clocks or power limits are not at factory settings)
3. Send back the apex-v31-evidence-<time>.zip it prints.

Optional: add -Train train.u32 -Val val.u32 for real-corpus training, or -Tune for the Catalyst
hardware sweep (adds an Adaptive arm; can take hours). Longer Sinclair runs need a passed 100-step
summary: -SinclairSteps 1000 -RequirePassed <previous evidence>\sinclair_synthetic\summary.json

Requires: AMD driver with Vulkan and Python 3.10+. Watch GPU temperature yourself; the script
does not read sensors. See docs\BIOCOMPUTE-V0971.md for details and limitations.
"@ | Set-Content -Path (Join-Path $Output "README-HARDWARE-TEST.txt") -Encoding UTF8
    if ($Zip) { Compress-Archive -Path (Join-Path $Output "*") -DestinationPath "$Output.zip" -Force }
    Write-Host "Package: $Output (select this folder as Build/shader directory)"
} finally { Pop-Location }
