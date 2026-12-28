param([string]$Build = "build", [string]$Output = "package", [string]$Python = "python", [switch]$SkipControlCenter, [switch]$SkipConfigure, [switch]$Zip)
# Assembles the BioCompute Apex Tech V4.3 "Supernova RC" Windows hardware-test package
# (V3.1 and V4.1 entry points retained):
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
    foreach ($name in @("zero_test","phoenix_stream_test","biocompute_apex_v2","biocompute_phoenix_probe","biocompute_bandwidth","biocompute_apex_v3_gemm","biocompute_v22_kernel_test","biocompute_apex","biocompute_info","biocompute_tune","biocompute_apex_matrix","biocompute_apex_matrix_low")) {
        $path = Join-Path $native "$name$suffix"
        if (Test-Path $path) { Copy-Item $path $Output -Force } else { Write-Warning "Not built: $name" }
    }
    New-Item -ItemType Directory -Force (Join-Path $Output "v6") | Out-Null
    Copy-Item (Join-Path $Build "v6/*.spv") (Join-Path $Output "v6") -Force
    Copy-Item (Join-Path $Build "*.spv") $Output -Force
    if (-not (Test-Path (Join-Path $Output "apex_v3_optimizer.spv"))) { throw "Apex V3 shaders missing from build" }
    if (-not $SkipControlCenter) { Copy-Item "dist/BioCompute-Control-Center*.exe" $Output -Force }
    $tools = Join-Path $Output "tools"; $tests = Join-Path $Output "tests"; $docs = Join-Path $Output "docs"
    New-Item -ItemType Directory -Force $tools, $tests, $docs | Out-Null
    foreach ($file in @("apex42.py","apex41.py","phoenix_kernels.py","phoenix_rga.py","biocompute_cli.py","compare_v095.py","apex_profile_report.py","catalyst_adapter.py","apex_compiler.py","sinclair_benchmark.py","endurance_report.py","run_apex_v31_hardware_tests.ps1","run_apex_v3_hardware_tests.ps1")) { Copy-Item (Join-Path "tools" $file) $tools -Force }
    foreach ($file in @("test_apex42.py","test_apex42_runner.py","test_phoenix_tools.py","test_apex_v31.py","test_apex_compiler.py","test_apex_v3.py","test_apex_v095.py","test_apex_v2_resume.py","test_native_integration.py")) { Copy-Item (Join-Path "tests" $file) $tests -Force }
    foreach ($file in @("SUPERNOVA.md","APEX42-PHOENIX.md","APEX41.md","BIOCOMPUTE-V0971.md","BIOCOMPUTE-V097.md","BIOCOMPUTE-V096.md","BIOCOMPUTE-V095-DEV.md","BIOCOMPUTE-V0951-RDNA4.md","BIOCOMPUTE-V0941.md")) { Copy-Item (Join-Path "docs" $file) $docs -Force }
    Copy-Item "CHANGELOG.md" $Output -Force
    foreach ($file in @("Test-Supernova.cmd","Test-Apex42.cmd","Test-Apex41.cmd")) { Copy-Item $file $Output -Force }
    New-Item -ItemType Directory -Force (Join-Path $Output "shaders") | Out-Null
    # Shader sources for catalyst_adapter.py sweeps and apex_compiler.py; glslc bundled so the
    # operator does not need the Vulkan SDK (glslc is Apache-2.0, part of the LunarG SDK).
    foreach ($file in @("apex_v3_gemm.comp","apex_v31_gemm_f16.comp","phoenix_gemm_f16.comp","phoenix_step.comp","phoenix_v5_variants.txt")) { Copy-Item (Join-Path "shaders" $file) (Join-Path $Output "shaders") -Force }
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
    $cache = Join-Path $Build "CMakeCache.txt"; $info = @("version=supernova-rc", "apex=V4.3.0-supernova")
    if (Test-Path $cache) { foreach ($k in @("CMAKE_BUILD_TYPE","CMAKE_GENERATOR","CMAKE_CXX_COMPILER","CMAKE_CXX_COMPILER_VERSION","Vulkan_GLSLC_EXECUTABLE","Vulkan_LIBRARY")) { $m = Select-String -Path $cache -Pattern "^$($k):[A-Z]+=(.*)$" | Select-Object -First 1; if ($m) { $info += "$k=$($m.Matches[0].Groups[1].Value)" } } }
    $info += "config=Release"
    if ($glslc) { $info += "glslc=" + ((& $glslc --version 2>$null | Select-Object -First 1) -join "") }
    $info += "packaged_at=" + (Get-Date).ToString("o")
    Set-Content -Path (Join-Path $Output "BUILD_INFO.txt") -Value $info -Encoding ASCII
    @"
BioCompute Apex Tech V4.3 "Supernova RC" hardware-test package

1. Run at factory GPU settings. Nothing in this package changes clocks, voltage, fans, power,
   firmware or drivers. Close other GPU applications.
2. From this folder, run ONE command (prebuilt binaries are used; no compiler needed):
     Test-Supernova.cmd --quick               (Supernova 4.3 candidate)
     Test-Apex42.cmd --quick                     (about 5 minutes)
     Test-Apex42.cmd --model 54 --steps 100      (three repeats of FP32, mixed and packed FP16)
     Test-Apex42.cmd --model 147 --steps 100
     Test-Apex42.cmd --dual --steps 100          (two adapters: independent jobs, not data-parallel)
     Test-Apex42.cmd --tune standard
     Test-Apex42.cmd --full                      (everything above plus regression; can take hours)
3. Review the supernova-evidence-<time>.zip or apex42-evidence-<time>.zip it prints. It contains logs, JSON/CSV and a
   Markdown summary; no checkpoints, no corpora. Review it before sharing.

Requires: AMD driver with Vulkan and Python 3.9+. Watch GPU temperature yourself; the runner
does not read sensors. See docs\SUPERNOVA.md for details and limitations.
"@ | Set-Content -Path (Join-Path $Output "README-HARDWARE-TEST.txt") -Encoding UTF8
    if ($Zip) { Compress-Archive -Path (Join-Path $Output "*") -DestinationPath "$Output.zip" -Force }
    Write-Host "Package: $Output (select this folder as Build/shader directory)"
} finally { Pop-Location }
