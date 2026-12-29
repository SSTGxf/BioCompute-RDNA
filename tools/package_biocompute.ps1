param([string]$Build = "build", [string]$Output = "package", [string]$Python = "python", [switch]$SkipControlCenter, [switch]$SkipConfigure, [switch]$Zip)
# Assembles the BioCompute Apex Tech V4.2 "Project Phoenix" Windows hardware-test package
# (V3.1 and V4.1 entry points retained) and the DX11 "Project Fermi" tools (plus a slim
# DX11-only copy in <Output>-dx11 for the GTX 570 node):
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
    foreach ($name in @("biocompute_backend","biocompute_apex_v2","biocompute_phoenix_probe","biocompute_bandwidth","biocompute_apex_v3_gemm","biocompute_v22_kernel_test","biocompute_apex","biocompute_info","biocompute_tune","biocompute_apex_matrix","biocompute_apex_matrix_low")) {
        $path = Join-Path $native "$name$suffix"
        if (Test-Path $path) { Copy-Item $path $Output -Force } else { Write-Warning "Not built: $name" }
    }
    Copy-Item (Join-Path $Build "*.spv") $Output -Force
    # Unified backend: SPIR-V of the Fermi HLSL kernels for the portable Vulkan path.
    $fermiSpv = Join-Path $Build "fermi_spv"
    if (Test-Path $fermiSpv) { Copy-Item $fermiSpv (Join-Path $Output "fermi_spv") -Recurse -Force }
    if (-not (Test-Path (Join-Path $Output "apex_v3_optimizer.spv"))) { throw "Apex V3 shaders missing from build" }
    if (-not $SkipControlCenter) { Copy-Item "dist/BioCompute-Control-Center.exe" $Output -Force }
    $tools = Join-Path $Output "tools"; $tests = Join-Path $Output "tests"; $docs = Join-Path $Output "docs"
    New-Item -ItemType Directory -Force $tools, $tests, $docs | Out-Null
    foreach ($file in @("apex42.py","apex41.py","phoenix_kernels.py","phoenix_rga.py","biocompute_cli.py","compare_v095.py","apex_profile_report.py","catalyst_adapter.py","apex_compiler.py","sinclair_benchmark.py","endurance_report.py","run_apex_v31_hardware_tests.ps1","run_apex_v3_hardware_tests.ps1","catalyst_dx11.py","trinity_bridge.py","dx11_panel.py","run_fermi_hardware_tests.ps1")) { Copy-Item (Join-Path "tools" $file) $tools -Force }
    foreach ($file in @("test_apex42.py","test_apex42_runner.py","test_phoenix_tools.py","test_apex_v31.py","test_apex_compiler.py","test_apex_v3.py","test_apex_v095.py","test_apex_v2_resume.py","test_native_integration.py","test_dx11_tools.py")) { Copy-Item (Join-Path "tests" $file) $tests -Force }
    foreach ($file in @("APEX42-PHOENIX.md","APEX41.md","BIOCOMPUTE-V0971.md","BIOCOMPUTE-V097.md","BIOCOMPUTE-V096.md","BIOCOMPUTE-V095-DEV.md","BIOCOMPUTE-V0951-RDNA4.md","BIOCOMPUTE-V0941.md","DX11-FERMI-V01.md")) { Copy-Item (Join-Path "docs" $file) $docs -Force }
    Copy-Item "CHANGELOG.md" $Output -Force
    foreach ($file in @("Test-Apex42.cmd","Test-Apex41.cmd","Test-DX11-Fermi.cmd")) { Copy-Item $file $Output -Force }
    New-Item -ItemType Directory -Force (Join-Path $Output "shaders/dx11") | Out-Null
    Copy-Item "shaders/dx11/*" (Join-Path $Output "shaders/dx11") -Force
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
    $cache = Join-Path $Build "CMakeCache.txt"; $info = @("version=0.9.8-phoenix", "apex=V4.2.0-phoenix", "dx11_backend=Project Fermi v0.1 (dx11-fermi-v0.1)")
    if (Test-Path $cache) { foreach ($k in @("CMAKE_BUILD_TYPE","CMAKE_GENERATOR","CMAKE_CXX_COMPILER","CMAKE_CXX_COMPILER_VERSION","Vulkan_GLSLC_EXECUTABLE","Vulkan_LIBRARY")) { $m = Select-String -Path $cache -Pattern "^$($k):[A-Z]+=(.*)$" | Select-Object -First 1; if ($m) { $info += "$k=$($m.Matches[0].Groups[1].Value)" } } }
    $info += "config=Release"
    if ($glslc) { $info += "glslc=" + ((& $glslc --version 2>$null | Select-Object -First 1) -join "") }
    $info += "packaged_at=" + (Get-Date).ToString("o")
    Set-Content -Path (Join-Path $Output "BUILD_INFO.txt") -Value $info -Encoding ASCII
    @"
BioCompute Apex Tech V4.2 "Project Phoenix" hardware-test package

1. Run at factory GPU settings. Nothing in this package changes clocks, voltage, fans, power,
   firmware or drivers. Close other GPU applications.
2. From this folder, run ONE command (prebuilt binaries are used; no compiler needed):
     Test-Apex42.cmd --quick                     (about 5 minutes)
     Test-Apex42.cmd --model 54 --steps 100      (three repeats of FP32, mixed and packed FP16)
     Test-Apex42.cmd --model 147 --steps 100
     Test-Apex42.cmd --dual --steps 100          (two adapters: independent jobs, not data-parallel)
     Test-Apex42.cmd --tune standard
     Test-Apex42.cmd --full                      (everything above plus regression; can take hours)
3. Send back the apex42-evidence-<time>.zip it prints. It contains logs, JSON/CSV and a
   Markdown summary; no checkpoints, no corpora. Review it before sharing.

Requires: AMD driver with Vulkan and Python 3.9+. Watch GPU temperature yourself; the runner
does not read sensors. See docs\APEX42-PHOENIX.md for details and limitations.

DirectX 11 "Project Fermi" (GTX 570 and other Direct3D 11 GPUs, no Vulkan/Python needed):
     Test-DX11-Fermi.cmd            (validation, memory, tuning, full suite, 30 min stability)
     Test-DX11-Fermi.cmd -Quick     (quick suite, 5 min stability)
   Send back the fermi-evidence-<time>.zip it prints. See docs\DX11-FERMI-V01.md.
"@ | Set-Content -Path (Join-Path $Output "README-HARDWARE-TEST.txt") -Encoding UTF8
    # Slim DX11-only package for the secondary node: one executable, launcher, tools, docs.
    $slim = "$Output-dx11"
    New-Item -ItemType Directory -Force $slim, (Join-Path $slim "tools"), (Join-Path $slim "docs"), (Join-Path $slim "shaders/dx11") | Out-Null
    Copy-Item (Join-Path $Output "biocompute_backend$suffix") $slim -Force
    foreach ($f in @("Test-DX11-Fermi.cmd","SOURCE_COMMIT.txt","BUILD_INFO.txt","CHANGELOG.md")) { Copy-Item (Join-Path $Output $f) $slim -Force }
    foreach ($f in @("run_fermi_hardware_tests.ps1","catalyst_dx11.py","trinity_bridge.py")) { Copy-Item (Join-Path $tools $f) (Join-Path $slim "tools") -Force }
    Copy-Item (Join-Path $docs "DX11-FERMI-V01.md") (Join-Path $slim "docs") -Force
    Copy-Item "shaders/dx11/*" (Join-Path $slim "shaders/dx11") -Force
    if ($Zip) { Compress-Archive -Path (Join-Path $Output "*") -DestinationPath "$Output.zip" -Force }
    Write-Host "Package: $Output (select this folder as Build/shader directory)"
} finally { Pop-Location }
