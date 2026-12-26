<#
.SYNOPSIS
  BioCompute v0.9.7.1 / Apex Tech V3.1 hardware test: one command, one evidence ZIP.

.DESCRIPTION
  From the extracted package folder:
      powershell -ExecutionPolicy Bypass -File tools\run_apex_v31_hardware_tests.ps1 -StockAttested

  Runs, in order (each step's status is recorded; nothing is inferred for steps that did not run):
    1. Vulkan adapter capability report
    2. Kernel validation: V3 FP32, V3.1 FP16 (FP32 and FP16 accumulation)
    3. Regression tests (V3, V3.1, V2.2 fast path, resume, native integration, compiler)
    4. Sinclair GEMM benchmark: FP32 and FP16 kernels, every shape of one training step
    5. Cooperative-matrix probe (keep/disable verdict per shape and wave size)
    6. Optional (-Tune): Catalyst hardware sweep and runtime kernel profile
    7. Full Sinclair benchmark, 100 steps, synthetic data (no dataset needed): V2.2 deep vs
       V3 vs V3.1 performance / adaptive / mixed precision / cooperative matrix
    8. Optional (-Train/-Val): the same arms on a real tokenized corpus
    9. report.json + SUMMARY.md and a ZIP of the whole evidence folder

  This script never changes clocks, voltage, fan curves, power limits or drivers and installs
  nothing. -StockAttested records your statement that the GPU runs at factory settings; it is
  not verified. Watch temperatures yourself; GPU temperature is not read by this script.
  Steps longer than 100 require a passed 100-step summary (-RequirePassed).
#>
param(
    [string]$Package = "",
    [int]$Device = 0,
    [ValidateRange(2,100000)][int]$SinclairSteps = 100,
    [string]$Train = "",
    [string]$Val = "",
    [string]$Profile = "",
    [string]$RequirePassed = "",
    [string]$Python = "",
    [string]$Out = "",
    [switch]$StockAttested,
    [switch]$Tune,
    [switch]$SkipRegression,
    [switch]$SkipSinclair,
    [ValidateRange(2,1000)][int]$GemmRepeats = 10
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version 3
$heap = "0"

if (-not $Package) { $Package = Split-Path -Parent $PSScriptRoot }
foreach ($candidate in @($Package, (Join-Path $Package "package"), (Join-Path $Package "build/Release"), (Join-Path $Package "build"))) {
    if (Test-Path (Join-Path $candidate "apex_v31_f16_128x128_acc16.spv")) { $Package = $candidate; break }
}
$Package = (Resolve-Path $Package).Path
if (-not (Test-Path (Join-Path $Package "apex_v31_f16_128x128_acc16.spv"))) { throw "No Apex V3.1 shaders found in $Package. Pass -Package <package folder>." }
$Shaders = $Package
if ((Split-Path -Leaf $Package) -eq "Release" -and -not (Test-Path (Join-Path $Package "apex_v3_gemm_64x64.spv"))) { $Shaders = Split-Path -Parent $Package }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
if (-not $Out) { $Out = Join-Path (Get-Location) "apex-v31-evidence-$stamp" }
if (Test-Path $Out) { throw "Output folder already exists: $Out" }
New-Item -ItemType Directory -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

function Find-Exe([string]$name) {
    foreach ($folder in @($Package, (Join-Path $Package "Release"), (Split-Path -Parent $Package))) {
        foreach ($file in @("$name.exe", $name)) { $p = Join-Path $folder $file; if (Test-Path $p -PathType Leaf) { return (Resolve-Path $p).Path } }
    }
    return $null
}
function Find-Script([string]$relative) {
    foreach ($root in @($Package, (Split-Path -Parent $Package), (Split-Path -Parent (Split-Path -Parent $Package)), (Split-Path -Parent $PSScriptRoot))) {
        $p = Join-Path $root $relative; if (Test-Path $p -PathType Leaf) { return (Resolve-Path $p).Path }
    }
    return $null
}
if (-not $Python) { foreach ($n in @("python", "python3", "py")) { if (Get-Command $n -ErrorAction SilentlyContinue) { $Python = $n; break } } }

$report = [ordered]@{
    schema = "biocompute-apex-v31-hardware-1"; version = "0.9.7.1"; apex = "V3.1"
    started = (Get-Date).ToString("o"); package = $Package; device_index = $Device
    stock_attested = [bool]$StockAttested
    stock_note = "Operator attestation only; this script never reads or changes clocks, voltage, fan curves, power limits or drivers."
    temperature = "not monitored by this script (no telemetry provider is installed or queried)"
    host = [ordered]@{ os = [System.Environment]::OSVersion.VersionString; powershell = $PSVersionTable.PSVersion.ToString(); logical_cpus = [System.Environment]::ProcessorCount; python = $Python }
    source = [ordered]@{ commit = $null; tree = $null; build = $null }
    device = $null; steps = [System.Collections.ArrayList]::new(); summary = [ordered]@{}
}
$commitFile = Find-Script "SOURCE_COMMIT.txt"
if ($commitFile) { $c = (Get-Content $commitFile -Raw).Trim(); $report.source.commit = ($c -split "\s")[0]; $report.source.tree = if ($c -match "uncommitted") { "dirty" } else { "clean" } }
$buildInfo = Find-Script "BUILD_INFO.txt"
if ($buildInfo) { $b = [ordered]@{}; foreach ($l in Get-Content $buildInfo) { if ($l -match "^([^=]+)=(.*)$") { $b[$Matches[1]] = $Matches[2] } }; $report.source.build = $b }
$reportPath = Join-Path $Out "report.json"
function Save-Report { $report | ConvertTo-Json -Depth 14 | Set-Content -Path $reportPath -Encoding UTF8 }

function ConvertTo-WindowsArgument([string]$value) {
    if ($value.Length -gt 0 -and $value -notmatch '[\s"]') { return $value }
    $sb = [System.Text.StringBuilder]::new('"'); $slashes = 0
    foreach ($ch in $value.ToCharArray()) {
        if ($ch -eq '\') { $slashes++; continue }
        if ($ch -eq '"') { [void]$sb.Append('\', 2 * $slashes + 1); $slashes = 0; [void]$sb.Append('"'); continue }
        if ($slashes) { [void]$sb.Append('\', $slashes); $slashes = 0 }
        [void]$sb.Append($ch)
    }
    if ($slashes) { [void]$sb.Append('\', 2 * $slashes) }
    return $sb.Append('"').ToString()
}
function Invoke-Step([string]$name, [string]$exe, [string[]]$arguments, [int]$timeoutSeconds = 1800, [int[]]$skipCodes = @()) {
    $log = Join-Path $Out "$name.log"
    $entry = [ordered]@{ name = $name; command = (@($exe) + $arguments) -join " "; log = (Split-Path -Leaf $log); status = "not_run"; exit_code = $null; seconds = $null }
    [void]$report.steps.Add($entry)
    if (-not $exe) { $entry.status = "unavailable"; $entry.reason = "executable or script not found"; Save-Report; return $entry }
    Write-Host "== $name" -ForegroundColor Cyan
    $info = [System.Diagnostics.ProcessStartInfo]::new($exe)
    $info.Arguments = ($arguments | ForEach-Object { ConvertTo-WindowsArgument $_ }) -join " "
    $info.UseShellExecute = $false; $info.RedirectStandardOutput = $true; $info.RedirectStandardError = $true; $info.CreateNoWindow = $true
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = [System.Diagnostics.Process]::Start($info)
    $so = $proc.StandardOutput.ReadToEndAsync(); $se = $proc.StandardError.ReadToEndAsync()
    if (-not $proc.WaitForExit($timeoutSeconds * 1000)) {
        try { $proc.Kill() } catch { }
        $entry.status = "timeout"; $entry.seconds = [math]::Round($timer.Elapsed.TotalSeconds, 2)
        Set-Content -Path $log -Value "Timed out after $timeoutSeconds s" -Encoding UTF8; Save-Report; return $entry
    }
    $proc.WaitForExit()
    $entry.seconds = [math]::Round($timer.Elapsed.TotalSeconds, 2); $entry.exit_code = $proc.ExitCode
    Set-Content -Path $log -Value ($so.Result + $se.Result) -Encoding UTF8 -NoNewline
    $entry.status = if ($proc.ExitCode -eq 0) { "passed" } elseif ($skipCodes -contains $proc.ExitCode) { "skipped" } else { "failed" }
    Write-Host ("   {0} in {1}s" -f $entry.status, $entry.seconds)
    Save-Report
    return $entry
}
function Read-Json([string]$path) { if (Test-Path $path) { return Get-Content $path -Raw | ConvertFrom-Json } return $null }

# 1. Capabilities
$info = Invoke-Step "device_inventory" (Find-Exe "biocompute_info") @()
if ($info.status -eq "passed") {
    $adapters = [ordered]@{}
    foreach ($line in (Get-Content (Join-Path $Out $info.log))) {
        if ($line -notmatch '^adapter_index=(\d+) (.*)$') { continue }
        $i = $Matches[1]; $rest = $Matches[2]
        if (-not $adapters.Contains($i)) { $adapters[$i] = [ordered]@{ index = [int]$i } }
        if ($rest -match '^device=(.+?) vendor=') { $adapters[$i].name = $Matches[1]; $rest = $rest.Substring($rest.IndexOf(' vendor=') + 1) }
        foreach ($pair in [regex]::Matches($rest, '(\w+)=(\S+)')) {
            $k = $pair.Groups[1].Value; $v = $pair.Groups[2].Value
            if ($k -eq "heap") { $heap = $v; continue }
            if ($k -in @("heap_bytes", "driver_budget_bytes", "process_usage_bytes", "local")) { $k = "heap$($heap)_$k" }
            $adapters[$i][$k] = $v
        }
    }
    $report.device = [ordered]@{ selected_index = $Device; adapters = @($adapters.Values); selected = if ($adapters.Contains("$Device")) { $adapters["$Device"] } else { $null } }
    Save-Report
}

# 2. Kernel validation
$tool = Find-Exe "biocompute_apex_v3_gemm"
[void](Invoke-Step "kernel_validation" $tool @("test", $Shaders, "$Device") 1200 @(77))

# 3. Regression
$apex = Find-Exe "biocompute_apex_v2"
if (-not $SkipRegression) {
    [void](Invoke-Step "v22_gemm_candidates" (Find-Exe "biocompute_v22_kernel_test") @($Shaders) 600)
    [void](Invoke-Step "apex_v2_multilayer" $apex @("2","4","8","2","2","16","3",$Shaders,"$Device","0",".001") 600)
    if ($Python) {
        foreach ($t in @("tests/test_apex_v31.py", "tests/test_apex_v3.py", "tests/test_apex_v095.py", "tests/test_apex_v2_resume.py", "tests/test_native_integration.py")) {
            $s = Find-Script $t; $n = [System.IO.Path]::GetFileNameWithoutExtension($t)
            if ($s) { [void](Invoke-Step $n $Python @($s, $apex, $Shaders) 2400) } else { [void]$report.steps.Add([ordered]@{ name = $n; status = "unavailable"; reason = "$t not in package" }) }
        }
        $ct = Find-Script "tests/test_apex_compiler.py"
        if ($ct) { [void](Invoke-Step "test_apex_compiler" $Python @($ct, $Package) 2400) }
    } else { [void]$report.steps.Add([ordered]@{ name = "python_tests"; status = "unavailable"; reason = "Python not found; pass -Python" }) }
}

# 4-5. GEMM benchmark and cooperative-matrix probe
$bench = Invoke-Step "gemm_benchmark" $tool @("bench", $Shaders, "$Device", "$GemmRepeats", "--sinclair") 3600
$matrix = Invoke-Step "matrix_probe" $tool @("matrix", $Shaders, "$Device", "$GemmRepeats", "--sinclair") 3600
$prof = Find-Script "tools/apex_profile_report.py"
if ($Python -and $prof) {
    $pa = @($prof, "--out", (Join-Path $Out "gemm-profile.json"), "--markdown", (Join-Path $Out "gemm-profile.md"), "--package", $Package)
    if ($bench.status -eq "passed") { $pa += @("--gemm", (Join-Path $Out $bench.log)) }
    if ($matrix.status -eq "passed") { $pa += @("--matrix", (Join-Path $Out $matrix.log)) }
    if ($bench.status -eq "passed" -or $matrix.status -eq "passed") { [void](Invoke-Step "gemm_profile_report" $Python $pa 300) }
}

# 6. Optional hardware tuning (Catalyst sweep -> runtime kernel profile)
if ($Tune -and $Python) {
    $adapter = Find-Script "tools/catalyst_adapter.py"
    $sweep = Join-Path $Out "tuning"
    $st = Invoke-Step "catalyst_sweep" $Python @($adapter, "sweep", "--build", $Package, "--device", "$Device", "--out", $sweep, "--precisions", "fp32,fp16", "--subgroups", "0,32,64", "--db", (Join-Path $Out "kernel-db.json")) 14400
    if ($st.status -eq "passed") {
        $pe = Invoke-Step "export_profile" $Python @($adapter, "export-profile", "--winners", (Join-Path $sweep "winners.json"), "--out", (Join-Path $Out "profile")) 300
        if ($pe.status -eq "passed" -and -not $Profile) { $Profile = Join-Path $Out "profile/kernel-profile.txt" }
    }
}

# 7-8. Sinclair benchmark(s)
$runner = Find-Script "tools/sinclair_benchmark.py"
$sinclair = [System.Collections.ArrayList]::new()
if (-not $SkipSinclair -and $Python -and $runner) {
    $runs = @()
    $runs += ,@("sinclair_synthetic", @("--synthetic"))
    if ($Train -or $Val) {
        if (-not ($Train -and $Val)) { throw "Provide both -Train and -Val" }
        $runs += ,@("sinclair_dataset", @("--train", (Resolve-Path $Train).Path, "--val", (Resolve-Path $Val).Path))
    }
    foreach ($r in $runs) {
        $name = $r[0]; $dir = Join-Path $Out $name
        $a = @($runner, "--build", $Package, "--device", "$Device", "--steps", "$SinclairSteps", "--out", $dir) + $r[1]
        if ($Profile) { $a += @("--profile", (Resolve-Path $Profile).Path) }
        if ($RequirePassed) { $a += @("--require-passed", (Resolve-Path $RequirePassed).Path) }
        if ($StockAttested) { $a += "--stock-attested" }
        $st = Invoke-Step $name $Python $a ([math]::Max(7200, $SinclairSteps * 60)) @(2)
        $sum = Read-Json (Join-Path $dir "summary.json")
        [void]$sinclair.Add([ordered]@{ name = $name; status = $st.status; steps = $SinclairSteps; gates = if ($sum) { $sum.gates } else { $null }; summary = if ($sum) { "$name/summary.md" } else { $null } })
        Save-Report
    }
} elseif (-not $SkipSinclair) { [void]$report.steps.Add([ordered]@{ name = "sinclair"; status = "unavailable"; reason = "Python or tools/sinclair_benchmark.py missing" }) }
$report.sinclair = @($sinclair)

# 9. Summary and evidence ZIP
$ran = @($report.steps | Where-Object { $_.status -in @("passed", "failed", "timeout") })
$report.summary.passed = @($ran | Where-Object { $_.status -eq "passed" }).Count
$report.summary.failed = @($ran | Where-Object { $_.status -ne "passed" }).Count
$report.summary.skipped_or_unavailable = @($report.steps | Where-Object { $_.status -in @("skipped", "unavailable") }).Count
$gp = Read-Json (Join-Path $Out "gemm-profile.json")
if ($gp) { $report.summary.gemm_peak_gflops = $gp.workloads.gemm_benchmark.peak_gflops; $report.summary.matrix_verdict = $gp.workloads.matrix_probe.verdict }
$report.finished = (Get-Date).ToString("o")
Save-Report
$md = @("# Apex V3.1 hardware test", "", "Source: $($report.source.commit) ($($report.source.tree)). Stock attested: $([bool]$StockAttested). Temperature: not monitored.", "",
        "| Step | Status | Seconds |", "|---|---|---|")
foreach ($s in $report.steps) { $md += "| $($s.name) | $($s.status) | $($s.seconds) |" }
foreach ($f in @("gemm-profile.md", "sinclair_synthetic/summary.md", "sinclair_dataset/summary.md")) { $p = Join-Path $Out $f; if (Test-Path $p) { $md += ""; $md += Get-Content $p } }
$md | Set-Content -Path (Join-Path $Out "SUMMARY.md") -Encoding UTF8
$zip = "$Out.zip"
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $zip -Force
Write-Host ""
Write-Host ("Passed {0}, failed {1}, skipped/unavailable {2}" -f $report.summary.passed, $report.summary.failed, $report.summary.skipped_or_unavailable)
Write-Host "Evidence ZIP: $zip   (send this file back)"
if ($report.summary.failed -gt 0) { exit 1 }
exit 0
