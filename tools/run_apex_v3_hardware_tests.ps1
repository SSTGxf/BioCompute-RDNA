<#
.SYNOPSIS
  BioCompute v0.9.7 / Apex Tech V3 hardware test entry point. Produces one structured JSON report.

.DESCRIPTION
  Runs, in order: Vulkan adapter inventory, V3 GEMM kernel validation, the existing
  kernel/runtime regression checks, the Apex V3 end-to-end parity test, the Sinclair GEMM
  benchmark (V2 vs V2.2 vs V3, GPU timestamps), and, when corpora are supplied, matched
  Sinclair training comparisons of the V2.2 full control against the V3 candidates.

  This script never changes clocks, voltage, power limits or drivers and installs nothing.
  Run at factory settings. -StockAttested records your statement that clocks and power are
  stock; it is not verified by the script.

.EXAMPLE
  .\run_apex_v3_hardware_tests.ps1                         # kernels, regression, GEMM benchmark
.EXAMPLE
  .\run_apex_v3_hardware_tests.ps1 -Train train.u32 -Val val.u32 -Steps 100 -StockAttested
.EXAMPLE
  .\run_apex_v3_hardware_tests.ps1 -Train train.u32 -Val val.u32 -Settings sinclair-settings.json -Steps 1000 -Experiments full,tuned -StockAttested
#>
param(
    [string]$Package = "",
    [int]$Device = 0,
    [string]$Train = "",
    [string]$Val = "",
    [string]$Settings = "",
    [ValidateRange(1,100000)][int]$Steps = 100,
    [string[]]$Experiments = @("full"),
    [string]$Python = "",
    [string]$Out = "",
    [switch]$StockAttested,
    [switch]$SkipRegression,
    [switch]$SkipGemmBenchmark,
    [ValidateRange(1,1000)][int]$GemmRepeats = 10,
    [double]$MinTokensPerSecond = 0
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version 3
$heap = "0"
# "-Experiments full,tuned" arrives as one string under -File; accept both forms.
$Experiments = @($Experiments | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

if (-not $Package) { $Package = Split-Path -Parent $PSScriptRoot }
if (-not (Test-Path (Join-Path $Package "apex_v3_optimizer.spv"))) {
    # Allow running from a source checkout's tools folder against a build directory.
    foreach ($candidate in @((Join-Path $Package "package"), (Join-Path $Package "build/Release"), (Join-Path $Package "build"))) {
        if (Test-Path (Join-Path $candidate "apex_v3_optimizer.spv")) { $Package = $candidate; break }
    }
}
$Package = (Resolve-Path $Package).Path
if (-not (Test-Path (Join-Path $Package "apex_v3_optimizer.spv"))) { throw "No Apex V3 shaders found in $Package. Pass -Package <folder with executables and .spv files>." }
$Shaders = $Package
if ((Split-Path -Leaf $Package) -eq "Release" -and -not (Test-Path (Join-Path $Package "apex_v3_gemm_64x64.spv"))) { $Shaders = Split-Path -Parent $Package }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
if (-not $Out) { $Out = Join-Path (Get-Location) "apex-v3-evidence-$stamp" }
if (Test-Path $Out) { throw "Output folder already exists: $Out" }
New-Item -ItemType Directory -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

function Find-Exe([string]$name) {
    foreach ($folder in @($Package, (Join-Path $Package "Release"), (Split-Path -Parent $Package))) {
        foreach ($file in @("$name.exe", $name)) {
            $path = Join-Path $folder $file
            if (Test-Path $path -PathType Leaf) { return (Resolve-Path $path).Path }
        }
    }
    return $null
}
function Find-Script([string]$relative) {
    foreach ($root in @($Package, (Split-Path -Parent $Package), (Split-Path -Parent (Split-Path -Parent $Package)), (Split-Path -Parent $PSScriptRoot))) {
        $path = Join-Path $root $relative
        if (Test-Path $path -PathType Leaf) { return (Resolve-Path $path).Path }
    }
    return $null
}
if (-not $Python) {
    foreach ($name in @("python", "python3", "py")) { if (Get-Command $name -ErrorAction SilentlyContinue) { $Python = $name; break } }
}

$report = [ordered]@{
    schema = "biocompute-apex-v3-hardware-1"
    version = "0.9.7"
    apex = "V3"
    started = (Get-Date).ToString("o")
    package = $Package
    device_index = $Device
    stock_attested = [bool]$StockAttested
    stock_note = "Operator attestation only; this script never reads or changes clocks, voltage, power limits or drivers."
    host = [ordered]@{ os = [System.Environment]::OSVersion.VersionString; powershell = $PSVersionTable.PSVersion.ToString(); machine = [System.Environment]::MachineName; logical_cpus = [System.Environment]::ProcessorCount; python = $Python }
    source_commit = $null
    steps = [System.Collections.ArrayList]::new()
    gemm_benchmark = $null
    training = [System.Collections.ArrayList]::new()
    summary = [ordered]@{}
}
$commitFile = Find-Script "SOURCE_COMMIT.txt"
if ($commitFile) { $report.source_commit = (Get-Content $commitFile -Raw).Trim() }
$reportPath = Join-Path $Out "report.json"
function Save-Report { $report | ConvertTo-Json -Depth 12 | Set-Content -Path $reportPath -Encoding UTF8 }

function ConvertTo-WindowsArgument([string]$value) {
    # Windows command-line quoting (CommandLineToArgvW rules); works on PowerShell 5.1 and 7.
    if ($value.Length -gt 0 -and $value -notmatch '[\s"]') { return $value }
    $builder = [System.Text.StringBuilder]::new('"')
    $slashes = 0
    foreach ($ch in $value.ToCharArray()) {
        if ($ch -eq '\') { $slashes++; continue }
        if ($ch -eq '"') { [void]$builder.Append('\', 2 * $slashes + 1); $slashes = 0; [void]$builder.Append('"'); continue }
        if ($slashes) { [void]$builder.Append('\', $slashes); $slashes = 0 }
        [void]$builder.Append($ch)
    }
    if ($slashes) { [void]$builder.Append('\', 2 * $slashes) }
    return $builder.Append('"').ToString()
}

function Invoke-Step([string]$name, [string]$exe, [string[]]$arguments, [int]$timeoutSeconds = 1800, [int[]]$skipCodes = @()) {
    $log = Join-Path $Out ("$name.log")
    $entry = [ordered]@{ name = $name; command = (@($exe) + $arguments) -join " "; log = $log; status = "not_run"; exit_code = $null; seconds = $null }
    [void]$report.steps.Add($entry)
    if (-not $exe) { $entry.status = "unavailable"; $entry.reason = "Executable or script not found in package"; Save-Report; return $entry }
    Write-Host "== $name" -ForegroundColor Cyan
    $info = [System.Diagnostics.ProcessStartInfo]::new($exe)
    $info.Arguments = ($arguments | ForEach-Object { ConvertTo-WindowsArgument $_ }) -join " "
    $info.UseShellExecute = $false; $info.RedirectStandardOutput = $true; $info.RedirectStandardError = $true; $info.CreateNoWindow = $true
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $process = [System.Diagnostics.Process]::Start($info)
    $stdout = $process.StandardOutput.ReadToEndAsync(); $stderr = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit($timeoutSeconds * 1000)) {
        try { $process.Kill() } catch { }
        $entry.status = "timeout"; $entry.seconds = [math]::Round($timer.Elapsed.TotalSeconds, 3)
        Set-Content -Path $log -Value "Timed out after $timeoutSeconds s" -Encoding UTF8; Save-Report; return $entry
    }
    $process.WaitForExit()
    $entry.seconds = [math]::Round($timer.Elapsed.TotalSeconds, 3)
    $entry.exit_code = $process.ExitCode
    Set-Content -Path $log -Value ($stdout.Result + $stderr.Result) -Encoding UTF8 -NoNewline
    $entry.status = if ($process.ExitCode -eq 0) { "pass" } elseif ($skipCodes -contains $process.ExitCode) { "skipped" } else { "fail" }
    Write-Host ("   {0} in {1}s" -f $entry.status, $entry.seconds)
    Save-Report
    return $entry
}

# 1. Adapter inventory (what Vulkan reports; nothing is changed).
$info = Invoke-Step "device_inventory" (Find-Exe "biocompute_info") @()
if ($info.status -eq "pass") {
    $text = Get-Content $info.log -Raw
    # Hardware capability report: every key=value Vulkan reported per adapter (no inference).
    $adapters = [ordered]@{}
    foreach ($line in ($text -split "`r?`n")) {
        if ($line -notmatch '^adapter_index=(\d+) (.*)$') { continue }
        $index = $Matches[1]; $rest = $Matches[2]
        if (-not $adapters.Contains($index)) { $adapters[$index] = [ordered]@{ index = [int]$index } }
        if ($rest -match '^device=(.+?) vendor=') { $adapters[$index].name = $Matches[1]; $rest = $rest.Substring($rest.IndexOf(' vendor=') + 1) }
        foreach ($pair in [regex]::Matches($rest, '(\w+)=(\S+)')) {
            $key = $pair.Groups[1].Value; $value = $pair.Groups[2].Value
            if ($key -eq "heap") { $heap = $value; continue }
            if ($key -in @("heap_bytes", "driver_budget_bytes", "process_usage_bytes", "local")) { $key = "heap$($heap)_$key" }
            $adapters[$index][$key] = $value
        }
    }
    $report.device = [ordered]@{ selected_index = $Device; adapters = @($adapters.Values)
                                 selected = if ($adapters.Contains("$Device")) { $adapters["$Device"] } else { $null } }
}

# 2. V3 kernel validation against a double-precision CPU reference.
$v3 = Find-Exe "biocompute_apex_v3_gemm"
[void](Invoke-Step "v3_gemm_kernels" $v3 @("test", $Shaders, "$Device") 900 @(77))

# 3. Existing regression checks from the package (kernels, runtime parity, resume).
if (-not $SkipRegression) {
    [void](Invoke-Step "v22_gemm_candidates" (Find-Exe "biocompute_v22_kernel_test") @($Shaders) 600)
    $apex = Find-Exe "biocompute_apex_v2"
    [void](Invoke-Step "apex_v2_multilayer" $apex @("2","4","8","2","2","16","3",$Shaders,"$Device","0",".001") 600)
    [void](Invoke-Step "apex_v2_dropout" $apex @("2","3","6","3","2","13","3",$Shaders,"$Device",".1",".001") 600)
    if ($Python) {
        foreach ($test in @("tests/test_apex_v3.py", "tests/test_apex_v095.py", "tests/test_apex_v2_resume.py", "tests/test_native_integration.py")) {
            $script = Find-Script $test
            $name = [System.IO.Path]::GetFileNameWithoutExtension($test)
            if ($script) { [void](Invoke-Step $name $Python @($script, $apex, $Shaders) 1800) }
            else { [void]$report.steps.Add([ordered]@{ name = $name; status = "unavailable"; reason = "$test not in package" }) }
        }
    } else {
        [void]$report.steps.Add([ordered]@{ name = "python_regression"; status = "unavailable"; reason = "Python not found; pass -Python" })
    }
    $ctest = Get-Command ctest -ErrorAction SilentlyContinue
    $buildRoot = if (Test-Path (Join-Path $Package "CTestTestfile.cmake")) { $Package } else { Split-Path -Parent $Package }
    if ($ctest -and (Test-Path (Join-Path $buildRoot "CTestTestfile.cmake"))) {
        [void](Invoke-Step "ctest_full_suite" $ctest.Source @("--test-dir", $buildRoot, "-C", "Release", "--output-on-failure") 3600)
    }
}

# 4. Sinclair GEMM benchmark: every GEMM shape of one training step, all kernel families.
if (-not $SkipGemmBenchmark) {
    $bench = Invoke-Step "sinclair_gemm_benchmark" $v3 @("bench", $Shaders, "$Device", "$GemmRepeats", "--sinclair") 3600
    if ($bench.status -eq "pass" -and $Python) {
        $profile = Find-Script "tools/apex_profile_report.py"
        $gemmJson = Join-Path $Out "gemm-profile.json"
        if ($profile) {
            [void](Invoke-Step "gemm_profile_report" $Python @($profile, "--gemm", $bench.log, "--out", $gemmJson) 300)
            if (Test-Path $gemmJson) { $report.gemm_benchmark = (Get-Content $gemmJson -Raw | ConvertFrom-Json).gemm_benchmark }
        }
    }
}

# 5. Matched Sinclair training: V2.2 full control vs Apex V3 candidates.
if ($Train -or $Val) {
    if (-not ($Train -and $Val)) { throw "Provide both -Train and -Val" }
    if (-not $Python) { throw "Training comparison requires Python (pass -Python)" }
    $compare = Find-Script "tools/compare_v095.py"
    if (-not $compare) { throw "tools/compare_v095.py not found in package" }
    if (-not $Settings) {
        $Settings = Join-Path $Out "sinclair-settings.json"
        $defaults = [ordered]@{ build = $Package; device = $Device; batch = 8; context = 128; width = 640; heads = 10; layers = 10; vocab = 8000; steps = $Steps
                                dropout = 0.1; lr = 0.0003; min_lr = 0.00003; warmup = [math]::Min(10, $Steps); schedule = $Steps; accumulation = 1; decay = 0.01; clip = 1.0
                                interval = [math]::Max(25, [int]($Steps / 4)); budget_mib = 6144 }
        $defaults | ConvertTo-Json | Set-Content -Path $Settings -Encoding UTF8
    }
    foreach ($experiment in $Experiments) {
        if (@("gemm", "full", "tuned") -notcontains $experiment) { throw "Unknown experiment '$experiment' (gemm, full, tuned)" }
        $evidence = Join-Path $Out "training-$experiment-$Steps"
        $cmdArgs = @($compare, "--settings", (Resolve-Path $Settings).Path, "--train", (Resolve-Path $Train).Path, "--val", (Resolve-Path $Val).Path,
                  "--build", $Package, "--steps", "$Steps", "--v3-experiment", $experiment, "--out", $evidence)
        if ($StockAttested) { $cmdArgs += "--stock-attested" }
        if ($MinTokensPerSecond -gt 0) {
            if (-not $StockAttested) { throw "-MinTokensPerSecond requires -StockAttested" }
            $cmdArgs += @("--min-runtime-tps", "$MinTokensPerSecond")
        }
        $env:PYTHONPATH = (Split-Path -Parent $compare)
        $step = Invoke-Step "training_$experiment" $Python $cmdArgs ([math]::Max(3600, $Steps * 30))
        $entry = [ordered]@{ experiment = $experiment; steps = $Steps; status = $step.status; evidence = $evidence; comparison = $null }
        $comparison = Join-Path $evidence "comparison.json"
        if (Test-Path $comparison) {
            $data = Get-Content $comparison -Raw | ConvertFrom-Json
            $entry.comparison = $data
            $candidateLog = Join-Path $evidence "candidate-0.log"
            $profile = Find-Script "tools/apex_profile_report.py"
            if ((Test-Path $candidateLog) -and $profile) {
                $profileJson = Join-Path $evidence "candidate-profile.json"
                [void](Invoke-Step "training_${experiment}_profile" $Python @($profile, "--log", $candidateLog, "--out", $profileJson) 300)
                if (Test-Path $profileJson) { $entry.candidate_profile = Get-Content $profileJson -Raw | ConvertFrom-Json }
            }
        }
        [void]$report.training.Add($entry)
        Save-Report
    }
}

# Summary: counts only; no result is inferred for anything that did not run.
$ran = @($report.steps | Where-Object { $_.status -in @("pass", "fail", "timeout") })
$report.summary.passed = @($ran | Where-Object { $_.status -eq "pass" }).Count
$report.summary.failed = @($ran | Where-Object { $_.status -ne "pass" }).Count
$report.summary.skipped = @($report.steps | Where-Object { $_.status -in @("skipped", "unavailable") }).Count
$report.summary.training = @($report.training | ForEach-Object {
    $pairs = if ($_.comparison) { $_.comparison.pairs } else { @() }
    [ordered]@{ experiment = $_.experiment; status = $_.status
                speedup_process = if ($pairs) { $pairs[0].speedup } else { $null }
                speedup_runtime = if ($pairs) { $pairs[0].runtime_speedup } else { $null }
                validation_delta = if ($pairs) { $pairs[0].validation_delta } else { $null }
                validation_gate = if ($_.comparison) { $_.comparison.validation_gate } else { $null }
                performance_gate = if ($_.comparison) { $_.comparison.performance_gate } else { $null } } })
$report.finished = (Get-Date).ToString("o")
Save-Report
Write-Host ""
Write-Host ("Passed {0}, failed {1}, skipped/unavailable {2}" -f $report.summary.passed, $report.summary.failed, $report.summary.skipped)
Write-Host "Report: $reportPath"
if ($report.summary.failed -gt 0) { exit 1 }
exit 0
