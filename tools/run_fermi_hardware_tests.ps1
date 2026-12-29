<#
BioCompute DX11 "Project Fermi" one-command hardware validation (GTX 570 secondary node).

Detects the NVIDIA GeForce GTX 570 through Direct3D 11 (never WARP, never the Intel HD 4600),
then runs: adapter inventory, CPU-reference validation of F0-F9, memory engine tests, native
kernel tuning (writes the kernel cache), the complete Fermi benchmark suite (128..4096, square,
rectangular, irregular and Sinclair shapes) and a 30-minute stability test. Every step's
output, JSON/CSV/Markdown results and a summary are zipped as fermi-evidence-<time>.zip.

Needs nothing but this package: no Python, Vulkan, CUDA or Visual C++ redistributable.
Nothing here changes clocks, voltages, fans, power limits, firmware or drivers.

  Test-DX11-Fermi.cmd                     full run (about 1.5-3 hours, mostly the suite and 30 min stability)
  Test-DX11-Fermi.cmd -Quick              quick suite, 5-minute stability, quick tuning
  Test-DX11-Fermi.cmd -SkipStress         everything except the stability run
  Test-DX11-Fermi.cmd -AdapterName "GTX 580" -PeakGflops 1581
  Test-DX11-Fermi.cmd -TuneLevel standard   (larger Catalyst search space; several extra hours)

-CiSoftwareSmoke exists only so GitHub CI can exercise this script on WARP; its results are
labelled software and are not hardware evidence.
#>
param(
    [switch]$Quick,
    [switch]$SkipStress,
    [switch]$SkipTune,
    [double]$StressMinutes = 30,
    [string]$TuneLevel = "quick",
    [string]$Shapes = "",
    [switch]$CiSoftwareSmoke,
    [string]$AdapterName = "GTX 570",
    [double]$PeakGflops = 1530.24,
    [string]$PeakSource = "GTX 570 Superclocked nominal: 480 cores x 2 FLOP x 1594 MHz shader (797 MHz core), as stated in the project scope",
    [int]$BudgetMiB = 1024
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$exe = @((Join-Path $root "biocompute_backend.exe"), (Join-Path $root "build\Release\biocompute_backend.exe")) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { Write-Host "biocompute_backend.exe not found next to this script's package." -ForegroundColor Red; exit 1 }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = Join-Path (Get-Location) "fermi-evidence-$stamp"
New-Item -ItemType Directory -Force $out | Out-Null
$steps = New-Object System.Collections.Generic.List[object]

function Step([string]$name, [string[]]$arguments) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    $log = Join-Path $out "$name.log"
    $t0 = Get-Date
    # UTF-8 log (Tee-Object in PowerShell 5.1 would write UTF-16)
    & $exe @arguments 2>&1 | ForEach-Object { $line = "$_"; Add-Content -Path $log -Value $line -Encoding UTF8; $line } | Where-Object { -not $_.StartsWith("BCJSON ") } | Write-Host
    $code = $LASTEXITCODE
    $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $steps.Add([pscustomobject]@{ step = $name; exit_code = $code; seconds = $secs; log = "$name.log" })
    $color = if ($code -eq 0) { "Green" } else { "Yellow" }
    Write-Host "$name finished with exit code $code in $secs s" -ForegroundColor $color
    return $code
}

# --- system record (for the evidence, nothing is changed) ------------------------------------
$sys = @()
$sys += "date=" + (Get-Date).ToString("o")
$sys += "session=" + $env:SESSIONNAME + "  (RDP-Tcp#N means Remote Desktop; Console or empty means local/service)"
try { $os = Get-CimInstance Win32_OperatingSystem; $sys += "os=" + $os.Caption + " " + $os.Version } catch { $sys += "os=unavailable" }
try { $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; $sys += "cpu=" + $cpu.Name } catch { $sys += "cpu=unavailable" }
try { Get-CimInstance Win32_VideoController | ForEach-Object { $sys += "gpu=" + $_.Name + " driver=" + $_.DriverVersion + " status=" + $_.Status } } catch { $sys += "gpu=unavailable" }
$smi = @((Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source, "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe") | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
function Telemetry([string]$tag) {
    if (-not $smi) { return "telemetry_$tag=unavailable (nvidia-smi not found)" }
    $q = & $smi --query-gpu=name,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu,memory.used --format=csv,noheader 2>&1
    return "telemetry_$tag=" + (($q | Out-String).Trim())
}
$sys += Telemetry "start"
$sys | Set-Content (Join-Path $out "system.txt") -Encoding UTF8
Get-Content (Join-Path $root "SOURCE_COMMIT.txt") -ErrorAction SilentlyContinue | Set-Content (Join-Path $out "SOURCE_COMMIT.txt")

# --- adapter detection -------------------------------------------------------------------------
& $exe list --json 2>$null | Set-Content (Join-Path $out "adapters.json") -Encoding UTF8
$inv = Get-Content (Join-Path $out "adapters.json") -Raw | ConvertFrom-Json
if ($CiSoftwareSmoke) {
    $pick = @($inv.adapters | Where-Object { $_.backend -eq "dx11" -and $_.software }) | Select-Object -First 1
} else {
    $dx = @($inv.adapters | Where-Object { $_.backend -eq "dx11" -and -not $_.software })
    $pick = $dx | Where-Object { $_.vendor_id -eq "0x10de" -and $_.name -like "*$AdapterName*" } | Select-Object -First 1
}
if (-not $pick) {
    Write-Host "No Direct3D 11 hardware adapter named '*$AdapterName*' was found. Adapters seen:" -ForegroundColor Red
    $inv.adapters | ForEach-Object { Write-Host ("  {0}[{1}] {2} vendor={3} software={4}" -f $_.backend, $_.index, $_.name, $_.vendor_id, $_.software) }
    Write-Host "Over Remote Desktop, the GPU may need the policy 'Use hardware graphics adapters for all Remote Desktop Services sessions'." -ForegroundColor Yellow
    exit 1
}
Write-Host ("Selected: Direct3D 11 adapter {0}: {1} ({2} MiB, driver {3})" -f $pick.index, $pick.name, [math]::Round($pick.dedicated_vram_bytes / 1MB), $pick.driver_version) -ForegroundColor Green
$hwFlag = if ($CiSoftwareSmoke) { "--allow-software" } else { "--require-hardware" }
$dev = @("--backend", "dx11", "--adapter", [string]$pick.index, $hwFlag, "--budget-mib", [string]$BudgetMiB, "--cache-dir", (Join-Path $out "shader-cache"))
$cache = Join-Path $out "kernel-cache.tsv"
$peak = @("--peak-gflops", [string]$PeakGflops, "--peak-source", $PeakSource)

# --- run -----------------------------------------------------------------------------------------
Step "01-validate" (@("validate") + $dev + @("--out", (Join-Path $out "validate"))) | Out-Null
Step "02-memtest" (@("memtest") + $dev + @("--out", (Join-Path $out "memtest"))) | Out-Null
if (-not $SkipTune) {
    $tuneShapes = if ($Shapes) { $Shapes } else { "1024x1024x1024,2048x2048x2048,1024x640x640,1024x2560x640,1023x1025x1027,4096x4096x4096" }
    Step "03-tune" (@("tune", "--level", $TuneLevel, "--repeats", "7", "--tuning-cache", $cache, "--shapes", $tuneShapes) + $dev + $peak + @("--out", (Join-Path $out "tune"))) | Out-Null
}
$suite = if ($Quick) { "quick" } else { "fermi" }
$shapeArgs = if ($Shapes) { @("--shapes", $Shapes) } else { @() }
Step "04-benchmark-$suite" (@("bench", "--suite", $suite, "--warmup", "3", "--repeats", "10", "--tuning-cache", $cache) + $shapeArgs + $dev + $peak + @("--out", (Join-Path $out "benchmark"))) | Out-Null
if (-not $SkipStress) {
    $minutes = if ($Quick -and -not $PSBoundParameters.ContainsKey("StressMinutes")) { 5 } else { $StressMinutes }
    $stressShape = if ($CiSoftwareSmoke) { "128x128x128" } else { "2048x2048x2048" }
    Step "05-stability-$($minutes)min" (@("stress", "--minutes", [string]$minutes, "--kernel", "auto", "--shapes", $stressShape, "--validate-every", "10", "--tuning-cache", $cache) + $dev + @("--out", (Join-Path $out "stability"))) | Out-Null
}
Add-Content (Join-Path $out "system.txt") (Telemetry "end")

# --- summary ----------------------------------------------------------------------------------
$md = @("# BioCompute DX11 Project Fermi hardware evidence", "", "Adapter: $($pick.name) (Direct3D 11 index $($pick.index), driver $($pick.driver_version))  ",
        $(if ($CiSoftwareSmoke) { "Validation class: SOFTWARE (CI smoke on WARP; not hardware evidence)  " } else { "Validation class: physical-hardware (software adapters were refused)  " }), "Package commit: $((Get-Content (Join-Path $root 'SOURCE_COMMIT.txt') -ErrorAction SilentlyContinue) -join '')", "",
        "| Step | Exit code | Seconds |", "|---|---:|---:|")
foreach ($s in $steps) { $md += "| $($s.step) | $($s.exit_code) | $($s.seconds) |" }
$bench = Join-Path $out "benchmark\benchmark.json"
if (Test-Path $bench) {
    $b = Get-Content $bench -Raw | ConvertFrom-Json
    $md += ""; $md += "## Best validated kernel per shape (median GPU time)"; $md += ""
    $md += "| Shape | Fastest kernel | GFLOP/s | % of $PeakGflops | F9 choice | F9 GFLOP/s |"; $md += "|---|---|---:|---:|---|---:|"
    foreach ($w in $b.winners) {
        $pct = if ($w.fastest_gflops) { [math]::Round(100 * $w.fastest_gflops / $PeakGflops, 1) } else { "" }
        $md += ("| {0}x{1}x{2} | {3} | {4:N1} | {5} | {6} | {7:N1} |" -f $w.m, $w.n, $w.k, $w.fastest_measured, $w.fastest_gflops, $pct, $w.f9_choice, $w.f9_gflops)
    }
    $md += ""; $md += "Isolated GEMM utilisation only; not full-model training MFU. Full per-kernel table: benchmark\benchmark.md / .csv."
}
$md += ""; $md += "Steps that exit non-zero are reported, not hidden. Targets in docs/DX11-FERMI-V01.md are goals, not results."
$md | Set-Content (Join-Path $out "SUMMARY.md") -Encoding UTF8
$steps | ConvertTo-Json | Set-Content (Join-Path $out "steps.json") -Encoding UTF8
$zip = "$out.zip"
Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip -Force
Write-Host ""
Write-Host "Evidence: $zip" -ForegroundColor Green
Write-Host "Review it, then send it back. It contains logs, JSON/CSV/Markdown and adapter details; no personal files."
$failed = @($steps | Where-Object { $_.exit_code -ne 0 }).Count
exit $failed
