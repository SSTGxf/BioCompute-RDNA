<#
BioCompute Platform physical validation on Windows (RX 5700 XT reference machine).

Runs, on the CPU reference backend and on the selected Vulkan device:
  1. device inventory                 4. Python SDK tests (needs numpy)
  2. native C++ platform tests        5. quickstart, selftest and GEMM bench
  3. native CLI end-to-end test       6. optional Sinclair runs on the real BioLLM corpus
Every number written to the evidence folder is measured on this machine.
Nothing overclocks hardware or installs drivers.

Usage (PowerShell, from the extracted package folder):
  .\run_platform_tests.ps1                       # gpu:0
  .\run_platform_tests.ps1 -Device gpu:1
  .\run_platform_tests.ps1 -BioLLM C:\src\BioLLM -SinclairSteps 200
#>
param(
    [string]$Device = "gpu:0",
    [string]$BioLLM = "",
    [int]$SinclairSteps = 100,
    [int]$FullArchitectureSteps = 20,
    [switch]$SkipPython
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Bin = Join-Path $Root "bin"
$Lm = Join-Path $Bin "biocompute_lm.exe"
$Tests = Join-Path $Bin "bc_platform_tests.exe"
$Dll = Get-ChildItem $Bin -Filter "*biocompute*.dll" | Select-Object -First 1
if (-not $Dll) { throw "biocompute DLL not found in $Bin" }
$env:BIOCOMPUTE_LIBRARY = $Dll.FullName
$env:PYTHONPATH = Join-Path $Root "python"
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Out = Join-Path $Root "evidence-$Stamp"
New-Item -ItemType Directory -Force $Out | Out-Null
$Summary = [ordered]@{ timestamp = (Get-Date).ToString("o"); device = $Device; machine = $env:COMPUTERNAME; results = [ordered]@{} }

function Log($m) { Write-Host $m; Add-Content -Path (Join-Path $Out "run.log") -Value $m }

Log "== 1. Device inventory"
& $Lm info | Tee-Object -FilePath (Join-Path $Out "devices.json")
$Summary.devices = Get-Content (Join-Path $Out "devices.json") -Raw | ConvertFrom-Json

Log "== 2. Native platform tests"
$names = & $Tests --list
foreach ($dev in @("cpu:0", $Device)) {
    $pass = 0; $fail = 0; $skip = 0; $failed = @()
    foreach ($t in $names) {
        if ($dev -ne "cpu:0" -and -not $t.StartsWith("dev_")) { continue }
        $log = & $Tests $t $dev 2>&1
        $code = $LASTEXITCODE
        Add-Content -Path (Join-Path $Out "native-tests-$($dev.Replace(':','_')).log") -Value $log
        if ($code -eq 0) { $pass++ } elseif ($code -eq 77) { $skip++ } else { $fail++; $failed += $t }
    }
    Log "  $dev : passed=$pass failed=$fail skipped=$skip $($failed -join ', ')"
    $Summary.results["native_$dev"] = [ordered]@{ passed = $pass; failed = $fail; skipped = $skip; failures = $failed }
}

$python = Get-Command python -ErrorAction SilentlyContinue
if ($python -and -not $SkipPython) {
    Log "== 3. CLI end-to-end"
    foreach ($dev in @("cpu", $Device)) {
        $o = & python (Join-Path $Root "cli_end_to_end.py") $Lm $dev 2>&1
        Add-Content -Path (Join-Path $Out "cli-e2e.log") -Value $o
        $Summary.results["cli_e2e_$dev"] = $LASTEXITCODE
        Log "  $dev exit=$LASTEXITCODE"
    }
    Log "== 4. Python SDK tests"
    $env:BIOCOMPUTE_TEST_DEVICE = $Device
    $o = & python -m unittest discover -s (Join-Path $Root "python\tests") 2>&1
    Add-Content -Path (Join-Path $Out "python-sdk.log") -Value $o
    $Summary.results["python_sdk"] = $LASTEXITCODE
    Log "  exit=$LASTEXITCODE (needs: pip install numpy)"
    Log "== 5. Quickstart, selftest, bench"
    & python (Join-Path $Root "python\examples\quickstart.py") --device $Device --steps 10 2>&1 | Tee-Object -FilePath (Join-Path $Out "quickstart.log")
    & python -m biocompute selftest --device $Device 2>&1 | Tee-Object -FilePath (Join-Path $Out "selftest.json")
    $Summary.results["selftest"] = $LASTEXITCODE
} else {
    Log "Python not found or skipped: steps 3-5 (Python parts) skipped"
}
foreach ($n in 512, 1024, 2048) {
    & $Lm bench --device $Device --size $n --repeats 5 2>&1 | Tee-Object -Append -FilePath (Join-Path $Out "bench.jsonl")
}

if ($BioLLM -and (Test-Path (Join-Path $BioLLM "data\corpus.txt")) -and $python) {
    Log "== 6. Sinclair on the real BioLLM corpus"
    $prep = @"
import json, sys
import biocompute as bc
root = sys.argv[1]; out = sys.argv[2]
tok = bc.biollm.SinclairTokenizer.load(root + '/model/sinclair-v0.1/tokenizer.json')
cfg = bc.biollm.load_yaml(root + '/configs/sinclair.yaml')
ids = tok.encode(open(root + '/data/corpus.txt', encoding='utf-8').read())
n_val = int(len(ids) * bc.biollm.training_config(cfg)['val_frac'])
bc.data.TokenDataset(ids[:-n_val]).save(out + '/train.u32')
bc.data.TokenDataset(ids[-n_val:]).save(out + '/val.u32')
full = bc.biollm.model_config(cfg, tok.vocab_size)
json.dump(full, open(out + '/sinclair_full.json', 'w'))
json.dump(dict(full, n_layer=2, n_head=4, n_embd=128), open(out + '/sinclair_small.json', 'w'))
print(json.dumps({'tokens': len(ids), 'validation_tokens': n_val}))
"@
    $prep | Out-File -Encoding utf8 (Join-Path $Out "prep.py")
    & python (Join-Path $Out "prep.py") $BioLLM $Out | Tee-Object -FilePath (Join-Path $Out "corpus.json")
    Log "  small configuration, $SinclairSteps steps"
    & $Lm train --config (Join-Path $Out "sinclair_small.json") --train (Join-Path $Out "train.u32") --val (Join-Path $Out "val.u32") `
        --out (Join-Path $Out "small.bcpt") --device $Device --steps $SinclairSteps --batch 8 --lr 3e-4 --min-lr 3e-5 `
        --warmup 10 --log-every 10 --eval-every 50 --metrics (Join-Path $Out "small.jsonl") 2>&1 | Tee-Object -FilePath (Join-Path $Out "small-train.log")
    Log "  full Sinclair architecture (54.4M parameters), $FullArchitectureSteps steps, batch 8, context 128"
    & $Lm train --config (Join-Path $Out "sinclair_full.json") --train (Join-Path $Out "train.u32") --val (Join-Path $Out "val.u32") `
        --out (Join-Path $Out "full.bcpt") --device $Device --steps $FullArchitectureSteps --batch 8 --lr 3e-4 --min-lr 3e-5 `
        --warmup 5 --log-every 5 --eval-every $FullArchitectureSteps --metrics (Join-Path $Out "full.jsonl") 2>&1 | Tee-Object -FilePath (Join-Path $Out "full-train.log")
    $Summary.results["sinclair_full_exit"] = $LASTEXITCODE
}

$Summary | ConvertTo-Json -Depth 8 | Out-File -Encoding utf8 (Join-Path $Out "summary.json")
Log "Evidence written to $Out (attach the whole folder when reporting results)"
