param(
    [string]$Baseline = "benchmarks/baselines/aic2026_local_baseline.json",
    [switch]$EnableQaVideoRerank,
    [switch]$RunBestProfile,
    [switch]$RebuildTextIndex
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir = "benchmarks/results/research_$stamp"
New-Item -ItemType Directory -Force $outDir | Out-Null

Write-Host "[1/7] First-party tests"
python -m pytest -q tests

Write-Host "[2/7] Compile / JavaScript checks"
python -m compileall -q src scripts
node --check ui/app.js
node --check ui/kis.js
node --check ui/qa.js

Write-Host "[3/7] Validate current local corpus/indexes"
python scripts/validate_kis_data.py

Write-Host "[4/7] Competition-profile candidate on the CURRENT index"
$competition = Join-Path $outDir "competition.json"
$gate = Join-Path $outDir "competition.gate.json"
if ($EnableQaVideoRerank) {
    $env:AIC_QA_RERANK_CANDIDATE_VIDEOS = "1"
} else {
    Remove-Item Env:AIC_QA_RERANK_CANDIDATE_VIDEOS -ErrorAction SilentlyContinue
}
python -B scripts/evaluate_aic2026.py run `
    --manifest benchmarks/aic2026_eval_manifest.json `
    --output $competition `
    --profile competition `
    --compare-to $Baseline `
    --comparison-output $gate

if ($RebuildTextIndex) {
    Write-Host "[5/7] Backup + rebuild Unicode text index (schema v6)"
    $db = "data/index_kis_text/kis_text.sqlite3"
    if (Test-Path $db) {
        Copy-Item $db "$db.pre_v6_$stamp.bak"
    }
    python scripts/build_kis_text_index.py --auto --replace
    python scripts/validate_kis_data.py
} else {
    Write-Host "[5/7] Text-index rebuild skipped. Use -RebuildTextIndex after accepting the current-index code candidate."
}

if ($RunBestProfile) {
    Write-Host "[6/7] Research BEST profile ablation"
    $env:AIC_QA_RERANK_CANDIDATE_VIDEOS = "1"
    $best = Join-Path $outDir "best.json"
    python -B scripts/evaluate_aic2026.py run `
        --manifest benchmarks/aic2026_eval_manifest.json `
        --output $best `
        --profile best
    python scripts/compare_research_snapshots.py $competition $best --only kis qa trake
} else {
    Write-Host "[6/7] BEST-profile ablation skipped. Use -RunBestProfile to test adaptive fusion + QA local-evidence reranking."
}

Write-Host "[7/7] Done"
Write-Host "Results: $outDir"
Write-Host "Do NOT promote research settings to competition defaults unless the real-data metrics/holdout improve."
