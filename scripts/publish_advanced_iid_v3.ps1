# Commit only the numerical fix and its versioned IID execution files.
param(
    [switch]$NoPush,
    [string]$CommitMessage = 'Corrige overflow Ghostbuster com float64 e versiona execucao IID v3'
)
$ErrorActionPreference = 'Stop'
$HorusIidPaths = @(
    'configs/experiments/advanced_iid_execution_v3.yaml'
    'src/horus_benchmark/detectors/ghostbuster_adapted.py'
    'src/horus_benchmark/evaluation/advanced_iid.py'
    'src/horus_benchmark/evaluation/advanced_campaign.py'
    'scripts/run_advanced_abaporu.sh'
    'scripts/publish_advanced_iid_v3.ps1'
    'tests/test_ghostbuster_adapted.py'
    'tests/test_advanced_iid.py'
    'tests/test_advanced_submit.py'
    'experiments/03_iid_baselines/IID_INTEGRAL_ABAPORU_V2.md'
    'experiments/03_iid_baselines/IID_INTEGRAL_ABAPORU_V3.md'
    'experiments/03_iid_baselines/ADVANCED_ABAPORU.md'
)
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $HorusBranch = git branch --show-current
    if ($LASTEXITCODE -ne 0 -or $HorusBranch.Trim() -ne 'main') {
        throw 'Run this helper from the main branch; nothing was staged or pushed.'
    }
    git add -- $HorusIidPaths
    if ($LASTEXITCODE -ne 0) { throw 'git add failed; nothing was pushed.' }
    git diff --cached --quiet -- $HorusIidPaths
    if ($LASTEXITCODE -eq 1) {
        git commit --only -m $CommitMessage -- $HorusIidPaths
        if ($LASTEXITCODE -ne 0) { throw 'git commit failed; nothing was pushed.' }
    } elseif ($LASTEXITCODE -ne 0) {
        throw 'Could not inspect the staged implementation files.'
    }
    if (-not $NoPush) {
        git push origin main
        if ($LASTEXITCODE -ne 0) { throw 'Push failed; the local commit was preserved.' }
    }
} finally {
    Pop-Location
}
