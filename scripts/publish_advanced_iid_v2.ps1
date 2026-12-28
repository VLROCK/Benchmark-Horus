# Commits only this implementation's files; other local changes stay untouched.
param(
    [switch]$NoPush,
    [string]$CommitMessage = 'Adiciona metricas operacionais e IID integral com Ghostbuster isolado'
)
$ErrorActionPreference = 'Stop'
$HorusIidPaths = @(
    'configs/experiments/advanced_iid_execution_v2.yaml'
    'src/horus_benchmark/metrics/operating_points.py'
    'src/horus_benchmark/evaluation/advanced_iid.py'
    'src/horus_benchmark/evaluation/advanced_runner.py'
    'src/horus_benchmark/evaluation/advanced_campaign.py'
    'src/horus_benchmark/evaluation/summarize_advanced.py'
    'scripts/run_advanced_abaporu.sh'
    'scripts/submit_advanced_abaporu.sh'
    'scripts/publish_advanced_iid_v2.ps1'
    'tests/test_operating_points.py'
    'tests/conftest.py'
    'tests/test_advanced_iid.py'
    'tests/test_advanced_campaign.py'
    'tests/test_advanced_stage_wait.py'
    'tests/test_advanced_submit.py'
    'tests/test_summarize_advanced.py'
    'experiments/03_iid_baselines/IID_INTEGRAL_ABAPORU_V2.md'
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
