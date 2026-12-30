# Publish only the parallel/checkpoint implementation, tests and execution docs.
param(
    [switch]$NoPush,
    [string]$CommitMessage = 'Paraleliza busca Ghostbuster com checkpoints e execucao IID v4'
)
$ErrorActionPreference = 'Stop'
$HorusIidPaths = @(
    'pyproject.toml'
    'configs/experiments/advanced_iid_execution_v4.yaml'
    'configs/experiments/ghostbuster_execution_v1.yaml'
    'src/horus_benchmark/detectors/ghostbuster_adapted.py'
    'src/horus_benchmark/detectors/ghostbuster_execution.py'
    'src/horus_benchmark/evaluation/advanced_runner.py'
    'src/horus_benchmark/evaluation/advanced_iid.py'
    'src/horus_benchmark/evaluation/advanced_campaign.py'
    'scripts/run_advanced_abaporu.sh'
    'scripts/submit_advanced_abaporu.sh'
    'scripts/publish_advanced_iid_v4.ps1'
    'tests/test_ghostbuster_execution.py'
    'tests/test_advanced_iid.py'
    'tests/test_advanced_submit.py'
    'experiments/03_iid_baselines/IID_INTEGRAL_ABAPORU_V3.md'
    'experiments/03_iid_baselines/IID_INTEGRAL_ABAPORU_V4.md'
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
