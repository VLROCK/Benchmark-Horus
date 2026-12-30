"""Run the real submit script with fake Python/sbatch/squeue, no cluster calls."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest


def _submit(tmp_path, bash_binary, *, stage='iid-v4-plan', scenario='new', concurrency='2', ghost_time='48:00:00'):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    source = Path(__file__).resolve().parents[1] / 'scripts/submit_advanced_abaporu.sh'
    (scripts / source.name).write_text(source.read_text(encoding='utf-8'),
                                      encoding='utf-8', newline='\n')
    (scripts / 'abaporu_advanced_env.sh').write_text(
        'export HORUS_ADV_PYTHON=fixture_python.sh\n'
        'export HORUS_ADV_CONFIG=fixture.yaml\n'
        'export STANZA_RESOURCES_DIR=fixture-resources\n', encoding='utf-8', newline='\n')
    interpreter = tmp_path / 'fixture_python.sh'
    interpreter.write_text('#!/usr/bin/env bash\nexit 99\n', encoding='utf-8', newline='\n')
    interpreter.chmod(0o755)
    if scenario == 'active':
        prior = tmp_path / f'results/tmp/advanced-{stage}.jobs'
        prior.parent.mkdir(parents=True)
        prior.write_text('111\n')
    code = r'''
set -euo pipefail
fixture_python.sh() {
  case "$3" in
    jobs)
      printf 'plan\n' >> events
      while (( $# )); do
        if [[ "$1" == --output ]]; then
          shift
          printf 'fixture plan\n' > "$1"
        fi
        shift
      done ;;
    pending)
      printf 'pending\n' >> events
      if [[ "$HORUS_TEST_SCENARIO" == pending_error ]]; then
        echo 'fixture pending validation failed' >&2
        return 7
      fi
      if [[ "$HORUS_TEST_SCENARIO" != complete ]]; then echo '0|0,1'; fi ;;
    *) echo 'Unexpected fixture Python command' >&2; return 8 ;;
  esac
}
squeue() {
  printf 'squeue\n' >> events
  if [[ "$HORUS_TEST_SCENARIO" == active ]]; then echo '111_0 RUNNING'; fi
  return 0
}
sbatch() {
  printf 'sbatch\n' >> events
  printf '%s\n' "$*" >> sbatch-args
  if [[ "$HORUS_TEST_SCENARIO" == sbatch_error ]]; then
    echo 'fixture scheduling failure' >&2
    return 9
  fi
  echo '12345'
}
source scripts/submit_advanced_abaporu.sh "$HORUS_TEST_STAGE" cpu "$HORUS_TEST_CONCURRENCY"
'''
    result = subprocess.run([bash_binary, '--noprofile', '--norc'], input=code.encode(),
                            cwd=tmp_path, capture_output=True, timeout=15,
                            env={**os.environ, 'HORUS_TEST_SCENARIO': scenario,
                                 'HORUS_TEST_STAGE': stage, 'HORUS_TEST_CONCURRENCY': concurrency,
                                 'HORUS_ADV_PARTITION': 'h200', 'HORUS_ADV_QOS': '',
                                 'HORUS_GHOST_TIME': ghost_time})
    events_path = tmp_path / 'events'
    events = events_path.read_text().splitlines() if events_path.exists() else []
    return result, events


@pytest.mark.parametrize('stage', [
    'iid-v4-plan', 'iid-v4-first', 'iid-v4-standard', 'iid-v4-ghost',
    'iid-v4-check', 'iid-v4-summary-plan', 'iid-v4-summary', 'iid-v4-summary-merge',
    'cache-check', 'lm-native',
])
def test_versioned_and_legacy_stages_reach_the_scheduler(tmp_path, bash_binary, stage):
    result, events = _submit(tmp_path, bash_binary, stage=stage)
    assert result.returncode == 0, result.stderr.decode()
    assert events == ['plan', 'pending', 'sbatch']
    assert (tmp_path / f'results/tmp/advanced-{stage}.jobs').read_text().strip() == '12345'
    args = (tmp_path / 'sbatch-args').read_text()
    assert '--array=0,1%2' in args and '--partition=h200' in args
    assert f'HORUS_PLAN=results/evaluation/n2-advanced-v1/jobs/{stage}.csv' in args
    assert ('--time=48:00:00' in args) == (stage in {'iid-v4-first', 'iid-v4-ghost'})


def test_ghost_walltime_override_reaches_sbatch(tmp_path, bash_binary):
    result, _ = _submit(tmp_path, bash_binary, stage='iid-v4-first', ghost_time='72:00:00')
    assert result.returncode == 0, result.stderr.decode()
    assert '--time=72:00:00' in (tmp_path / 'sbatch-args').read_text()


@pytest.mark.parametrize('stage', ['../iid-v2', '2iid', 'iid_v2', 'iid;bad'])
def test_invalid_stage_is_rejected_with_an_explicit_message(tmp_path, bash_binary, stage):
    result, events = _submit(tmp_path, bash_binary, stage=stage)
    assert result.returncode == 2
    assert b'Invalid stage name:' in result.stderr
    assert events == []


def test_pending_validation_failure_cannot_look_like_nothing_to_do(tmp_path, bash_binary):
    result, events = _submit(tmp_path, bash_binary, scenario='pending_error')
    assert result.returncode == 7
    assert b'Cannot determine pending tasks' in result.stderr
    assert 'sbatch' not in events


def test_active_allocations_are_reattached_without_duplicate_submission(tmp_path, bash_binary):
    result, events = _submit(tmp_path, bash_binary, scenario='active')
    assert result.returncode == 0
    assert b'Reusing active allocations' in result.stdout
    assert events == ['plan', 'squeue']


def test_completed_plan_submits_nothing(tmp_path, bash_binary):
    result, events = _submit(tmp_path, bash_binary, scenario='complete')
    assert result.returncode == 0
    assert events == ['plan', 'pending']


def test_failed_sbatch_does_not_record_a_successful_submission(tmp_path, bash_binary):
    result, events = _submit(tmp_path, bash_binary, scenario='sbatch_error')
    assert result.returncode == 9
    assert events == ['plan', 'pending', 'sbatch']
    assert not (tmp_path / 'results/tmp/advanced-iid-v4-plan.jobs').exists()
