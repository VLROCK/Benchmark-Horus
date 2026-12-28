"""Exercise the real Bash stage controller with a simulated scheduler only."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


@pytest.fixture(scope="module")
def bash_binary():
    candidates = [os.environ.get("HORUS_TEST_BASH")]
    if os.name == "nt":
        candidates += [r"C:\Program Files\Git\bin\bash.exe",
                       r"C:\Program Files\Git\usr\bin\bash.exe"]
    candidates.append(shutil.which("bash"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            result = subprocess.run([candidate, "--version"], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    pytest.skip("A working Bash is required for the simulated stage controller")


def _run_stage(tmp_path, bash_binary, scenario, grace="120"):
    source = (Path(__file__).resolve().parents[1] /
              "scripts/run_advanced_abaporu.sh").read_text(encoding="utf-8")
    function = source[source.index("stage() {\n"):source.index("\ncheck_detectors() {")]
    # Inject a deterministic clock; real Bash SECONDS can tick during the
    # simulated sleeps and make the exact-deadline case intermittently fail.
    function = re.sub(r"\bSECONDS\b", "fixture_clock", function)
    jobs = tmp_path / "results/tmp/advanced-fixture.jobs"
    jobs.parent.mkdir(parents=True)
    jobs.write_text("123\n", encoding="utf-8")
    mocks = r'''
set -euo pipefail
fixture_clock=0
root=results/evaluation/n2-advanced-v1
HORUS_ADV_PYTHON=fixture_python
bash() { printf 'submit\n' >> events; }
squeue() {
  printf 'squeue\n' >> events
  if [[ "$HORUS_WAIT_SCENARIO" == active_then_complete ]]; then
    echo '123_0 RUNNING None'
  fi
}
sacct() { printf 'sacct\n' >> events; }
sleep() {
  printf 'sleep:%s\n' "$1" >> events
  fixture_clock=$((fixture_clock + $1))
}
fixture_python() {
  local count=0
  if [[ -f pending-count ]]; then read -r count < pending-count; fi
  count=$((count + 1))
  printf '%s\n' "$count" > pending-count
  printf 'pending\n' >> events
  case "$HORUS_WAIT_SCENARIO" in
    already_complete) ;;
    finish_between_queries|active_then_complete)
      if (( count == 1 )); then echo '0|0'; fi ;;
    delayed_markers)
      if (( count < 11 )); then echo '0|0'; fi ;;
    marker_at_deadline)
      if (( count < 26 )); then echo '0|0'; fi ;;
    incomplete) echo '0|0' ;;
    pending_error) echo 'Changed job plan' >&2; return 2 ;;
    recheck_error)
      if (( count == 1 )); then echo '0|0'; else
        echo 'Completion marker references another job plan' >&2; return 2
      fi ;;
    *) return 9 ;;
  esac
  return 0
}
'''
    code = mocks + "\n" + function + "\nstage fixture cpu 1\n"
    result = subprocess.run([bash_binary, "--noprofile", "--norc"],
                            input=code.encode("utf-8"), cwd=tmp_path,
                            env={**os.environ, "HORUS_WAIT_SCENARIO": scenario,
                                 "HORUS_COMPLETION_GRACE_SECONDS": grace},
                            capture_output=True, timeout=15)
    events_path = tmp_path / "events"
    events = events_path.read_text(encoding="utf-8").splitlines() if events_path.exists() else []
    return result, events


@pytest.mark.parametrize("scenario", ["already_complete", "finish_between_queries",
                                     "delayed_markers", "marker_at_deadline",
                                     "active_then_complete"])
def test_completed_workers_advance_without_false_failure(tmp_path, bash_binary, scenario):
    result, events = _run_stage(tmp_path, bash_binary, scenario)
    assert result.returncode == 0, result.stderr.decode()
    assert b"Completed stage: fixture" in result.stdout
    assert events.count("submit") == 1
    assert "sacct" not in events
    if scenario == "already_complete":
        assert "squeue" not in events
    elif scenario == "finish_between_queries":
        assert events == ["submit", "pending", "squeue", "pending"]
    elif scenario == "delayed_markers":
        # The old four-second grace period failed on this 45-second delay.
        assert events.count("pending") == 11
        assert events.count("sleep:5") == 9
    elif scenario == "marker_at_deadline":
        assert events.count("pending") == 26
        assert events.count("sleep:5") == 24
    else:
        assert "sleep:30" in events


def test_absent_markers_remain_a_failure_even_with_no_queued_jobs(tmp_path, bash_binary):
    result, events = _run_stage(tmp_path, bash_binary, "incomplete", grace="12")
    assert result.returncode != 0
    assert b"Completed stage" not in result.stdout
    assert b"Stage fixture has unfinished commands" in result.stderr
    assert b"Pending command ranges: 0|0" in result.stderr
    assert events.count("sacct") == 1
    assert events.count("pending") == 5
    assert [event for event in events if event.startswith("sleep:")] == [
        "sleep:5", "sleep:5", "sleep:2"]


def test_zero_grace_rechecks_once_without_sleeping(tmp_path, bash_binary):
    result, events = _run_stage(tmp_path, bash_binary, "incomplete", grace="0")
    assert result.returncode == 1
    assert events.count("pending") == 2
    assert not any(event.startswith("sleep:") for event in events)


def test_invalid_grace_fails_before_submitting_work(tmp_path, bash_binary):
    result, events = _run_stage(tmp_path, bash_binary, "incomplete", grace="invalid")
    assert result.returncode == 2
    assert b"HORUS_COMPLETION_GRACE_SECONDS" in result.stderr
    assert events == []


@pytest.mark.parametrize("scenario", ["pending_error", "recheck_error"])
def test_invalid_completion_identity_is_not_accepted(tmp_path, bash_binary, scenario):
    result, events = _run_stage(tmp_path, bash_binary, scenario)
    assert result.returncode == 2
    assert b"Completed stage" not in result.stdout
    assert b"plan" in result.stderr
    assert "sacct" not in events
