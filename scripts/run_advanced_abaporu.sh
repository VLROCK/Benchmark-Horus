#!/usr/bin/env bash
# Run inside the repository after ssh abaporu. This script waits between stages.
# A failed stage exits this script (never the interactive parent terminal).
set -euo pipefail
phase="${1:-}"
source scripts/abaporu_advanced_env.sh
root=results/evaluation/n2-advanced-v1
mkdir -p results/logs results/tmp "$root/jobs"
cpu_concurrent="${HORUS_CPU_CONCURRENT:-4}"
gpu_concurrent="${HORUS_GPU_CONCURRENT:-2}"
stage() {
  local name="$1" hardware="$2" concurrent="$3" active ids left
  local marker_grace="${HORUS_COMPLETION_GRACE_SECONDS:-120}" deadline remaining delay
  if [[ ! "$marker_grace" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "HORUS_COMPLETION_GRACE_SECONDS must be a nonnegative integer." >&2
    return 2
  fi
  echo "Starting stage: $name ($hardware; max concurrent=$concurrent)"
  bash scripts/submit_advanced_abaporu.sh "$name" "$hardware" "$concurrent"
  ids="$(paste -sd, "results/tmp/advanced-$name.jobs" 2>/dev/null || true)"
  while true; do
    left="$("$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_campaign pending \
      --plan "$root/jobs/$name.csv")"
    if [[ -z "$left" ]]; then echo "Completed stage: $name"; return 0; fi
    active="$(squeue -h -j "$ids" -o '%i %T %R' 2>/dev/null || true)"
    if [[ -z "$active" ]]; then
      # A finished worker's marker may take longer than a few seconds to become
      # visible on another node. Keep validating the pinned markers until a
      # bounded deadline; scheduler success alone never replaces them.
      deadline=$((SECONDS + marker_grace))
      echo "Waiting up to ${marker_grace}s for completion markers: $name"
      while true; do
        left="$("$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_campaign pending \
          --plan "$root/jobs/$name.csv")"
        if [[ -z "$left" ]]; then echo "Completed stage: $name"; return 0; fi
        remaining=$((deadline - SECONDS))
        if (( remaining <= 0 )); then break; fi
        delay=5
        if (( remaining < delay )); then delay="$remaining"; fi
        sleep "$delay"
      done
      echo "Stage $name has unfinished commands and no active allocations." >&2
      echo "Pending command ranges: $left" >&2
      echo "Completion markers: $root/jobs/completed/$name/" >&2
      sacct -j "$ids" --format=JobID,State,ExitCode,Elapsed >&2 || true
      echo "Inspect results/logs/horus-adv-*; rerun this phase after fixing the cause." >&2
      return 1
    fi
    echo "Waiting: $name"
    echo "$active"
    sleep 30
  done
}
check_detectors() {
  local name="$1" runs="$root/runs"
  if [[ "$name" == common ]]; then runs="$root/common_prefix/runs"; fi
  local plan="$root/plans/$name.csv"
  if [[ "$name" == iid ]]; then plan="$root/plans/iid-operational-v2.csv"; fi
  "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_runner check \
    --plan "$plan" --output "$runs"
}
case "$phase" in
  install)
    /usr/bin/python3.11 -m venv "$HORUS_ADV_ENV"
    "$HORUS_ADV_PYTHON" -m pip install -e '.[advanced,dev]'
    "$HORUS_ADV_PYTHON" -m pip check
    "$HORUS_ADV_PYTHON" -m pytest -p no:cacheprovider -q \
      tests/test_advanced_campaign.py tests/test_advanced_stage_wait.py tests/test_classical_adapted.py \
      tests/test_lm_probability.py tests/test_ghostbuster_adapted.py \
      tests/test_summarize_advanced.py tests/test_robustness_attacks.py \
      tests/test_robustness_runner.py tests/test_robustness_summary.py \
      tests/test_native_cache.py tests/test_ghostbuster_scale.py \
      tests/test_operating_points.py tests/test_advanced_iid.py tests/test_advanced_submit.py
    "$HORUS_ADV_PYTHON" -m pip freeze > "$root/environment.freeze.txt"
    ;;
  download)
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.lm_cache download \
      --config configs/detectors/lm_pairs_v1.yaml --lock "$root/models.lock.json" \
      --cache-dir "$HF_HUB_CACHE"
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.linguistic_cache download \
      --resources "$STANZA_RESOURCES_DIR"
    "$HORUS_ADV_PYTHON" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download('neuralmind/bert-base-portuguese-cased',
                  revision='94d69c95f98f7d5b2a8700c420230ae10def0baa',
                  cache_dir=os.environ['HF_HUB_CACHE'],
                  allow_patterns=['config.json', 'vocab.txt', 'tokenizer*.json',
                                  'special_tokens_map.json', 'added_tokens.json'])
PY
    ;;
  prepare) stage prepare cpu 1 ;;
  pilot)
    stage lm-pilot gpu 1
    stage pos-pilot cpu 1
    stage lm-merge-pilot cpu 1
    stage pos-merge-pilot cpu 1
    stage cpu-pilot cpu 1
    echo "Resource pilot ready: $root/cache/pilot/*/shards/*.json and $root/cpu_pilot.json"
    ;;
  cache)
    stage cache-seed cpu 1
    stage lm-native gpu "$gpu_concurrent"
    stage pos-native-reuse cpu "$cpu_concurrent"
    stage lm-merge-native cpu "$cpu_concurrent"
    stage pos-merge-native cpu 1
    stage cache-check cpu 1
    ;;
  ghost-scale)
    stage ghost-scale-plan cpu 1
    stage ghost-scale-small cpu 1
    stage ghost-scale-large cpu 1
    stage ghost-scale-check cpu 1
    echo "Scale reports ready: $root/ghost_scale_v1/summary.json"
    ;;
  cache-and-scale)
    bash scripts/run_advanced_abaporu.sh cache
    bash scripts/run_advanced_abaporu.sh ghost-scale
    ;;
  export-scale)
    destination="$root/scale_report"
    mkdir -p "$destination"
    cp "$root/pilot_reuse.json" "$root/cache_verification.json" "$root/cpu_pilot.json" "$destination/"
    cp "$root/ghost_scale_v1/manifest.json" "$destination/scale_manifest.json"
    cp "$root/ghost_scale_v1/summary.json" "$destination/scale_summary.json"
    for size in 1200 4800; do
      mkdir -p "$destination/level-$size"
      cp "$root/ghost_scale_v1/level-$size/result.json" \
         "$root/ghost_scale_v1/level-$size/progress.json" "$destination/level-$size/"
    done
    echo "Metadata ready for Git: $destination"
    ;;
  scale-status)
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.ghostbuster_scale status \
      --config configs/experiments/ghostbuster_scale_n2_v1.yaml
    ;;
  iid-first)
    stage iid-v2-plan cpu 1
    stage iid-v2-first cpu 1
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_iid first
    ;;
  iid|iid-integral)
    bash scripts/run_advanced_abaporu.sh iid-first
    stage iid-v2-standard cpu "$cpu_concurrent"
    stage iid-v2-ghost cpu "${HORUS_GHOST_CONCURRENT:-1}"
    stage iid-v2-check cpu 1
    stage iid-v2-summary-plan cpu 1
    stage iid-v2-summary cpu "$cpu_concurrent"
    stage iid-v2-summary-merge cpu 1
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_iid export
    ;;
  iid-status)
    squeue -u "$USER"
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_iid status
    ;;
  iid-export)
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.advanced_iid export
    ;;
  ood|compound)
    stage "$phase-plan" cpu 1
    stage "$phase" cpu "$cpu_concurrent"
    check_detectors "$phase"
    ;;
  common)
    stage common-prefix cpu 1
    stage lm-common gpu "$gpu_concurrent"
    stage pos-common cpu "$cpu_concurrent"
    stage lm-merge-common cpu "$cpu_concurrent"
    stage pos-merge-common cpu 1
    stage common-plan cpu 1
    stage common cpu "$cpu_concurrent"
    check_detectors common
    stage contrast cpu "$cpu_concurrent"
    ;;
  attacks)
    stage attacks cpu 1
    "$HORUS_ADV_PYTHON" -m horus_benchmark.robustness.prepare check --output "$root/attacks"
    ;;
  attack-cache)
    stage lm-attacks gpu "$gpu_concurrent"
    stage pos-attacks cpu "$cpu_concurrent"
    stage lm-merge-attacks cpu "$cpu_concurrent"
    stage pos-merge-attacks cpu "$cpu_concurrent"
    ;;
  robustness)
    stage robustness-plan cpu 1
    stage robustness-cpu cpu "$cpu_concurrent"
    stage robustness-bert gpu 1
    "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.robustness_runner check \
      --plan-dir "$root/plans/robustness" --output "$root/robustness/runs"
    stage robustness-summary cpu "$cpu_concurrent"
    stage robustness-merge cpu 1
    ;;
  reports)
    plans=()
    for name in iid ood compound; do
      check_detectors "$name"
      if [[ "$name" == iid ]]; then plans+=("$root/plans/iid-operational-v2.csv")
      else plans+=("$root/plans/$name.csv"); fi
    done
    export HORUS_SUMMARY_PLAN="$root/plans/summary.csv"
    if [[ ! -f "$HORUS_SUMMARY_PLAN" ]]; then
      "$HORUS_ADV_PYTHON" -m horus_benchmark.evaluation.summarize_advanced plan \
        --config "$HORUS_ADV_CONFIG" --plan "${plans[@]}" --output "$HORUS_SUMMARY_PLAN"
    fi
    stage summary cpu "$cpu_concurrent"
    stage summary-merge cpu 1
    stage errors cpu 1
    ;;
  status)
    squeue -u "$USER"
    sacct -u "$USER" --starttime "$(date -d '14 days ago' +%F)" \
      --format=JobID,JobName%24,State,ExitCode,Elapsed
    for name in iid ood compound common; do
      plan="$root/plans/$name.csv"
      if [[ "$name" == iid ]]; then plan="$root/plans/iid-operational-v2.csv"; fi
      if [[ -f "$plan" ]]; then check_detectors "$name" || true; fi
    done
    ;;
  *)
    echo "Usage: bash scripts/run_advanced_abaporu.sh install|prepare|download|pilot|cache|ghost-scale|cache-and-scale|scale-status|export-scale|iid-first|iid-integral|iid-status|iid-export|iid|ood|compound|common|attacks|attack-cache|robustness|reports|status" >&2
    exit 2
    ;;
esac
