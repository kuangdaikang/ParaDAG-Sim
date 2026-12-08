#!/usr/bin/env bash
# Parallel runner for Section 5 DSE cases.
#
# Each case runs:
#   python3 scripts/run_dse_experiments.py --use-stage-cache --case <id> --skip-existing \
#     > outputs/dse/<id>.log 2>&1
#
# Usage (from ParaDAG-Sim repo root):
#   bash scripts/run_dse_parallel.sh              # default: 4 parallel jobs
#   bash scripts/run_dse_parallel.sh -j 8         # 8 parallel jobs
#   bash scripts/run_dse_parallel.sh --dry-run    # list cases only
#   bash scripts/run_dse_parallel.sh --section 5.1

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

JOBS=4
DRY_RUN=0
SECTIONS=()

usage() {
    cat <<'EOF'
Usage: bash scripts/run_dse_parallel.sh [OPTIONS]

Options:
  -j, --jobs N       Max parallel jobs (default: 4)
  --section SEC      Run only one section: 5.1, 5.2, or 5.3 (repeatable)
  --dry-run          Print selected case IDs without running
  -h, --help         Show this help

Notes:
  - Always passes --use-stage-cache and --skip-existing to run_dse_experiments.py
  - Section 5.2 includes g1–g5 (each case has its own report)
  - Logs: outputs/dse/<case_id>.log
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -j|--jobs)
            JOBS="${2:?missing value for $1}"
            shift 2
            ;;
        --section)
            SECTIONS+=("${2:?missing value for --section}")
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid --jobs value: $JOBS" >&2
    exit 1
fi

readarray -t CASE_IDS < <(
    python3 - "$ROOT" "${SECTIONS[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
sections = set(sys.argv[2:]) if len(sys.argv) > 2 else {"5.1", "5.2", "5.3"}

manifest = json.loads((root / "benchmark/dse/manifest.json").read_text(encoding="utf-8"))
for item in manifest["cases"]:
    sec = item.get("section")
    if sec not in sections:
        continue
    case_id = item["case_id"]
    print(case_id)
PY
)

if [[ ${#CASE_IDS[@]} -eq 0 ]]; then
    echo "no cases selected" >&2
    exit 1
fi

mkdir -p outputs/dse

echo "Selected ${#CASE_IDS[@]} case(s), max parallel jobs: $JOBS"
for case_id in "${CASE_IDS[@]}"; do
    echo "  $case_id"
done

if [[ "$DRY_RUN" -eq 1 ]]; then
    exit 0
fi

running=0
failed=0
pids=()
case_for_pid=()

run_one() {
    local case_id="$1"
    local log_path="outputs/dse/${case_id}.log"
    echo "[start] $case_id -> $log_path"
    if python3 scripts/run_dse_experiments.py \
        --use-stage-cache \
        --case "$case_id" \
        --skip-existing \
        >"$log_path" 2>&1; then
        echo "[done]  $case_id"
        return 0
    fi
    echo "[fail]  $case_id (see $log_path)" >&2
    return 1
}

for case_id in "${CASE_IDS[@]}"; do
    while (( running >= JOBS )); do
        for i in "${!pids[@]}"; do
            pid="${pids[$i]}"
            if ! kill -0 "$pid" 2>/dev/null; then
                if wait "$pid"; then
                    :
                else
                    failed=$((failed + 1))
                fi
                unset 'pids[i]'
                running=$((running - 1))
            fi
        done
        # Compact sparse array after unset.
        pids=("${pids[@]:-}")
        sleep 0.2
    done

    run_one "$case_id" &
    pid=$!
    pids+=("$pid")
    case_for_pid["$pid"]="$case_id"
    running=$((running + 1))
done

for pid in "${pids[@]}"; do
    if wait "$pid"; then
        :
    else
        failed=$((failed + 1))
    fi
done

if (( failed > 0 )); then
    echo "finished with $failed failure(s)" >&2
    exit 1
fi

echo "all ${#CASE_IDS[@]} case(s) finished successfully"
