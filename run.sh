#!/usr/bin/env bash
set -e
PARADAG_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
benchmark=${1:-qwen2_5_0_5b}
threads=${2:-14}
case "$benchmark" in
  legosim_*) exec "$PARADAG_ROOT/scripts/run_legosim_benchmark.sh" "$benchmark" "$threads" "${3:-outputs/$benchmark.json}" ;;
esac
cd "$PARADAG_ROOT"
exec ./build/chiplet_sim --benchmark-dir "benchmark/$benchmark" \
  --threads "$threads" --report-json "${3:-outputs/$benchmark.json}"
