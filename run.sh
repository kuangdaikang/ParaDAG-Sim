#!/usr/bin/env bash
set -e
PARADAG_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
benchmark=${1:-qwen2_5_0_5b}
threads=${2:-14}
cd "$PARADAG_ROOT"
exec ./build/chiplet_sim --benchmark-dir "benchmark/$benchmark" \
  --threads "$threads" --report-json "${3:-outputs/$benchmark.json}"
