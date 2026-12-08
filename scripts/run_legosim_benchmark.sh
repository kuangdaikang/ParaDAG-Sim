#!/usr/bin/env bash
# Run ParaDAG's LEGOSim-derived workloads inside dafa1307cc37.
set -e
PARADAG_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workload=${1:-bfs}
workload=${workload#legosim_}
case "$workload" in
  bfs|matmul|mlp|transformer) ;;
  *) echo 'usage: run_legosim_benchmark.sh [bfs|matmul|mlp|transformer] [threads] [report.json]' >&2; exit 2 ;;
esac
export CTP_SNIPER_ROOT="$PARADAG_ROOT/backend/snipersim"
export CTP_GPGPUSIM_ROOT="$PARADAG_ROOT/backend/gpgpu-sim_distribution"
export CTP_GPGPUSIM_BUILD=release
export CTP_CUDA_INSTALL_PATH=/usr/local/cuda
export CTP_POPNET_BIN="$PARADAG_ROOT/backend/popnet_chiplet/build/popnet"
export PATH="$CTP_CUDA_INSTALL_PATH/bin:$PATH"
cd "$PARADAG_ROOT"
make -C "benchmark/legosim_$workload" -j4
exec ./build/chiplet_sim --benchmark-dir "benchmark/legosim_$workload" \
  --threads "${2:-14}" --report-json "${3:-outputs/legosim_$workload.json}"
