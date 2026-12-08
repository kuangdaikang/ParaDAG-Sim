#pragma once

#include <vector>

#include "benchmark_loader.h"
#include "dag_scheduler.h"
#include "parallel_stage_simulator.h"

namespace ctp {

// Replay one trace from the analytical schedule and replace communication edge
// costs. Local stage results are untouched; the caller rebuilds the final DAG
// timeline with these sampled costs, without another network replay.
// Returns PopNet bridge wall time in seconds (0 when there are no transfers).
double refine_transfers_with_popnet_bridge(
    const BenchmarkCase& bench,
    std::vector<TransferSimResult>& transfers,
    const DAGScheduleResult& dag_analytic);

} // namespace ctp
