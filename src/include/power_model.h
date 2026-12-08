#pragma once

#include <cstdint>
#include <string>

#include "benchmark_loader.h"
#include "parallel_stage_simulator.h"

namespace ctp {

struct StagePowerBreakdown {
    std::string stage_id;
    uint32_t chiplet_id = 0;
    std::string chiplet_type;
    uint64_t duration_ns = 0;
    uint64_t sim_start_ns = 0;
    uint64_t sim_end_ns = 0;

    double dynamic_compute_mw = 0.0;
    double dynamic_mem_mw = 0.0;
    double dynamic_ctrl_mw = 0.0;
    double dynamic_total_mw = 0.0;

    double dynamic_energy_nj = 0.0;
};

class PowerModel {
public:
    static StagePowerBreakdown evaluate_stage(
        const BenchmarkCase& bench, const StageSimResult& stage_result);

    static double interconnect_energy_nj(
        const BenchmarkCase& bench, const TransferSimResult& transfer);

};

} // namespace ctp
