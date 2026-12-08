#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "benchmark_loader.h"
#include "parallel_stage_simulator.h"
#include "power_model.h"

namespace ctp {

struct TimingEdge {
    std::string from_stage;
    std::string to_stage;
    std::string kind;                   // dependency or resource
    uint64_t transfer_ns = 0;           // cross-chiplet dependency transfer only
};

struct StageTimeline {
    std::string stage_id;
    uint32_t stage_index = 0;
    uint32_t chiplet_id = 0;
    uint64_t sim_start_ns = 0;          // earliest start in simulated time
    uint64_t sim_end_ns = 0;            // sim_start + duration
    uint64_t duration_ns = 0;           // stage compute duration
    uint64_t dag_ready_ns = 0;          // all predecessor data has arrived
    uint64_t chiplet_ready_ns = 0;      // previous stage on this chiplet has ended
    uint64_t resource_wait_ns = 0;      // start minus DAG readiness
    std::vector<TimingEdge> timing_parents; // every constraint binding at start
    std::string timing_parent;         // selected parent on a deterministic path
    std::string timing_parent_kind;
    bool on_critical_path = false;      // one deterministic simulated-time path
    double wall_sched_start_s = 0.0;    // dependency-ordered backend wall schedule
    double wall_sched_end_s = 0.0;
    bool on_wall_critical_path = false; // wall-time critical path (for sim speedup)
};

struct EdgeTimeline {
    std::string from_stage;
    std::string to_stage;
    uint64_t transfer_ns = 0;           // inter-chiplet transfer time (0 if same chiplet)
};

struct ChipletMetrics {
    uint32_t chiplet_id = 0;
    std::string name;
    std::string type;
    double stage_energy_nj = 0.0;
    double interconnect_energy_nj = 0.0;
    double energy_nj = 0.0;               // stage + explicit interconnect
    double avg_power_mw = 0.0;
    double peak_power_mw = 0.0;
    uint64_t busy_time_ns = 0;
    double utilization = 0.0;           // busy time / simulated makespan
};

struct DAGScheduleResult {
    uint64_t sequential_total_ns = 0;   // sum of all stage durations + all transfer durations
    uint64_t parallel_total_ns = 0;     // DAG critical path length
    uint64_t pipeline_period_ns = 0;    // steady-state frame spacing (chiplet-0 RX)
    double parallel_speedup = 0.0;      // sequential / parallel

    double sim_wall_critical_path_s = 0.0; // sync baseline: max wall chain with stage deps
    double sim_wall_stages_parallel_s = 0.0; // elapsed wall for parallel stage backend sims
    double sim_wall_popnet_s = 0.0;        // PopNet interconnect refine wall time
    double sim_wall_parallel_s = 0.0;      // stages_parallel + popnet (ParaDAG-Sim flow wall)
    double sim_wall_speedup = 0.0;         // sync_wall / (stages_parallel_wall + popnet_wall)

    std::vector<StageTimeline> timeline;
    std::vector<EdgeTimeline> edges;
    std::vector<TimingEdge> binding_edges;
    std::vector<std::string> critical_path; // producer-to-consumer order
    std::vector<TimingEdge> critical_edges; // includes chiplet serialization
    uint64_t critical_path_transfer_ns = 0;
    std::vector<ChipletMetrics> chiplet_metrics;
    std::vector<StagePowerBreakdown> stage_power;
    double system_stage_energy_nj = 0.0;
    double system_interconnect_energy_nj = 0.0;
    double system_energy_nj = 0.0;
    double system_avg_power_mw = 0.0;
    double system_peak_power_mw = 0.0;
};

class DAGScheduler {
public:
    static DAGScheduleResult schedule(
        const BenchmarkCase& bench,
        const std::vector<StageSimResult>& sim_results,
        const std::vector<TransferSimResult>& transfers,
        double popnet_wall_s = 0.0);
};

} // namespace ctp
