#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "benchmark_loader.h"

namespace ctp {

struct PopNetLinkParams {
    int flit_size_F = 32;
    double noc_freq_ghz = 3.0;
    // PopNet -B. A link holds at most this many flits at a time, so it also
    // bounds packet serialization (see estimate_popnet_transfer_ns).
    int buffer_size = 12;
};

struct Gem5BridgeConfig {
    std::string bridge_script = "src/bridge_scripts/gem5_runtime_bridge.py";
    std::string gem5_bin;
    std::string gem5_config;
    uint32_t num_cores = 12;
    std::string cpu_clock = "2.2GHz";
    std::string cpu_type = "orin";
    double retire_width = 4.0;
};

struct GpgpuSimBridgeConfig {
    std::string bridge_script = "src/bridge_scripts/gpgpusim_runtime_bridge.py";
    std::string gpgpusim_root;
    std::string gpgpusim_setup;
    std::string gpgpusim_config;
    std::string gpgpusim_build = "release";
    std::string cuda_install_path;
};

struct ScaleSimBridgeConfig {
    std::string bridge_script = "src/bridge_scripts/scalesim_runtime_bridge.py";
    std::string default_config;          // default SCALE-Sim arch .cfg path (can be overridden per-stage)
};

struct SniperBridgeConfig {
    std::string bridge_script = "src/bridge_scripts/sniper_runtime_bridge.py";
    std::string sniper_root;             // empty: bridge default / CTP_SNIPER_ROOT
    std::string sniper_config;           // optional run-sniper -c config name
    // Cold-start cost of one SniperSim process, from BenchmarkCase (see there).
    uint64_t process_floor_ns = 0;
};

// Stages whose chiplet has no timing simulator: the binary runs natively, as in
// the official LEGOSim workloads. Those workloads pass the previous
// synchronization timestamp straight into the next one, so local compute on such
// a chiplet contributes no simulated time; "zero" reproduces that convention.
struct NativeBridgeConfig {
    std::string bridge_script = "src/bridge_scripts/native_runtime_bridge.py";
    std::string duration_mode = "zero";  // "zero" or "wall"
};

struct StageCacheConfig {
    std::string bridge_script = "src/bridge_scripts/stage_cache_bridge.py";
    std::string cache_json;
    bool enabled() const { return !cache_json.empty(); }
};

struct StageSimResult {
    std::string stage_id;
    uint32_t stage_index = 0;
    uint32_t chiplet_id = 0;
    std::string chiplet_type;             // "cpu" / "gpu" / "dnn"
    std::string result_source;            // backend / cache / fixed / native / relay / analytical
    std::string backend;                  // model or explicit cost provider
    uint64_t duration_ns = 0;             // simulated latency of this stage
    double ipc = 0.0;                     // cpu stages only
    double cpi = 0.0;                     // cpu stages only
    // cpu_ctrl_spec_norm: branch mispredict rate from gem5 (see gem5 bridge);
    // micro-bench ctrl_norm uses perf branch_misses/branches when available.
    double cpu_ctrl_spec_norm = 0.0;
    double util = 0.0;                    // utilization hint (ipc_norm from gem5 bridge)
    double mem_bw_gbps = 0.0;             // cpu/gpu memory-bandwidth hint
    double cache_miss_rate = 0.0;         // cpu/gpu: L1/L2-blended miss proxy from bridges
    double compute_util = 0.0;              // gpu: whole-GPU occupancy proxy (GPGPU-Sim)
    double dram_bw_gbps = 0.0;           // gpu stages only (memory-controller demand bandwidth)
    uint64_t dram_reads = 0;              // gpu stages only (dram transactions)
    uint64_t dram_writes = 0;             // gpu stages only (dram transactions)
    uint64_t dram_bytes = 0;              // gpu stages only (bytes derived from dram transactions)
    uint64_t mem_controller_bytes = 0;     // gpu stages only (DRAM bytes or L2 miss-sector fallback)
    uint64_t kernel_count = 0;            // gpu stages only
    uint64_t gpu_sim_cycles = 0;         // gpu: gpgpu-sim gpu_tot_sim_cycle
    bool has_activity_metrics = true;    // older reports may contain only timing and power
    bool has_cached_power = false;
    double dynamic_compute_mw = 0.0;
    double dynamic_mem_mw = 0.0;
    double dynamic_ctrl_mw = 0.0;
    double dynamic_total_mw = 0.0;
    double dynamic_energy_nj = 0.0;
    double wall_time_start_s = 0.0;       // real wall clock for sim speedup measurement
    double wall_time_end_s = 0.0;
};

struct TransferSimResult {
    std::string from_stage;
    std::string to_stage;
    uint32_t from_chiplet = 0;
    uint32_t to_chiplet = 0;
    uint64_t bytes = 0;
    uint64_t transfer_ns = 0;             // edge latency, including trace injection wait
    uint64_t analytical_delay_ns = 0;     // first-pass estimate before PopNet refinement
    uint64_t initial_producer_finish_ns = 0;
    uint64_t inject_cycle = 0;            // initial trace request time in network cycles
    double inject_time_ns = 0.0;          // inject_cycle / noc_freq_ghz
    double popnet_delay_cycles = 0.0;     // tail arrival minus request time, including queueing
    double popnet_delay_ns = 0.0;         // popnet_delay_cycles / noc_freq_ghz
    double interconnect_energy_nj = 0.0;  // analytical transfer energy side-channel
};

// 注入时刻用的零负载延迟。路径与 PopNet 的 graph 路由一致：按链路延迟
// (Graphviz edge weight, 单位 cycle) 做最短路。
struct InterconnectPath {
    uint32_t hops = 1;
    uint64_t delay_cycles = 0;      // 最短路上各跳链路延迟之和
    uint64_t max_link_cycles = 0;   // 该路径上最慢的一条链路
};

InterconnectPath estimate_interconnect_path(const BenchmarkCase& bench,
                                            uint32_t from_chiplet,
                                            uint32_t to_chiplet);
uint64_t estimate_popnet_transfer_ns(uint64_t bytes,
                                     const PopNetLinkParams& link,
                                     const InterconnectPath& path = {});

class ParallelStageSimulator {
public:
    ParallelStageSimulator(uint32_t num_threads,
                           PopNetLinkParams link_params,
                           Gem5BridgeConfig gem5_config,
                           GpgpuSimBridgeConfig gpgpusim_config,
                           ScaleSimBridgeConfig scalesim_config = {},
                           StageCacheConfig stage_cache = {},
                           SniperBridgeConfig sniper_config = {},
                           NativeBridgeConfig native_config = {});

    std::vector<StageSimResult> run_stages(const BenchmarkCase& bench);

    std::vector<TransferSimResult> compute_transfers(const BenchmarkCase& bench);

private:
    StageSimResult simulate_single_stage(const StageDefinition& stage,
                                          const std::string& chiplet_type,
                                          bool first_on_chiplet);

    uint32_t num_threads_;
    PopNetLinkParams link_params_;
    Gem5BridgeConfig gem5_config_;
    GpgpuSimBridgeConfig gpgpusim_config_;
    ScaleSimBridgeConfig scalesim_config_;
    StageCacheConfig stage_cache_;
    SniperBridgeConfig sniper_config_;
    NativeBridgeConfig native_config_;
};

} // namespace ctp
