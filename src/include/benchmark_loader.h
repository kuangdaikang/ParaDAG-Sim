#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ctp {

struct ChipletConfig {
    uint32_t id = 0;
    // "cpu" (gem5), "gpu" (GPGPU-Sim), "dnn" (SCALE-Sim),
    // "sniper" (SniperSim), "native" (no timing simulator)
    std::string type;
    std::string name;   // human-readable, e.g. "arm_a78"
};

struct StageDefinition {
    std::string id;
    uint32_t index = 0;
    uint32_t chiplet = 0;               // which chiplet this stage runs on
    std::string src;                     // cpu source file, empty if no compile/sim needed
    std::string compiled_binary;         // filled after CPU compilation
    std::string gpu_binary;              // prebuilt CUDA executable for GPU stage
    std::string gpu_workdir;             // working directory containing gpgpusim.config
    std::string gpu_args;                // optional command-line arguments for gpu_binary
    uint64_t transfer_bytes = 0;         // activation bytes (RX ingest / TX egress / inter-chiplet)
    std::vector<std::string> depends_on; // stage IDs this stage depends on
    // Per-edge payload for incoming edges, written as "producer_id:bytes" in
    // depends_on. Lets one producer send different amounts to different
    // successors; edges without an entry fall back to the producer's
    // transfer_bytes.
    std::map<std::string, uint64_t> edge_bytes;
    std::string stage_role;              // optional: rx, comp, tx, relay
    // Local cost stated by the workload instead of measured by a backend, for
    // chiplets whose program advances simulated time by a fixed amount (e.g. the
    // DSA chiplets in the LEGOSim workloads add a hard-coded cycle count).
    uint64_t fixed_duration_ns = 0;

    // DNN / SCALE-Sim specific fields
    std::string dnn_topology;            // layer topology .csv file (required for dnn stages)
    std::string dnn_config;              // arch .cfg file (overrides global default when set)
    std::string dnn_input_type;          // "conv" (default) or "gemm"
    std::string dnn_layout;              // optional inter-layer layout .csv

    // External prebuilt binary, used by "sniper" and "native" chiplet types so a
    // stage can reuse the same workload binary as an external baseline.
    std::string ext_binary;
    std::string ext_args;
    std::string ext_workdir;
};

// Interconnect / PopNet second-stage options (see README interconnect section).
struct InterconnectConfig {
    // Must be "popnet". First-pass inject scheduling uses min PopNet serialization
    // (flit_size_F, noc_freq_ghz); refined latency comes from PopNet simulation.
    std::string mode = "popnet";
    std::string popnet_binary;             // empty: search CTP_POPNET_BIN or popnet_chiplet/popnet
    std::string topology_file;             // -G Graphviz .gv (required for graph routing)
    std::string work_dir;                  // empty: auto temp dir under case_dir/popnet_work
    std::string delay_output;              // -D filename (default delayInfo.txt, relative to work_dir)

    double noc_freq_ghz = 1.0;             // cycles -> ns: ns = cycles / noc_freq_ghz

    int ary_number = 16;                   // -A (mesh/grid arity; for graph often vertex count)
    int cube_number = 1;                   // -c dimensions (1 => trace uses one coord per src/dst)
    int routing_alg = 4;                   // -R (4 = GRAPH_TOPO in popnet index.h)
    int flit_size_F = 4;                   // -F (PopNet: flit bytes = F * 8)
    int virtual_channels = 3;
    int buffer_size = 12;
    int outbuffer_size = 12;
    int link_length = 1000;
    long sim_length = 1000000000;        // -T max simulated cycles

    // chiplet id -> router address (length must match cube_number)
    std::map<uint32_t, std::vector<long>> chiplet_nodes;
};

struct CpuPowerModelConfig {
    // Simulation geometry passed through to src/bridge_scripts/gem5_runtime_bridge.py
    // (--num-cores, --cpu-clock, --cpu-type, --retire-width) and with pthread worker
    // counts in CPU stage binaries (see Makefile CTP_CPU_THREADS for shvit_s1).
    uint32_t num_cores = 12;
    std::string cpu_clock = "2.2GHz";
    std::string cpu_type = "orin";

    // Per-core maximum retire (commit) width in the gem5 O3 model (must match
    // commitWidth in orin_start_se.py configure_a78ae_cpu). Cluster IPC ceiling
    // in the simulator is num_cores × retire_width (not a hand-tuned silicon IPC).
    double retire_width = 4.0;
    double mem_bw_peak_gbps = 120.0;
    std::string gem5_bin;
    std::string gem5_config;
    double coeff_compute_mw = 4200.0;
    double coeff_mem_mw = 1800.0;
    double coeff_miss_mw = 800.0;
    double coeff_ctrl_mw = 500.0;
};

struct GpuPowerModelConfig {
    double dram_bw_peak_gbps = 204.8;
    double coeff_compute_mw = 5200.0;
    double coeff_dram_mw = 2300.0;
    double coeff_miss_mw = 900.0;
    // Launch-side control power: launch_ctrl_norm = N / (N + C), where N is the
    // kernel launch count and C is gpgpu-sim's total simulated cycles for the
    // window (same domain as trace-driven timing—no separate peak launches/s).
    double coeff_launch_mw = 350.0;
};

struct DnnPowerModelConfig {
    double sram_bw_peak_gbps = 600.0;
    double dram_bw_peak_gbps = 100.0;
    double coeff_compute_mw = 8000.0;    // compute power coefficient (mW)
    double coeff_sram_mw = 1200.0;       // SRAM access power coefficient
    double coeff_dram_mw = 2500.0;       // DRAM access power coefficient
};

struct GenericPowerModelConfig {
    double coeff_util_mw = 900.0;
};

struct InterconnectPowerModelConfig {
    double default_epb_pj = 1.2;
    double txrx_overhead_nj = 50.0;
    double hop_energy_scale = 0.1;
};

struct PowerModelConfig {
    CpuPowerModelConfig cpu;
    GpuPowerModelConfig gpu;
    DnnPowerModelConfig dnn;
    GenericPowerModelConfig generic;
    InterconnectPowerModelConfig interconnect;
};

struct BenchmarkCase {
    std::string name;
    std::string case_dir;
    // Cold start of one SniperSim process (C runtime, libstdc++, malloc arena),
    // measured once with an empty main() through the Sniper bridge. A baseline
    // that runs one program per chiplet pays this once, while a Stage-DAG starts
    // a process per stage, so it is subtracted from every stage after the first
    // on each chiplet. 0 disables the correction.
    uint64_t sniper_process_floor_ns = 0;
    // 保留解析，方法只跑一轮 PopNet；大于 1 也会被忽略。
    int popnet_passes = 1;
    std::vector<ChipletConfig> chiplets;
    std::vector<StageDefinition> stages;
    InterconnectConfig interconnect;
    PowerModelConfig power_model;
};

BenchmarkCase load_benchmark_case(const std::string& case_dir);

// Reject ambiguous stage/chiplet IDs, unknown references, and dependency cycles.
void validate_benchmark_case(const BenchmarkCase& bench);

// Walk upward from case_dir until src/bridge_scripts/gem5_runtime_bridge.py is found.
std::string find_project_root(const std::string& case_dir);

// Resolve prebuilt CPU binaries from benchmark/<name>/build/<stage_id>_cpu.
void bind_cpu_stage_binaries(BenchmarkCase& bench);

// Resolve prebuilt CUDA executables and workdirs for GPU stages.
void bind_gpu_stage_binaries(BenchmarkCase& bench);

} // namespace ctp
