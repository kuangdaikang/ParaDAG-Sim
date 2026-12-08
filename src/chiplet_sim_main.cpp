#include <algorithm>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "benchmark_loader.h"
#include "dag_scheduler.h"
#include "interconnect_simulator.h"
#include "parallel_stage_simulator.h"

static void print_usage()
{
    std::cerr << "Usage: ./chiplet_sim \\\n"
              << "  --benchmark-dir <path>     # directory containing config.yml/config.yaml\n"
              << "  [--threads <N>]            # parallel simulation threads (default: 1)\n"
              << "  [--report-json <path>]     # override default JSON path (outputs/<benchmark>.json)\n"
              << "  [--stage-cache <json>]     # lookup cached stage metrics instead of gem5/GPGPU-Sim\n";
}

static std::string sanitize_filename(const std::string& name)
{
    std::string out;
    out.reserve(name.size());
    for (unsigned char c : name) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "benchmark";
    return out;
}

int main(int argc, char** argv)
{
    using namespace ctp;

    std::string benchmark_dir;
    uint32_t num_threads = 1;
    std::string report_json_path;
    std::string stage_cache_json;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--benchmark-dir") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --benchmark-dir\n"; return 1; }
            benchmark_dir = argv[++i];
        } else if (arg == "--threads") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --threads\n"; return 1; }
            num_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--report-json") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --report-json\n"; return 1; }
            report_json_path = argv[++i];
        } else if (arg == "--stage-cache") {
            if (i + 1 >= argc) { std::cerr << "Missing value for --stage-cache\n"; return 1; }
            stage_cache_json = argv[++i];
        } else {
            print_usage();
            return 1;
        }
    }

    if (benchmark_dir.empty()) {
        std::cerr << "--benchmark-dir is required\n";
        print_usage();
        return 1;
    }

    std::cout << "=== Multi-Chiplet Heterogeneous Performance Simulation ===\n";
    std::cout << "Benchmark dir : " << benchmark_dir << "\n";
    std::cout << "Threads       : " << num_threads << "\n";
    if (stage_cache_json.empty()) {
        if (const char* env = std::getenv("CTP_STAGE_CACHE"))
            stage_cache_json = env;
    }
    if (!stage_cache_json.empty())
        std::cout << "Stage cache   : " << stage_cache_json << "\n";
    std::cout << "\n";

    // ── Phase 1: Load ────────────────────────────────────────────────────────
    BenchmarkCase bench;
    try {
        bench = load_benchmark_case(benchmark_dir);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load benchmark: " << e.what() << "\n";
        return 1;
    }
    if (bench.interconnect.mode != "popnet") {
        std::cerr << "Interconnect modeling is PopNet-only. "
                  << "Set interconnect.mode: popnet in the benchmark config.\n";
        return 1;
    }

    std::cout << "[1/4] Loaded: " << bench.name << "\n";
    for (const auto& c : bench.chiplets)
        std::cout << "       chiplet [" << c.id << "] " << c.name << " (" << c.type << ")\n";
    for (const auto& s : bench.stages) {
        std::cout << "       stage  " << s.id << "  chiplet=" << s.chiplet
                  << "  cpu_src=" << (!s.src.empty() ? "yes" : "no");
        if (!s.gpu_binary.empty()) {
            std::cout << "  gpu_binary=" << s.gpu_binary;
            if (!s.gpu_args.empty()) {
                std::cout << "  gpu_args=" << s.gpu_args;
            }
        }
        std::cout << "  deps=[";
        for (size_t d = 0; d < s.depends_on.size(); ++d) {
            if (d) std::cout << ",";
            std::cout << s.depends_on[d];
        }
        std::cout << "]\n";
    }
    std::cout << "       interconnect mode: " << bench.interconnect.mode << "\n";

    if (report_json_path.empty()) {
        namespace fs = std::filesystem;
        const std::string project_root = find_project_root(bench.case_dir);
        std::string base_name = !bench.name.empty()
            ? sanitize_filename(bench.name)
            : sanitize_filename(fs::path(bench.case_dir).filename().string());
        report_json_path = (fs::path(project_root) / "outputs" / (base_name + ".json")).string();
    }

    // ── Phase 2: Bind prebuilt CPU binaries ──────────────────────────────────
    std::cout << "\n[2/4] Binding prebuilt CPU stage binaries...\n";
    try {
        bind_cpu_stage_binaries(bench);
    } catch (const std::exception& e) {
        std::cerr << "CPU binary binding failed: " << e.what() << "\n";
        return 1;
    }
    int bound_cpu = 0;
    for (const auto& s : bench.stages) {
        if (!s.compiled_binary.empty()) ++bound_cpu;
    }
    std::cout << "       CPU stage binaries bound: " << bound_cpu << "\n";

    // ── Phase 3: Bind prebuilt GPU CUDA binaries ────────────────────────────
    std::cout << "\n[3/4] Binding prebuilt GPU CUDA binaries...\n";
    try {
        bind_gpu_stage_binaries(bench);
    } catch (const std::exception& e) {
        std::cerr << "GPU binary binding failed: " << e.what() << "\n";
        return 1;
    }
    int bound_gpu = 0;
    for (const auto& s : bench.stages) if (!s.gpu_binary.empty()) ++bound_gpu;
    std::cout << "       GPU stages bound: " << bound_gpu << "\n";

    // ── Phase 4: Parallel stage simulation ───────────────────────────────────
    std::cout << "\n[4/4] Simulating all stages in parallel (threads=" << num_threads << ")...\n";

    PopNetLinkParams   link_params;
    link_params.flit_size_F = bench.interconnect.flit_size_F;
    link_params.noc_freq_ghz = bench.interconnect.noc_freq_ghz;
    link_params.buffer_size = bench.interconnect.buffer_size;
    Gem5BridgeConfig   gem5_config;
    gem5_config.num_cores = std::max<uint32_t>(1, bench.power_model.cpu.num_cores);
    gem5_config.cpu_clock = bench.power_model.cpu.cpu_clock;
    gem5_config.cpu_type = bench.power_model.cpu.cpu_type;
    gem5_config.retire_width = std::max(1e-9, bench.power_model.cpu.retire_width);
    gem5_config.gem5_bin = bench.power_model.cpu.gem5_bin;
    gem5_config.gem5_config = bench.power_model.cpu.gem5_config;
    GpgpuSimBridgeConfig gpgpusim_config;
    ScaleSimBridgeConfig scalesim_config;
    SniperBridgeConfig sniper_config;
    NativeBridgeConfig native_config;
    {
        namespace fs = std::filesystem;
        const fs::path project_root = find_project_root(bench.case_dir);
        const fs::path bridge_dir = project_root / "src" / "bridge_scripts";
        auto resolve_bridge = [&](const char* env_name, const char* script_name,
                                  std::string& target) {
            if (const char* env = std::getenv(env_name)) {
                target = env;
                return;
            }
            target = (bridge_dir / script_name).string();
        };
        resolve_bridge("CTP_GEM5_BRIDGE", "gem5_runtime_bridge.py", gem5_config.bridge_script);
        resolve_bridge("CTP_GPGPUSIM_BRIDGE", "gpgpusim_runtime_bridge.py",
                       gpgpusim_config.bridge_script);
        resolve_bridge("CTP_SCALESIM_BRIDGE", "scalesim_runtime_bridge.py",
                       scalesim_config.bridge_script);
        resolve_bridge("CTP_SNIPER_BRIDGE", "sniper_runtime_bridge.py",
                       sniper_config.bridge_script);
        resolve_bridge("CTP_NATIVE_BRIDGE", "native_runtime_bridge.py",
                       native_config.bridge_script);
    }
    if (const char* env = std::getenv("CTP_SNIPER_ROOT"))
        sniper_config.sniper_root = env;
    if (const char* env = std::getenv("CTP_SNIPER_CONFIG"))
        sniper_config.sniper_config = env;
    sniper_config.process_floor_ns = bench.sniper_process_floor_ns;
    if (const char* env = std::getenv("CTP_SNIPER_PROCESS_FLOOR_NS"))
        sniper_config.process_floor_ns = std::strtoull(env, nullptr, 10);
    if (const char* env = std::getenv("CTP_NATIVE_DURATION_MODE"))
        native_config.duration_mode = env;
    if (const char* env = std::getenv("CTP_GPGPUSIM_ROOT"))
        gpgpusim_config.gpgpusim_root = env;
    if (const char* env = std::getenv("CTP_GPGPUSIM_SETUP"))
        gpgpusim_config.gpgpusim_setup = env;
    if (const char* env = std::getenv("CTP_GPGPUSIM_CONFIG"))
        gpgpusim_config.gpgpusim_config = env;
    if (const char* env = std::getenv("CTP_GPGPUSIM_BUILD"))
        gpgpusim_config.gpgpusim_build = env;
    if (const char* env = std::getenv("CTP_CUDA_INSTALL_PATH"))
        gpgpusim_config.cuda_install_path = env;
    if (const char* env = std::getenv("CTP_SCALESIM_DEFAULT_CONFIG"))
        scalesim_config.default_config = env;
    if (gem5_config.gem5_bin.empty()) {
        if (const char* env = std::getenv("CTP_GEM5_BIN"))
            gem5_config.gem5_bin = env;
    }
    if (gem5_config.gem5_config.empty()) {
        if (const char* env = std::getenv("CTP_GEM5_CONFIG"))
            gem5_config.gem5_config = env;
    }
    StageCacheConfig stage_cache;
    if (!stage_cache_json.empty()) {
        stage_cache.cache_json = stage_cache_json;
        namespace fs = std::filesystem;
        const fs::path project_root = find_project_root(bench.case_dir);
        if (const char* env = std::getenv("CTP_STAGE_CACHE_BRIDGE")) {
            stage_cache.bridge_script = env;
        } else {
            stage_cache.bridge_script =
                (project_root / "src" / "bridge_scripts" / "stage_cache_bridge.py").string();
        }
    }
    ParallelStageSimulator simulator(num_threads, link_params,
                                      gem5_config, gpgpusim_config, scalesim_config,
                                      stage_cache, sniper_config, native_config);

    std::vector<StageSimResult> sim_results;
    try {
        sim_results = simulator.run_stages(bench);
    } catch (const std::exception& e) {
        std::cerr << "Stage simulation failed: " << e.what() << "\n";
        return 1;
    }

    for (const auto& r : sim_results) {
        std::cout << "       " << r.stage_id
                  << " [" << r.chiplet_type << "/" << r.chiplet_id << "]"
                  << " duration=" << r.duration_ns << "ns"
                  << " wall=" << std::fixed << std::setprecision(3)
                  << (r.wall_time_end_s - r.wall_time_start_s) << "s";
        if (r.has_activity_metrics && r.chiplet_type == "cpu") {
            std::cout << " ipc=" << std::setprecision(3) << r.ipc
                      << " cpi=" << std::setprecision(3) << r.cpi
                      << " ctrl_spec=" << std::setprecision(3) << r.cpu_ctrl_spec_norm
                      << " mem_bw=" << std::setprecision(3) << r.mem_bw_gbps << "Gb/s"
                      << " util_hint=" << std::setprecision(1) << (r.util * 100.0) << "%";
        } else if (r.has_activity_metrics && r.chiplet_type == "gpu") {
            std::cout << " compute_util=" << std::setprecision(1)
                      << (r.compute_util * 100.0) << "%"
                      << " dram_bw=" << std::setprecision(3) << r.dram_bw_gbps << "Gb/s"
                      << " cache_miss=" << std::setprecision(3) << (r.cache_miss_rate * 100.0) << "%"
                      << " dram_reads=" << r.dram_reads
                      << " dram_writes=" << r.dram_writes
                      << " dram_bytes=" << r.dram_bytes
                      << " mem_ctrl_bytes=" << r.mem_controller_bytes
                      << " kernels=" << r.kernel_count;
        } else if (r.has_activity_metrics && r.chiplet_type == "dnn") {
            std::cout << " compute_util=" << std::setprecision(1)
                      << (r.compute_util * 100.0) << "%"
                      << " sram_bw=" << std::setprecision(3) << r.mem_bw_gbps << "Gb/s"
                      << " dram_bw=" << std::setprecision(3) << r.dram_bw_gbps << "Gb/s"
                      << " stall_ratio=" << std::setprecision(3) << (r.cache_miss_rate * 100.0) << "%"
                      << " layers=" << r.kernel_count;
        }
        std::cout << "\n";
    }

    auto transfers = simulator.compute_transfers(bench);
    std::cout << "\n       Inter-chiplet transfers: " << transfers.size() << "\n";
    for (const auto& tr : transfers) {
        std::cout << "       " << tr.from_stage << " -> " << tr.to_stage
                  << " (chiplet " << tr.from_chiplet << "->" << tr.to_chiplet << ")"
                  << " bytes=" << tr.bytes << " latency=" << tr.transfer_ns << "ns"
                  << " energy=" << std::setprecision(3) << tr.interconnect_energy_nj << "nJ\n";
    }

    const std::string effective_network_model = "popnet";
    std::cout << "\n       [PopNet] DAG with zero-load transfer estimate for inject schedule...\n";
    DAGScheduleResult dag_analytic;
    try {
        dag_analytic = DAGScheduler::schedule(bench, sim_results, transfers);
    } catch (const std::exception& e) {
        std::cerr << "Analytical DAG scheduling failed: " << e.what() << "\n";
        return 1;
    }
    double popnet_wall_s = 0.0;
    try {
        popnet_wall_s = refine_transfers_with_popnet_bridge(bench, transfers, dag_analytic);
        std::cout << "       [PopNet] pass 1/1 wall=" << std::fixed << std::setprecision(3)
                  << popnet_wall_s << "s\n";
    } catch (const std::exception& e) {
        std::cerr << "PopNet interconnect refine failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "       [PopNet] Refined transfer latencies from network simulation"
              << " (wall=" << std::fixed << std::setprecision(3) << popnet_wall_s << "s).\n";
    for (const auto& tr : transfers) {
        std::cout << "       " << tr.from_stage << " -> " << tr.to_stage
                  << " popnet=" << tr.transfer_ns << "ns\n";
    }

    // ── Final: DAG schedule + report ─────────────────────────────────────────
    std::cout << "\n[final] DAG scheduling and metrics...\n";
    DAGScheduleResult dag;
    try {
        dag = DAGScheduler::schedule(bench, sim_results, transfers, popnet_wall_s);
    } catch (const std::exception& e) {
        std::cerr << "Final DAG scheduling failed: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n=== Performance Results ===\n";
    std::cout << "Sequential total (ns) : " << dag.sequential_total_ns << "\n";
    std::cout << "Parallel total (ns)   : " << dag.parallel_total_ns << "  (critical path)\n";
    std::cout << "Parallel speedup      : " << std::fixed << std::setprecision(2)
              << dag.parallel_speedup << "x\n";
    std::cout << "Sim wall sync (deps)  : " << std::setprecision(3)
              << dag.sim_wall_critical_path_s << "s\n";
    std::cout << "Sim wall stages par.  : " << dag.sim_wall_stages_parallel_s << "s\n";
    std::cout << "Sim wall PopNet       : " << dag.sim_wall_popnet_s << "s\n";
    std::cout << "Sim wall parallel     : " << dag.sim_wall_parallel_s
              << "s  (stages + PopNet)\n";
    std::cout << "Sim wall speedup      : " << std::setprecision(2)
              << dag.sim_wall_speedup
              << "x  (dep-ordered stage wall / stages+PopNet wall)\n";
    std::cout << "System avg dyn power  : " << std::setprecision(2)
              << dag.system_avg_power_mw << "mW\n";
    std::cout << "System peak dyn power : " << dag.system_peak_power_mw << "mW\n";
    std::cout << "System total energy   : " << std::setprecision(1)
              << dag.system_energy_nj << "nJ (stage=" << dag.system_stage_energy_nj
              << "nJ, interconnect=" << dag.system_interconnect_energy_nj << "nJ)\n";

    std::cout << "\n--- Stage Timeline ---\n";
    for (const auto& tl : dag.timeline) {
        std::cout << "  " << tl.stage_id
                  << " [chiplet " << tl.chiplet_id << "]"
                  << ": [" << tl.sim_start_ns << " - " << tl.sim_end_ns << "] ns"
                  << "  dur=" << tl.duration_ns << "ns"
                  << (tl.on_critical_path ? "  *CRITICAL*" : "") << "\n";
    }

    if (!dag.edges.empty()) {
        std::cout << "\n--- Transfer Edges ---\n";
        for (size_t i = 0; i < dag.edges.size(); ++i) {
            const auto& e = dag.edges[i];
            std::cout << "  " << e.from_stage << " -> " << e.to_stage
                      << ": " << e.transfer_ns << "ns";
            if (i < transfers.size()) {
                std::cout << " energy=" << std::setprecision(3)
                          << transfers[i].interconnect_energy_nj << "nJ";
            }
            std::cout << "\n";
        }
    }

    std::cout << "\n--- Chiplet Metrics ---\n";
    for (const auto& cm : dag.chiplet_metrics) {
        std::cout << "  [" << cm.chiplet_id << "] " << cm.name << " (" << cm.type << ")"
                  << "  avg_dyn_pwr=" << std::setprecision(0) << cm.avg_power_mw << "mW"
                  << "  peak_dyn_pwr=" << cm.peak_power_mw << "mW"
                  << "  energy=" << std::setprecision(1) << cm.energy_nj << "nJ"
                  << " (stage=" << cm.stage_energy_nj
                  << "nJ, interconnect=" << cm.interconnect_energy_nj << "nJ)\n";
    }

    {
        namespace fs = std::filesystem;
        if (fs::path(report_json_path).has_parent_path())
            fs::create_directories(fs::path(report_json_path).parent_path());
        std::ofstream fout(report_json_path);
        if (!fout) { std::cerr << "Cannot open: " << report_json_path << "\n"; return 1; }
        fout << std::fixed;
        fout << "{\n"
             << "  \"benchmark\": \""         << bench.name              << "\",\n"
             << "  \"status\": \"success\",\n"
             << "  \"units\": {\"time\": \"ns\", \"wall_time\": \"s\", "
                "\"frequency\": \"GHz\", \"power\": \"mW\", \"energy\": \"nJ\", "
                "\"traffic\": \"bytes\", \"bandwidth\": \"Gbit/s\", \"utilization\": \"fraction\"},\n"
             << "  \"network_model\": \""     << effective_network_model << "\",\n"
             << "  \"network_refinement_passes\": " << (transfers.empty() ? 0 : 1) << ",\n"
             << "  \"critical_path_semantics\": \"single_deterministic_timing_path\",\n"
             << "  \"critical_path_transfer_ns\": " << dag.critical_path_transfer_ns << ",\n"
             << "  \"num_stages\": "           << bench.stages.size()    << ",\n"
             << "  \"num_chiplets\": "         << bench.chiplets.size()  << ",\n"
             << "  \"num_threads\": "          << num_threads             << ",\n"
             << "  \"sequential_total_ns\": "  << dag.sequential_total_ns << ",\n"
             << "  \"parallel_total_ns\": "    << dag.parallel_total_ns   << ",\n"
             << "  \"pipeline_period_ns\": "   << dag.pipeline_period_ns  << ",\n"
             << "  \"parallel_speedup\": "     << std::setprecision(4) << dag.parallel_speedup << ",\n"
             << "  \"sim_wall_critical_path_s\": "
             << std::setprecision(6) << dag.sim_wall_critical_path_s << ",\n"
             << "  \"sim_wall_stages_parallel_s\": "
             << dag.sim_wall_stages_parallel_s << ",\n"
             << "  \"sim_wall_popnet_s\": " << dag.sim_wall_popnet_s << ",\n"
             << "  \"sim_wall_parallel_s\": "  << dag.sim_wall_parallel_s << ",\n"
             << "  \"sim_wall_speedup\": "     << std::setprecision(4) << dag.sim_wall_speedup << ",\n"
             << "  \"system_avg_power_mw\": "  << std::setprecision(4) << dag.system_avg_power_mw << ",\n"
             << "  \"system_peak_power_mw\": " << dag.system_peak_power_mw << ",\n"
             << "  \"system_stage_energy_nj\": " << std::setprecision(4) << dag.system_stage_energy_nj << ",\n"
             << "  \"system_interconnect_energy_nj\": " << dag.system_interconnect_energy_nj << ",\n"
             << "  \"system_energy_nj\": " << dag.system_energy_nj << ",\n";

        auto write_timing_edge = [&](const TimingEdge& edge) {
            fout << "{\"from\": " << std::quoted(edge.from_stage)
                 << ", \"to\": " << std::quoted(edge.to_stage)
                 << ", \"kind\": " << std::quoted(edge.kind)
                 << ", \"transfer_ns\": " << edge.transfer_ns << "}";
        };
        fout << "  \"critical_path\": [";
        for (size_t i = 0; i < dag.critical_path.size(); ++i) {
            if (i) fout << ", ";
            fout << std::quoted(dag.critical_path[i]);
        }
        fout << "],\n  \"critical_edges\": [";
        for (size_t i = 0; i < dag.critical_edges.size(); ++i) {
            if (i) fout << ", ";
            write_timing_edge(dag.critical_edges[i]);
        }
        fout << "],\n  \"binding_edges\": [";
        for (size_t i = 0; i < dag.binding_edges.size(); ++i) {
            if (i) fout << ", ";
            write_timing_edge(dag.binding_edges[i]);
        }
        fout << "],\n";

        fout << "  \"timeline\": [\n";
        for (size_t i = 0; i < dag.timeline.size(); ++i) {
            const auto& tl = dag.timeline[i];
            fout << "    {\"stage\": \""   << tl.stage_id  << "\""
                 << ", \"index\": "        << tl.stage_index
                 << ", \"chiplet\": "      << tl.chiplet_id
                 << ", \"sim_start_ns\": " << tl.sim_start_ns
                 << ", \"sim_end_ns\": "   << tl.sim_end_ns
                 << ", \"duration_ns\": "  << tl.duration_ns
                 << ", \"dag_ready_ns\": " << tl.dag_ready_ns
                 << ", \"chiplet_ready_ns\": " << tl.chiplet_ready_ns
                 << ", \"resource_wait_ns\": " << tl.resource_wait_ns
                 << ", \"timing_parent\": " << std::quoted(tl.timing_parent)
                 << ", \"timing_parent_kind\": " << std::quoted(tl.timing_parent_kind)
                 << ", \"critical\": "     << (tl.on_critical_path ? "true" : "false")
                 << ", \"wall_sched_start_s\": " << std::setprecision(6) << tl.wall_sched_start_s
                 << ", \"wall_sched_end_s\": "   << tl.wall_sched_end_s
                 << ", \"wall_critical\": "      << (tl.on_wall_critical_path ? "true" : "false")
                 << ", \"timing_parents\": [";
            for (size_t j = 0; j < tl.timing_parents.size(); ++j) {
                if (j) fout << ", ";
                write_timing_edge(tl.timing_parents[j]);
            }
            fout << "]}";
            if (i + 1 < dag.timeline.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ],\n";

        fout << "  \"transfers\": [\n";
        std::unordered_map<std::string, const StageTimeline*> final_timeline;
        for (const auto& tl : dag.timeline) final_timeline[tl.stage_id] = &tl;
        for (size_t i = 0; i < dag.edges.size(); ++i) {
            const auto& e = dag.edges[i];
            fout << "    {\"from\": \"" << e.from_stage << "\""
                 << ", \"to\": \""      << e.to_stage   << "\"";
            if (i < transfers.size()) {
                const auto& tr = transfers[i];
                const uint64_t producer_finish = final_timeline.at(tr.from_stage)->sim_end_ns;
                fout << ", \"from_chiplet\": " << tr.from_chiplet
                     << ", \"to_chiplet\": "   << tr.to_chiplet
                     << ", \"bytes\": "        << tr.bytes
                     << ", \"analytical_delay_ns\": " << tr.analytical_delay_ns
                     << ", \"initial_producer_finish_ns\": " << tr.initial_producer_finish_ns
                     << ", \"inject_cycle\": " << tr.inject_cycle
                     << ", \"inject_time_ns\": " << std::setprecision(17) << tr.inject_time_ns
                     << ", \"popnet_delay_cycles\": " << tr.popnet_delay_cycles
                     << ", \"popnet_delay_ns\": " << tr.popnet_delay_ns
                     << ", \"initial_transfer_arrival_ns\": "
                     << tr.initial_producer_finish_ns + tr.transfer_ns
                     << ", \"producer_finish_ns\": " << producer_finish
                     << ", \"transfer_start_ns\": " << producer_finish
                     << ", \"final_inject_time_ns\": "
                     << producer_finish + (tr.inject_time_ns - tr.initial_producer_finish_ns)
                     << ", \"transfer_arrival_ns\": " << producer_finish + tr.transfer_ns
                     << ", \"consumer_start_ns\": " << final_timeline.at(tr.to_stage)->sim_start_ns
                     << ", \"interconnect_energy_nj\": " << tr.interconnect_energy_nj;
            }
            fout << ", \"transfer_ns\": " << e.transfer_ns << "}";
            if (i + 1 < dag.edges.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ],\n";

        fout << "  \"chiplets\": [\n";
        for (size_t i = 0; i < dag.chiplet_metrics.size(); ++i) {
            const auto& cm = dag.chiplet_metrics[i];
            fout << "    {\"id\": "       << cm.chiplet_id
                 << ", \"name\": \""      << cm.name << "\""
                 << ", \"type\": \""      << cm.type << "\""
                 << ", \"busy_time_ns\": " << cm.busy_time_ns
                 << ", \"utilization\": " << std::setprecision(17) << cm.utilization
                 << ", \"avg_power_mw\": "<< std::setprecision(2) << cm.avg_power_mw
                 << ", \"peak_power_mw\": "<< cm.peak_power_mw
                 << ", \"stage_energy_nj\": " << std::setprecision(4) << cm.stage_energy_nj
                 << ", \"interconnect_energy_nj\": " << cm.interconnect_energy_nj
                 << ", \"energy_nj\": "   << cm.energy_nj
                 << "}";
            if (i + 1 < dag.chiplet_metrics.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ],\n";

        // Preserve local backend metrics at round-trip precision for stage caches.
        fout << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10);
        fout << "  \"stage_results\": [\n";
        for (size_t i = 0; i < sim_results.size(); ++i) {
            const auto& r = sim_results[i];
            fout << "    {\"stage\": \"" << r.stage_id << "\""
                 << ", \"index\": " << r.stage_index
                 << ", \"chiplet\": " << r.chiplet_id
                 << ", \"chiplet_type\": \"" << r.chiplet_type << "\""
                 << ", \"result_source\": " << std::quoted(r.result_source)
                 << ", \"backend\": " << std::quoted(r.backend)
                 << ", \"status\": \"success\""
                 << ", \"activity_metrics_available\": " << (r.has_activity_metrics ? "true" : "false")
                 << ", \"duration_ns\": " << r.duration_ns;
            if (r.has_activity_metrics) {
                fout << ", \"ipc\": " << r.ipc
                     << ", \"cpi\": " << r.cpi
                     << ", \"cpu_ctrl_spec_norm\": " << r.cpu_ctrl_spec_norm
                     << ", \"util\": " << r.util
                     << ", \"mem_bw_gbps\": " << r.mem_bw_gbps
                     << ", \"cache_miss_rate\": " << r.cache_miss_rate
                     << ", \"compute_util\": " << r.compute_util
                     << ", \"dram_bw_gbps\": " << r.dram_bw_gbps
                     << ", \"dram_reads\": " << r.dram_reads
                     << ", \"dram_writes\": " << r.dram_writes
                     << ", \"dram_bytes\": " << r.dram_bytes
                     << ", \"mem_controller_bytes\": " << r.mem_controller_bytes
                     << ", \"kernel_count\": " << r.kernel_count
                     << ", \"gpu_sim_cycles\": " << r.gpu_sim_cycles;
            }
            fout << "}";
            if (i + 1 < sim_results.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ],\n";

        fout << "  \"stage_power\": [\n";
        for (size_t i = 0; i < dag.stage_power.size(); ++i) {
            const auto& sp = dag.stage_power[i];
            fout << "    {\"stage\": \"" << sp.stage_id << "\""
                 << ", \"chiplet\": " << sp.chiplet_id
                 << ", \"chiplet_type\": \"" << sp.chiplet_type << "\""
                 << ", \"sim_start_ns\": " << sp.sim_start_ns
                 << ", \"sim_end_ns\": " << sp.sim_end_ns
                 << ", \"duration_ns\": " << sp.duration_ns
                 << ", \"dynamic_compute_mw\": " << sp.dynamic_compute_mw
                 << ", \"dynamic_mem_mw\": " << sp.dynamic_mem_mw
                 << ", \"dynamic_ctrl_mw\": " << sp.dynamic_ctrl_mw
                 << ", \"dynamic_total_mw\": " << sp.dynamic_total_mw
                 << ", \"dynamic_energy_nj\": " << sp.dynamic_energy_nj
                 << "}";
            if (i + 1 < dag.stage_power.size()) fout << ",";
            fout << "\n";
        }
        fout << "  ]\n}\n";
        std::cout << "\nReport: " << report_json_path << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
