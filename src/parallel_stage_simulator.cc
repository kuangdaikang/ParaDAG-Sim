#include "parallel_stage_simulator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "power_model.h"

namespace ctp {

namespace {

std::string shell_escape(const std::string& text)
{
    std::string out = "'";
    for (char c : text) {
        if (c == '\'') out += "'\"'\"'";
        else out += c;
    }
    out += "'";
    return out;
}

std::string run_command(const std::string& command)
{
    const std::string wrapped = "/bin/bash -lc " + shell_escape(command + " 2>&1");
    std::array<char, 256> buffer{};
    std::string output;
    FILE* pipe = popen(wrapped.c_str(), "r");
    if (!pipe) {
        throw std::runtime_error("failed to popen: " + command);
    }
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    const int status = pclose(pipe);
    if (status != 0) {
        throw std::runtime_error("command failed: " + command + "\n" + output);
    }
    return output;
}

std::unordered_map<std::string, std::string> parse_kv(const std::string& text)
{
    std::unordered_map<std::string, std::string> out;
    std::stringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        if (line.empty()) continue;
        auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        out[line.substr(0, pos)] = line.substr(pos + 1);
    }
    return out;
}

double to_double(const std::unordered_map<std::string, std::string>& kv,
                 const std::string& key, double def)
{
    auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) return def;
    try { return std::stod(it->second); }
    catch (...) { return def; }
}

uint64_t to_u64(const std::unordered_map<std::string, std::string>& kv,
                const std::string& key, uint64_t def)
{
    auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) return def;
    try { return std::stoull(it->second); }
    catch (...) { return def; }
}

double required_metric(const std::unordered_map<std::string, std::string>& kv,
                       const std::string& key)
{
    const auto it = kv.find(key);
    if (it == kv.end()) throw std::runtime_error("missing required stat: " + key);
    try {
        std::size_t end = 0;
        const double value = std::stod(it->second, &end);
        if (end == it->second.size() && std::isfinite(value) && value >= 0.0) return value;
    } catch (const std::exception&) {
    }
    throw std::runtime_error("invalid required stat: " + key + "=" + it->second);
}

uint64_t required_duration(const std::unordered_map<std::string, std::string>& kv,
                           bool allow_zero = false)
{
    const std::string key = "duration_ns";
    const auto it = kv.find(key);
    if (it == kv.end()) throw std::runtime_error("missing required stat: " + key);
    if (it->second.empty() || it->second.front() == '-') {
        throw std::runtime_error("invalid required stat: " + key + "=" + it->second);
    }
    try {
        std::size_t end = 0;
        const uint64_t value = std::stoull(it->second, &end);
        if (end == it->second.size() && (allow_zero || value > 0)) return value;
    } catch (const std::exception&) {
    }
    throw std::runtime_error("invalid required stat: " + key + "=" + it->second);
}

double now_seconds()
{
    using Clock = std::chrono::steady_clock;
    static const auto origin = Clock::now();
    return std::chrono::duration<double>(Clock::now() - origin).count();
}

} // namespace

namespace {

// 从 PopNet 的 Graphviz 拓扑读无向边及每跳链路延迟（edge weight，单位 cycle）。
// PopNet 的 graph 路由也用 edge weight 作距离求最短路，这里保持同一口径；
// 不按文件名或网格猜。
struct TopologyLink {
    uint32_t to = 0;
    uint64_t weight = 0;
};
using TopologyAdj = std::unordered_map<uint32_t, std::vector<TopologyLink>>;

void add_undirected_edge(TopologyAdj& graph, uint32_t a, uint32_t b, uint64_t weight)
{
    if (a == b) return;
    const auto insert = [weight](std::vector<TopologyLink>& links, uint32_t to) {
        const auto it = std::find_if(links.begin(), links.end(),
                                     [to](const TopologyLink& l) { return l.to == to; });
        if (it == links.end()) links.push_back({to, weight});
    };
    insert(graph[a], b);
    insert(graph[b], a);
}

// 解析 "weight=<n>"；图级 `edge[weight=..]` 给默认值，边行自带的属性覆盖默认值。
bool parse_gv_weight(const std::string& line, uint64_t& weight)
{
    const auto key = line.find("weight");
    if (key == std::string::npos) return false;
    auto pos = line.find('=', key);
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
    std::size_t end = pos;
    while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end]))) ++end;
    if (end == pos) return false;
    weight = std::stoull(line.substr(pos, end - pos));
    return true;
}

std::string trim_gv_token(std::string text)
{
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
        text.erase(text.begin());
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.pop_back();
    }
    return text;
}

TopologyAdj load_topology_graph(const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read topology graph: " + path);
    }

    TopologyAdj graph;
    // 拓扑未声明 weight 时退化为按跳计数。
    uint64_t default_weight = 1;
    std::string line;
    while (std::getline(in, line)) {
        const auto comment = line.find("//");
        if (comment != std::string::npos) line.resize(comment);
        for (char& c : line) {
            if (c == '\t') c = ' ';
        }
        const bool is_edge_line = line.find("--") != std::string::npos
                                  || line.find("->") != std::string::npos;

        uint64_t weight = default_weight;
        const bool has_weight = parse_gv_weight(line, weight);
        if (!is_edge_line) {
            if (has_weight && line.find("edge") != std::string::npos) default_weight = weight;
            continue;
        }

        const auto attr = line.find('[');
        if (attr != std::string::npos) line.resize(attr);
        for (std::size_t pos = 0; (pos = line.find("->", pos)) != std::string::npos; ) {
            line.replace(pos, 2, "--");
        }

        std::vector<uint32_t> nodes;
        std::size_t start = 0;
        while (true) {
            const auto sep = line.find("--", start);
            const std::string token = trim_gv_token(
                sep == std::string::npos ? line.substr(start) : line.substr(start, sep - start));
            if (!token.empty()) {
                try {
                    nodes.push_back(static_cast<uint32_t>(std::stoul(token)));
                } catch (...) {
                    throw std::runtime_error("bad topology node '" + token + "' in " + path);
                }
            }
            if (sep == std::string::npos) break;
            start = sep + 2;
        }
        for (std::size_t i = 1; i < nodes.size(); ++i) {
            add_undirected_edge(graph, nodes[i - 1], nodes[i], weight);
        }
    }
    if (graph.empty()) {
        throw std::runtime_error("no edges in topology graph: " + path);
    }
    return graph;
}

uint32_t topology_node_id(const BenchmarkCase& bench, uint32_t chiplet)
{
    const auto it = bench.interconnect.chiplet_nodes.find(chiplet);
    if (it != bench.interconnect.chiplet_nodes.end() && !it->second.empty()) {
        return static_cast<uint32_t>(it->second.front());
    }
    return chiplet;
}

// 按链路延迟求最短路，并记录跳数与路径上最慢的一条链路。
InterconnectPath shortest_path(const TopologyAdj& graph, uint32_t src, uint32_t dst,
                               const std::string& path)
{
    if (src == dst) return {1, 0, 0};
    if (graph.find(src) == graph.end() || graph.find(dst) == graph.end()) {
        throw std::runtime_error("chiplet node missing from topology " + path
                                 + ": " + std::to_string(src) + " -> " + std::to_string(dst));
    }

    std::unordered_map<uint32_t, InterconnectPath> best;
    using QueueItem = std::pair<uint64_t, uint32_t>;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;
    best[src] = {0, 0, 0};
    pq.push({0, src});
    while (!pq.empty()) {
        const auto [distance, u] = pq.top();
        pq.pop();
        const InterconnectPath& here = best[u];
        if (distance != here.delay_cycles) continue;
        if (u == dst) return here;
        for (const TopologyLink& link : graph.at(u)) {
            const InterconnectPath candidate{
                here.hops + 1,
                here.delay_cycles + link.weight,
                std::max(here.max_link_cycles, link.weight)};
            const auto it = best.find(link.to);
            if (it != best.end() && it->second.delay_cycles <= candidate.delay_cycles) continue;
            best[link.to] = candidate;
            pq.push({candidate.delay_cycles, link.to});
        }
    }
    throw std::runtime_error("no path in topology " + path + ": "
                             + std::to_string(src) + " -> " + std::to_string(dst));
}

} // namespace

InterconnectPath estimate_interconnect_path(const BenchmarkCase& bench,
                                            uint32_t from_chiplet,
                                            uint32_t to_chiplet)
{
    if (from_chiplet == to_chiplet) return {1, 0, 0};
    const std::string& path = bench.interconnect.topology_file;
    if (path.empty()) {
        throw std::runtime_error("topology_file is required to resolve interconnect paths");
    }
    static std::unordered_map<std::string, TopologyAdj> cache;
    auto it = cache.find(path);
    if (it == cache.end()) {
        it = cache.emplace(path, load_topology_graph(path)).first;
    }
    return shortest_path(it->second,
                         topology_node_id(bench, from_chiplet),
                         topology_node_id(bench, to_chiplet),
                         path);
}

// 零负载传输延迟：头微片走完最短路，其余微片在其后流水。每条链路同时最多容纳
// buffer_size 个微片，所以整包的串行化成本是 flits/buffer_size 个链路时间，
// 取路径上最慢的那条链路。排队成分留给 PopNet。
uint64_t estimate_popnet_transfer_ns(uint64_t bytes,
                                     const PopNetLinkParams& link,
                                     const InterconnectPath& path)
{
    const int bytes_per_flit = std::max(1, link.flit_size_F * 8);
    const uint64_t flits = std::max<uint64_t>(
        1, (bytes + static_cast<uint64_t>(bytes_per_flit) - 1)
               / static_cast<uint64_t>(bytes_per_flit));
    const double buffer = std::max(1, link.buffer_size);
    const double freq = std::max(link.noc_freq_ghz, 1e-9);
    const double cycles = static_cast<double>(path.delay_cycles)
                          + static_cast<double>(flits)
                                * static_cast<double>(path.max_link_cycles) / buffer;
    return std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(cycles / freq)));
}

ParallelStageSimulator::ParallelStageSimulator(
    uint32_t num_threads,
    PopNetLinkParams link_params,
    Gem5BridgeConfig gem5_config,
    GpgpuSimBridgeConfig gpgpusim_config,
    ScaleSimBridgeConfig scalesim_config,
    StageCacheConfig stage_cache,
    SniperBridgeConfig sniper_config,
    NativeBridgeConfig native_config)
    : num_threads_(std::max<uint32_t>(1, num_threads))
    , link_params_(std::move(link_params))
    , gem5_config_(std::move(gem5_config))
    , gpgpusim_config_(std::move(gpgpusim_config))
    , scalesim_config_(std::move(scalesim_config))
    , stage_cache_(std::move(stage_cache))
    , sniper_config_(std::move(sniper_config))
    , native_config_(std::move(native_config))
{
}

namespace {

void fill_stage_result_from_kv(StageSimResult& result,
                               const std::unordered_map<std::string, std::string>& kv)
{
    // A cache entry carries the original power result, not inputs for a new
    // estimate. Missing power fields make this a cache miss.
    result.dynamic_compute_mw = std::stod(kv.at("dynamic_compute_mw"));
    result.dynamic_mem_mw = std::stod(kv.at("dynamic_mem_mw"));
    result.dynamic_ctrl_mw = std::stod(kv.at("dynamic_ctrl_mw"));
    result.dynamic_total_mw = std::stod(kv.at("dynamic_total_mw"));
    result.dynamic_energy_nj = std::stod(kv.at("dynamic_energy_nj"));
    result.duration_ns = std::stoull(kv.at("duration_ns"));
    result.ipc = to_double(kv, "ipc", 0.0);
    result.cpi = to_double(kv, "cpi", 0.0);
    result.cpu_ctrl_spec_norm = to_double(kv, "cpu_ctrl_spec_norm", 0.0);
    result.util = to_double(kv, "util", 0.0);
    result.mem_bw_gbps = to_double(kv, "mem_bw_gbps", 0.0);
    result.cache_miss_rate = to_double(kv, "cache_miss_rate", 0.0);
    result.compute_util = to_double(kv, "compute_util", 0.0);
    result.dram_bw_gbps = to_double(kv, "dram_bw_gbps", 0.0);
    result.dram_reads = to_u64(kv, "dram_reads", 0);
    result.dram_writes = to_u64(kv, "dram_writes", 0);
    result.dram_bytes = to_u64(kv, "dram_bytes", 0);
    result.mem_controller_bytes = to_u64(kv, "mem_controller_bytes", 0);
    result.kernel_count = to_u64(kv, "kernel_count", 0);
    result.gpu_sim_cycles = to_u64(kv, "gpu_sim_cycles", 0);
    result.has_activity_metrics = true;
    for (const char* key : {"ipc", "cpi", "cpu_ctrl_spec_norm", "util",
                            "mem_bw_gbps", "cache_miss_rate", "compute_util",
                            "dram_bw_gbps", "dram_reads", "dram_writes",
                            "dram_bytes", "mem_controller_bytes", "kernel_count",
                            "gpu_sim_cycles"}) {
        if (kv.find(key) == kv.end()) result.has_activity_metrics = false;
    }
    result.has_cached_power = true;
}

} // namespace

StageSimResult ParallelStageSimulator::simulate_single_stage(
    const StageDefinition& stage, const std::string& chiplet_type,
    bool first_on_chiplet)
{
    StageSimResult result;
    result.stage_id = stage.id;
    result.stage_index = stage.index;
    result.chiplet_id = stage.chiplet;
    result.chiplet_type = chiplet_type;
    result.wall_time_start_s = now_seconds();

    if (stage.stage_role == "rx" || stage.stage_role == "tx") {
        result.result_source = "analytical";
        result.backend = "PopNet-analytical";
        const uint64_t bytes = stage.transfer_bytes > 0 ? stage.transfer_bytes : 1;
        result.duration_ns = estimate_popnet_transfer_ns(bytes, link_params_);
        result.wall_time_end_s = now_seconds();
        return result;
    }

    // A relay stage forwards data without computing on it, so no backend runs.
    // It exists to give the transfers it produces their own point on the
    // chiplet's timeline.
    if (stage.stage_role == "relay") {
        result.result_source = "relay";
        result.backend = "none";
        result.duration_ns = 1;
        result.wall_time_end_s = now_seconds();
        return result;
    }

    // Local cost stated by the workload rather than measured by a backend.
    if (stage.fixed_duration_ns > 0) {
        result.result_source = "fixed";
        result.backend = "manual";
        result.duration_ns = stage.fixed_duration_ns;
        result.wall_time_end_s = now_seconds();
        return result;
    }

    if (stage_cache_.enabled()) {
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(stage_cache_.bridge_script)
            << " --cache-json " << shell_escape(stage_cache_.cache_json)
            << " --stage-id " << shell_escape(stage.id);
        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            fill_stage_result_from_kv(result, kv);
            result.result_source = "cache";
            const auto cached_backend = kv.find("backend");
            result.backend = cached_backend == kv.end() ? "cache" : cached_backend->second;
            result.wall_time_end_s = now_seconds();
            std::cout << "       [stage-cache] " << stage.id
                      << " duration=" << result.duration_ns << "ns\n";
            return result;
        } catch (const std::exception& e) {
            std::cerr << "[warn] stage cache miss for " << stage.id
                      << ": " << e.what() << " (falling back to simulator)\n";
        }
    }

    if (chiplet_type == "cpu" && !stage.compiled_binary.empty()) {
        result.result_source = "backend";
        result.backend = "gem5";
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(gem5_config_.bridge_script)
            << " --stage-id " << shell_escape(stage.id)
            << " --cpu-binary " << shell_escape(stage.compiled_binary)
            << " --num-cores " << std::max<uint32_t>(1, gem5_config_.num_cores)
            << " --retire-width " << gem5_config_.retire_width
            << " --cpu-clock " << shell_escape(gem5_config_.cpu_clock)
            << " --cpu-type " << shell_escape(gem5_config_.cpu_type);
        if (!gem5_config_.gem5_bin.empty())
            cmd << " --gem5-bin " << shell_escape(gem5_config_.gem5_bin);
        if (!gem5_config_.gem5_config.empty())
            cmd << " --gem5-config " << shell_escape(gem5_config_.gem5_config);

        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            result.duration_ns = required_duration(kv);
            result.ipc = required_metric(kv, "ipc");
            result.cpi = required_metric(kv, "cpi");
            result.cpu_ctrl_spec_norm = required_metric(kv, "ctrl_spec_norm");
            result.util = required_metric(kv, "util_hint");
            result.mem_bw_gbps = required_metric(kv, "mem_bw_gbps");
            result.cache_miss_rate = required_metric(kv, "cache_miss_rate");
        } catch (const std::exception& e) {
            throw std::runtime_error("stage " + stage.id + " backend gem5 failed; command: "
                                     + cmd.str() + "\n" + e.what());
        }
    } else if (chiplet_type == "gpu" && !stage.gpu_binary.empty()) {
        result.result_source = "backend";
        result.backend = "GPGPU-Sim";
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(gpgpusim_config_.bridge_script)
            << " --stage-id " << shell_escape(stage.id)
            << " --gpu-binary " << shell_escape(stage.gpu_binary)
            << " --gpu-workdir " << shell_escape(stage.gpu_workdir);
        if (!stage.gpu_args.empty())
            cmd << " --gpu-args " << shell_escape(stage.gpu_args);
        if (!gpgpusim_config_.gpgpusim_root.empty())
            cmd << " --gpgpusim-root " << shell_escape(gpgpusim_config_.gpgpusim_root);
        if (!gpgpusim_config_.gpgpusim_setup.empty())
            cmd << " --gpgpusim-setup " << shell_escape(gpgpusim_config_.gpgpusim_setup);
        if (!gpgpusim_config_.gpgpusim_config.empty())
            cmd << " --config-path " << shell_escape(gpgpusim_config_.gpgpusim_config);
        if (!gpgpusim_config_.gpgpusim_build.empty())
            cmd << " --gpgpusim-build " << shell_escape(gpgpusim_config_.gpgpusim_build);
        if (!gpgpusim_config_.cuda_install_path.empty())
            cmd << " --cuda-install-path " << shell_escape(gpgpusim_config_.cuda_install_path);

        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            result.duration_ns = required_duration(kv);
            result.compute_util = required_metric(kv, "compute_util");
            result.dram_bw_gbps = required_metric(kv, "dram_bw_gbps");
            result.cache_miss_rate = required_metric(kv, "cache_miss_rate");
            result.dram_reads = to_u64(kv, "dram_reads", 0);
            result.dram_writes = to_u64(kv, "dram_writes", 0);
            result.dram_bytes = to_u64(kv, "dram_bytes", 0);
            result.mem_controller_bytes = to_u64(kv, "mem_controller_bytes", result.dram_bytes);
            result.kernel_count = to_u64(kv, "kernel_count", 0);
            result.gpu_sim_cycles = to_u64(kv, "gpu_sim_cycles", 0);
            result.mem_bw_gbps = result.dram_bw_gbps;
            result.util = result.compute_util;
        } catch (const std::exception& e) {
            throw std::runtime_error("stage " + stage.id + " backend GPGPU-Sim failed; command: "
                                     + cmd.str() + "\n" + e.what());
        }
    } else if (chiplet_type == "sniper" && !stage.ext_binary.empty()) {
        result.result_source = "backend";
        result.backend = "Sniper";
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(sniper_config_.bridge_script)
            << " --stage-id " << shell_escape(stage.id)
            << " --binary " << shell_escape(stage.ext_binary);
        if (!stage.ext_args.empty())
            cmd << " --args " << shell_escape(stage.ext_args);
        if (!stage.ext_workdir.empty())
            cmd << " --workdir " << shell_escape(stage.ext_workdir);
        if (!sniper_config_.sniper_root.empty())
            cmd << " --sniper-root " << shell_escape(sniper_config_.sniper_root);
        if (!sniper_config_.sniper_config.empty())
            cmd << " --sniper-config " << shell_escape(sniper_config_.sniper_config);

        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            result.duration_ns = required_duration(kv);
            result.ipc = to_double(kv, "ipc", 0.0);
            result.cpi = to_double(kv, "cpi", 0.0);
            result.cpu_ctrl_spec_norm = to_double(kv, "ctrl_spec_norm", 0.0);
            result.util = to_double(kv, "util_hint", 0.0);

            // Every stage on this chiplet is its own SniperSim process and so
            // pays the process cold start again. The chiplet's program pays it
            // once, so charge it only to the chiplet's first stage.
            if (!first_on_chiplet && sniper_config_.process_floor_ns > 0) {
                const uint64_t floor_ns = sniper_config_.process_floor_ns;
                const uint64_t raw_ns = result.duration_ns;
                result.duration_ns =
                    raw_ns > floor_ns ? raw_ns - floor_ns : 1;
                std::cout << "       [sniper] " << stage.id << " duration "
                          << raw_ns << "ns - process floor " << floor_ns
                          << "ns = " << result.duration_ns << "ns\n";
            }
        } catch (const std::exception& e) {
            throw std::runtime_error("stage " + stage.id + " backend Sniper failed; command: "
                                     + cmd.str() + "\n" + e.what());
        }
    } else if (chiplet_type == "native" && !stage.ext_binary.empty()) {
        result.result_source = "native";
        result.backend = "native";
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(native_config_.bridge_script)
            << " --stage-id " << shell_escape(stage.id)
            << " --binary " << shell_escape(stage.ext_binary)
            << " --duration-mode " << shell_escape(native_config_.duration_mode);
        if (!stage.ext_args.empty())
            cmd << " --args " << shell_escape(stage.ext_args);
        if (!stage.ext_workdir.empty())
            cmd << " --workdir " << shell_escape(stage.ext_workdir);

        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            result.duration_ns = required_duration(kv, true);
            result.util = required_metric(kv, "util_hint");
        } catch (const std::exception& e) {
            throw std::runtime_error("stage " + stage.id + " backend native failed; command: "
                                     + cmd.str() + "\n" + e.what());
        }
    } else if (chiplet_type == "dnn" && !stage.dnn_topology.empty()) {
        result.result_source = "backend";
        result.backend = "SCALE-Sim";
        std::ostringstream cmd;
        cmd << "python3 " << shell_escape(scalesim_config_.bridge_script)
            << " --stage-id " << shell_escape(stage.id)
            << " --topology " << shell_escape(stage.dnn_topology);

        // Prefer per-stage config, fall back to global default
        if (!stage.dnn_config.empty())
            cmd << " --config " << shell_escape(stage.dnn_config);
        else if (!scalesim_config_.default_config.empty())
            cmd << " --config " << shell_escape(scalesim_config_.default_config);

        if (!stage.dnn_input_type.empty())
            cmd << " --input-type " << shell_escape(stage.dnn_input_type);

        if (!stage.dnn_layout.empty())
            cmd << " --layout " << shell_escape(stage.dnn_layout);

        try {
            auto output = run_command(cmd.str());
            auto kv = parse_kv(output);
            result.duration_ns = required_duration(kv);
            result.compute_util = required_metric(kv, "compute_util");
            result.util = result.compute_util;
            result.mem_bw_gbps = required_metric(kv, "sram_bw_gbps");
            result.dram_bw_gbps = required_metric(kv, "dram_bw_gbps");
            result.cache_miss_rate = required_metric(kv, "stall_ratio");
            result.kernel_count = to_u64(kv, "layer_count", 0);
            result.gpu_sim_cycles = to_u64(kv, "total_cycles", 0);
        } catch (const std::exception& e) {
            throw std::runtime_error("stage " + stage.id + " backend SCALE-Sim failed; command: "
                                     + cmd.str() + "\n" + e.what());
        }
    } else {
        throw std::runtime_error("stage " + stage.id + " has no executable/topology for backend "
                                 + chiplet_type);
    }

    result.wall_time_end_s = now_seconds();
    return result;
}

std::vector<StageSimResult> ParallelStageSimulator::run_stages(const BenchmarkCase& bench)
{
    const auto& stages = bench.stages;
    const size_t n = stages.size();
    if (n == 0) return {};

    std::unordered_map<uint32_t, std::string> chiplet_type;
    for (const auto& c : bench.chiplets) {
        chiplet_type[c.id] = c.type;
    }

    // Lowest declaration index per chiplet: the stage that stands in for the
    // start of that chiplet's program, and so the one that keeps the backend's
    // process cold start.
    std::unordered_map<uint32_t, uint32_t> first_index;
    for (const auto& s : stages) {
        auto it = first_index.find(s.chiplet);
        if (it == first_index.end() || s.index < it->second) {
            first_index[s.chiplet] = s.index;
        }
    }

    std::vector<StageSimResult> results(n);
    std::mutex mu;
    std::condition_variable cv;
    uint32_t active_threads = 0;
    size_t next_to_launch = 0;
    std::exception_ptr failure;

    auto worker = [&](size_t idx) {
        try {
            const std::string& ctype = chiplet_type.at(stages[idx].chiplet);
            const bool is_first = first_index.at(stages[idx].chiplet) == stages[idx].index;
            results[idx] = simulate_single_stage(stages[idx], ctype, is_first);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mu);
            if (!failure) failure = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            --active_threads;
        }
        cv.notify_all();
    };

    std::vector<std::thread> threads;

    while (next_to_launch < n) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return failure || active_threads < num_threads_; });
        if (failure) break;

        while (next_to_launch < n && active_threads < num_threads_) {
            size_t idx = next_to_launch++;
            ++active_threads;
            try {
                threads.emplace_back(worker, idx);
            } catch (...) {
                --active_threads;
                failure = std::current_exception();
                break;
            }
        }
    }

    {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return active_threads == 0; });
    }

    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }

    if (failure) std::rethrow_exception(failure);

    return results;
}

std::vector<TransferSimResult> ParallelStageSimulator::compute_transfers(
    const BenchmarkCase& bench)
{
    std::vector<TransferSimResult> transfers;

    std::unordered_map<std::string, const StageDefinition*> stage_map;
    for (const auto& s : bench.stages) {
        stage_map[s.id] = &s;
    }

    for (const auto& stage : bench.stages) {
        for (const auto& dep_id : stage.depends_on) {
            auto it = stage_map.find(dep_id);
            if (it == stage_map.end()) continue;

            const auto* from = it->second;
            const auto* to = &stage;

            // Payload is a property of the edge: prefer the consumer's per-edge
            // entry, fall back to the producer's output size.
            uint64_t edge_bytes = from->transfer_bytes;
            auto edge_it = to->edge_bytes.find(dep_id);
            if (edge_it != to->edge_bytes.end()) edge_bytes = edge_it->second;

            if (from->chiplet != to->chiplet && edge_bytes > 0) {
                TransferSimResult tr;
                tr.from_stage = from->id;
                tr.to_stage = to->id;
                tr.from_chiplet = from->chiplet;
                tr.to_chiplet = to->chiplet;
                tr.bytes = edge_bytes;
                tr.transfer_ns = estimate_popnet_transfer_ns(
                    tr.bytes, link_params_,
                    estimate_interconnect_path(bench, tr.from_chiplet, tr.to_chiplet));
                tr.interconnect_energy_nj = PowerModel::interconnect_energy_nj(bench, tr);
                transfers.push_back(tr);
            }
        }
    }

    return transfers;
}

} // namespace ctp
