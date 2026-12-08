#include "benchmark_loader.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ctp {

namespace {

namespace fs = std::filesystem;

std::string trim(const std::string& s)
{
    auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

std::string strip_quotes(const std::string& s)
{
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

int indent_level(const std::string& line)
{
    int count = 0;
    for (char c : line) {
        if (c == ' ') ++count;
        else break;
    }
    return count;
}

bool starts_with(const std::string& s, const std::string& prefix)
{
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::vector<long> parse_long_list_inline(const std::string& value)
{
    std::vector<long> result;
    std::string v = trim(value);
    if (v.empty() || v == "[]" || v == "~") return result;
    if (v.front() == '[') v = v.substr(1);
    if (!v.empty() && v.back() == ']') v.pop_back();
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto t = trim(item);
        if (!t.empty()) result.push_back(std::stol(t));
    }
    return result;
}

std::vector<std::string> parse_yaml_list_inline(const std::string& value)
{
    std::vector<std::string> result;
    std::string v = trim(value);
    if (v.empty() || v == "[]" || v == "~") return result;
    if (v.front() == '[') v = v.substr(1);
    if (!v.empty() && v.back() == ']') v.pop_back();
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto t = trim(item);
        if (!t.empty()) result.push_back(strip_quotes(t));
    }
    return result;
}

ChipletConfig parse_chiplet_inline(const std::string& line)
{
    ChipletConfig cc;
    std::string s = trim(line);
    if (s.front() == '{') s = s.substr(1);
    if (!s.empty() && s.back() == '}') s.pop_back();
    std::stringstream ss(s);
    std::string pair;
    while (std::getline(ss, pair, ',')) {
        auto colon = pair.find(':');
        if (colon == std::string::npos) continue;
        auto key = trim(pair.substr(0, colon));
        auto val = trim(strip_quotes(trim(pair.substr(colon + 1))));
        if (key == "id") cc.id = static_cast<uint32_t>(std::stoul(val));
        else if (key == "type") cc.type = val;
        else if (key == "name") cc.name = val;
    }
    return cc;
}

bool is_relative_path(const std::string& path)
{
    if (path.empty()) return false;
    return fs::path(path).is_relative();
}

} // namespace

std::string find_project_root(const std::string& case_dir)
{
    fs::path cur = fs::absolute(fs::path(case_dir));
    const fs::path marker = fs::path("src") / "bridge_scripts" / "gem5_runtime_bridge.py";
    while (true) {
        if (fs::exists(cur / marker)) {
            return cur.string();
        }
        if (!cur.has_parent_path() || cur.parent_path() == cur) {
            break;
        }
        cur = cur.parent_path();
    }
    throw std::runtime_error(
        "ParaDAG-Sim project root not found (missing src/bridge_scripts/gem5_runtime_bridge.py) "
        "starting from: " + case_dir);
}

BenchmarkCase load_benchmark_case(const std::string& case_dir)
{
    const fs::path dir(case_dir);
    const fs::path config_yml = dir / "config.yml";
    const fs::path config_yaml = dir / "config.yaml";
    fs::path config_path;
    if (fs::exists(config_yml)) {
        config_path = config_yml;
    } else if (fs::exists(config_yaml)) {
        config_path = config_yaml;
    }
    if (!fs::exists(config_path)) {
        throw std::runtime_error("config.yml/config.yaml not found in: " + case_dir);
    }

    std::ifstream fin(config_path.string());
    if (!fin) {
        throw std::runtime_error("cannot open: " + config_path.string());
    }

    BenchmarkCase bench;
    const fs::path case_root = fs::canonical(dir);
    bench.case_dir = case_root.string();

    enum class Section { None, Chiplets, Stages, Interconnect, PowerModel };
    Section section = Section::None;
    std::string power_subsection;

    StageDefinition current_stage;
    bool in_stage = false;
    bool in_depends = false;

    auto flush_stage = [&]() {
        if (in_stage) {
            if (!current_stage.src.empty()) {
                fs::path src_path(current_stage.src);
                if (src_path.is_relative()) src_path = case_root / src_path;
                current_stage.src = src_path.lexically_normal().string();
            }
            if (!current_stage.gpu_binary.empty()) {
                fs::path gpu_binary(current_stage.gpu_binary);
                if (gpu_binary.is_relative()) gpu_binary = case_root / gpu_binary;
                current_stage.gpu_binary = gpu_binary.lexically_normal().string();
            }
            if (!current_stage.gpu_workdir.empty()) {
                fs::path gpu_workdir(current_stage.gpu_workdir);
                if (gpu_workdir.is_relative()) gpu_workdir = case_root / gpu_workdir;
                current_stage.gpu_workdir = gpu_workdir.lexically_normal().string();
            }
            if (!current_stage.dnn_topology.empty()) {
                fs::path topo_path(current_stage.dnn_topology);
                if (topo_path.is_relative()) topo_path = case_root / topo_path;
                current_stage.dnn_topology = topo_path.lexically_normal().string();
            }
            if (!current_stage.dnn_config.empty()) {
                fs::path cfg_path(current_stage.dnn_config);
                if (cfg_path.is_relative()) cfg_path = case_root / cfg_path;
                current_stage.dnn_config = cfg_path.lexically_normal().string();
            }
            if (!current_stage.dnn_layout.empty()) {
                fs::path layout_path(current_stage.dnn_layout);
                if (layout_path.is_relative()) layout_path = case_root / layout_path;
                current_stage.dnn_layout = layout_path.lexically_normal().string();
            }
            if (!current_stage.ext_binary.empty()) {
                fs::path ext_path(current_stage.ext_binary);
                if (ext_path.is_relative()) ext_path = case_root / ext_path;
                current_stage.ext_binary = ext_path.lexically_normal().string();
            }
            if (!current_stage.ext_workdir.empty()) {
                fs::path ext_wd(current_stage.ext_workdir);
                if (ext_wd.is_relative()) ext_wd = case_root / ext_wd;
                current_stage.ext_workdir = ext_wd.lexically_normal().string();
            }
            // Split "producer_id:bytes" dependencies into the dependency itself
            // plus the payload of that incoming edge.
            for (auto& dep : current_stage.depends_on) {
                const auto colon = dep.find(':');
                if (colon == std::string::npos) continue;
                const std::string producer = dep.substr(0, colon);
                const std::string bytes_text = dep.substr(colon + 1);
                if (producer.empty() || bytes_text.empty()) continue;
                current_stage.edge_bytes[producer] = std::stoull(bytes_text);
                dep = producer;
            }
            bench.stages.push_back(current_stage);
        }
        current_stage = StageDefinition{};
        in_stage = false;
        in_depends = false;
    };

    std::string line;
    while (std::getline(fin, line)) {
        std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') continue;

        int indent = indent_level(line);

        if (indent == 0 && trimmed == "chiplets:") {
            flush_stage();
            section = Section::Chiplets;
            continue;
        }
        if (indent == 0 && trimmed == "stages:") {
            flush_stage();
            section = Section::Stages;
            continue;
        }
        if (indent == 0 && trimmed == "interconnect:") {
            flush_stage();
            section = Section::Interconnect;
            continue;
        }
        if (indent == 0 && trimmed == "power_model:") {
            flush_stage();
            section = Section::PowerModel;
            power_subsection.clear();
            continue;
        }
        if (indent == 0 && trimmed.find(':') != std::string::npos) {
            flush_stage();
            auto colon = trimmed.find(':');
            auto key = trim(trimmed.substr(0, colon));
            auto val = trim(trimmed.substr(colon + 1));
            if (key == "name") {
                bench.name = strip_quotes(val);
            } else if (key == "sniper_process_floor_ns") {
                bench.sniper_process_floor_ns = std::stoull(strip_quotes(val));
            } else if (key == "popnet_passes") {
                bench.popnet_passes = std::stoi(strip_quotes(val));
            }
            section = Section::None;
            continue;
        }

        if (section == Section::Interconnect) {
            if (indent >= 2) {
                auto colon = trimmed.find(':');
                if (colon == std::string::npos) continue;
                auto key = trim(trimmed.substr(0, colon));
                auto val = trim(trimmed.substr(colon + 1));
                auto& ic = bench.interconnect;
                if (key == "mode") {
                    ic.mode = strip_quotes(val);
                } else if (key == "noc_freq_ghz") {
                    ic.noc_freq_ghz = std::stod(val);
                } else if (key == "popnet_binary") {
                    ic.popnet_binary = strip_quotes(val);
                } else if (key == "topology_file") {
                    ic.topology_file = strip_quotes(val);
                } else if (key == "work_dir") {
                    ic.work_dir = strip_quotes(val);
                } else if (key == "delay_output") {
                    ic.delay_output = strip_quotes(val);
                } else if (key == "ary_number") {
                    ic.ary_number = static_cast<int>(std::stol(val));
                } else if (key == "cube_number") {
                    ic.cube_number = static_cast<int>(std::stol(val));
                } else if (key == "routing_alg") {
                    ic.routing_alg = static_cast<int>(std::stol(val));
                } else if (key == "routing") {
                    const std::string r = strip_quotes(val);
                    if (r == "xy" || r == "XY") ic.routing_alg = 0;
                    else if (r == "txy" || r == "TXY") ic.routing_alg = 1;
                    else if (r == "chiplet_mesh") ic.routing_alg = 2;
                    else if (r == "chiplet_star") ic.routing_alg = 3;
                    else if (r == "graph") ic.routing_alg = 4;
                    else if (r == "reconfig_graph") ic.routing_alg = 5;
                    else ic.routing_alg = static_cast<int>(std::stol(r));
                } else if (key == "flit_size_F") {
                    ic.flit_size_F = static_cast<int>(std::stol(val));
                } else if (key == "virtual_channels") {
                    ic.virtual_channels = static_cast<int>(std::stol(val));
                } else if (key == "buffer_size") {
                    ic.buffer_size = static_cast<int>(std::stol(val));
                } else if (key == "outbuffer_size") {
                    ic.outbuffer_size = static_cast<int>(std::stol(val));
                } else if (key == "link_length") {
                    ic.link_length = static_cast<int>(std::stol(val));
                } else if (key == "sim_length") {
                    ic.sim_length = std::stol(val);
                } else if (starts_with(key, "chiplet_")) {
                    // chiplet_<id>: [n0, n1, ...]
                    try {
                        const std::string idstr = key.substr(std::string("chiplet_").size());
                        const uint32_t cid = static_cast<uint32_t>(std::stoul(idstr));
                        ic.chiplet_nodes[cid] = parse_long_list_inline(val);
                    } catch (...) {
                        // ignore malformed chiplet key
                    }
                }
            }
            continue;
        }

        if (section == Section::PowerModel) {
            if (indent == 2 && trimmed.back() == ':') {
                power_subsection = trim(trimmed.substr(0, trimmed.size() - 1));
                continue;
            }
            if (indent >= 4) {
                auto colon = trimmed.find(':');
                if (colon == std::string::npos) continue;
                auto key = trim(trimmed.substr(0, colon));
                auto val = trim(trimmed.substr(colon + 1));
                if (val.empty()) continue;

                if (power_subsection == "cpu") {
                    auto& cfg = bench.power_model.cpu;
                    if (key == "num_cores") cfg.num_cores = static_cast<uint32_t>(std::stoul(val));
                    else if (key == "cpu_clock") cfg.cpu_clock = strip_quotes(val);
                    else if (key == "cpu_type") cfg.cpu_type = strip_quotes(val);
                    else if (key == "retire_width") cfg.retire_width = std::stod(val);
                    else if (key == "mem_bw_peak_gbps") cfg.mem_bw_peak_gbps = std::stod(val);
                    else if (key == "gem5_bin") cfg.gem5_bin = strip_quotes(val);
                    else if (key == "gem5_config") cfg.gem5_config = strip_quotes(val);
                    else if (key == "coeff_compute_mw") cfg.coeff_compute_mw = std::stod(val);
                    else if (key == "coeff_mem_mw") cfg.coeff_mem_mw = std::stod(val);
                    else if (key == "coeff_miss_mw") cfg.coeff_miss_mw = std::stod(val);
                    else if (key == "coeff_ctrl_mw") cfg.coeff_ctrl_mw = std::stod(val);
                } else if (power_subsection == "gpu") {
                    auto& cfg = bench.power_model.gpu;
                    if (key == "dram_bw_peak_gbps") cfg.dram_bw_peak_gbps = std::stod(val);
                    else if (key == "coeff_compute_mw") cfg.coeff_compute_mw = std::stod(val);
                    else if (key == "coeff_dram_mw") cfg.coeff_dram_mw = std::stod(val);
                    else if (key == "coeff_miss_mw") cfg.coeff_miss_mw = std::stod(val);
                    else if (key == "coeff_launch_mw") cfg.coeff_launch_mw = std::stod(val);
                } else if (power_subsection == "dnn") {
                    auto& cfg = bench.power_model.dnn;
                    if (key == "sram_bw_peak_gbps") cfg.sram_bw_peak_gbps = std::stod(val);
                    else if (key == "dram_bw_peak_gbps") cfg.dram_bw_peak_gbps = std::stod(val);
                    else if (key == "coeff_compute_mw") cfg.coeff_compute_mw = std::stod(val);
                    else if (key == "coeff_sram_mw") cfg.coeff_sram_mw = std::stod(val);
                    else if (key == "coeff_dram_mw") cfg.coeff_dram_mw = std::stod(val);
                } else if (power_subsection == "generic") {
                    auto& cfg = bench.power_model.generic;
                    if (key == "coeff_util_mw") cfg.coeff_util_mw = std::stod(val);
                } else if (power_subsection == "interconnect") {
                    auto& cfg = bench.power_model.interconnect;
                    if (key == "default_epb_pj") cfg.default_epb_pj = std::stod(val);
                    else if (key == "txrx_overhead_nj") cfg.txrx_overhead_nj = std::stod(val);
                    else if (key == "hop_energy_scale") cfg.hop_energy_scale = std::stod(val);
                }
            }
            continue;
        }

        if (section == Section::Chiplets) {
            if (starts_with(trimmed, "- {")) {
                bench.chiplets.push_back(parse_chiplet_inline(trimmed.substr(2)));
            }
            continue;
        }

        if (section == Section::Stages) {
            if (starts_with(trimmed, "- id:")) {
                flush_stage();
                in_stage = true;
                current_stage.id = strip_quotes(trim(trimmed.substr(5)));
                continue;
            }

            if (in_stage && indent >= 4) {
                if (in_depends && starts_with(trimmed, "- ")) {
                    current_stage.depends_on.push_back(
                        strip_quotes(trim(trimmed.substr(2))));
                    continue;
                }
                in_depends = false;

                auto colon = trimmed.find(':');
                if (colon == std::string::npos) continue;
                auto key = trim(trimmed.substr(0, colon));
                auto val = trim(trimmed.substr(colon + 1));

                if (key == "index") {
                    current_stage.index = static_cast<uint32_t>(std::stoul(val));
                } else if (key == "chiplet") {
                    current_stage.chiplet = static_cast<uint32_t>(std::stoul(val));
                } else if (key == "src") {
                    if (val != "~" && !val.empty())
                        current_stage.src = strip_quotes(val);
                } else if (key == "gpu_binary") {
                    if (val != "~" && !val.empty())
                        current_stage.gpu_binary = strip_quotes(val);
                } else if (key == "gpu_workdir") {
                    if (val != "~" && !val.empty())
                        current_stage.gpu_workdir = strip_quotes(val);
                } else if (key == "gpu_args") {
                    if (val != "~" && !val.empty())
                        current_stage.gpu_args = strip_quotes(val);
                } else if (key == "dnn_topology") {
                    if (val != "~" && !val.empty())
                        current_stage.dnn_topology = strip_quotes(val);
                } else if (key == "dnn_config") {
                    if (val != "~" && !val.empty())
                        current_stage.dnn_config = strip_quotes(val);
                } else if (key == "dnn_input_type") {
                    current_stage.dnn_input_type = strip_quotes(val);
                } else if (key == "dnn_layout") {
                    if (val != "~" && !val.empty())
                        current_stage.dnn_layout = strip_quotes(val);
                } else if (key == "ext_binary") {
                    if (val != "~" && !val.empty())
                        current_stage.ext_binary = strip_quotes(val);
                } else if (key == "ext_args") {
                    if (val != "~" && !val.empty())
                        current_stage.ext_args = strip_quotes(val);
                } else if (key == "ext_workdir") {
                    if (val != "~" && !val.empty())
                        current_stage.ext_workdir = strip_quotes(val);
                } else if (key == "fixed_duration_ns") {
                    current_stage.fixed_duration_ns = std::stoull(val);
                } else if (key == "transfer_bytes") {
                    current_stage.transfer_bytes = std::stoull(val);
                } else if (key == "stage_role") {
                    current_stage.stage_role = strip_quotes(val);
                } else if (key == "depends_on") {
                    if (val.empty() || val == "[]") {
                        current_stage.depends_on.clear();
                    } else if (val.front() == '[') {
                        current_stage.depends_on = parse_yaml_list_inline(val);
                    } else {
                        in_depends = true;
                    }
                }
            }
        }
    }
    flush_stage();

    std::stable_sort(bench.stages.begin(), bench.stages.end(),
              [](const StageDefinition& a, const StageDefinition& b) {
                  return a.index < b.index;
              });

    if (!bench.interconnect.topology_file.empty()
        && is_relative_path(bench.interconnect.topology_file)) {
        bench.interconnect.topology_file =
            (case_root / bench.interconnect.topology_file).lexically_normal().string();
    }
    if (!bench.interconnect.work_dir.empty() && is_relative_path(bench.interconnect.work_dir)) {
        bench.interconnect.work_dir =
            (case_root / bench.interconnect.work_dir).lexically_normal().string();
    }
    if (!bench.interconnect.popnet_binary.empty()
        && is_relative_path(bench.interconnect.popnet_binary)) {
        bench.interconnect.popnet_binary =
            (case_root / bench.interconnect.popnet_binary).lexically_normal().string();
    }

    for (auto* path : {&bench.power_model.cpu.gem5_bin, &bench.power_model.cpu.gem5_config}) {
        if (!path->empty() && is_relative_path(*path)) {
            *path = (case_root / *path).lexically_normal().string();
        }
    }

    validate_benchmark_case(bench);
    return bench;
}

void validate_benchmark_case(const BenchmarkCase& bench)
{
    std::unordered_set<uint32_t> chiplet_ids;
    for (const auto& chiplet : bench.chiplets) {
        if (!chiplet_ids.insert(chiplet.id).second) {
            throw std::runtime_error("duplicate chiplet id: " + std::to_string(chiplet.id));
        }
    }

    std::unordered_map<std::string, size_t> stage_indices;
    for (size_t i = 0; i < bench.stages.size(); ++i) {
        const auto& stage = bench.stages[i];
        if (stage.id.empty()) throw std::runtime_error("stage id must not be empty");
        if (!stage_indices.emplace(stage.id, i).second) {
            throw std::runtime_error("duplicate stage id: " + stage.id);
        }
        if (chiplet_ids.count(stage.chiplet) == 0) {
            throw std::runtime_error("unknown chiplet " + std::to_string(stage.chiplet)
                                     + " in stage: " + stage.id);
        }
    }

    std::vector<size_t> pending(bench.stages.size(), 0);
    std::vector<std::vector<size_t>> successors(bench.stages.size());
    for (size_t i = 0; i < bench.stages.size(); ++i) {
        for (const auto& dependency : bench.stages[i].depends_on) {
            const auto found = stage_indices.find(dependency);
            if (found == stage_indices.end()) {
                throw std::runtime_error("unknown dependency " + dependency
                                         + " in stage: " + bench.stages[i].id);
            }
            successors[found->second].push_back(i);
            ++pending[i];
        }
    }
    std::queue<size_t> ready;
    for (size_t i = 0; i < pending.size(); ++i) {
        if (pending[i] == 0) ready.push(i);
    }
    size_t visited = 0;
    while (!ready.empty()) {
        const size_t current = ready.front();
        ready.pop();
        ++visited;
        for (size_t successor : successors[current]) {
            if (--pending[successor] == 0) ready.push(successor);
        }
    }
    if (visited != bench.stages.size()) {
        const auto blocked = std::find_if(pending.begin(), pending.end(),
                                          [](size_t count) { return count != 0; });
        const size_t index = static_cast<size_t>(blocked - pending.begin());
        throw std::runtime_error("dependency cycle prevents scheduling stage: "
                                 + bench.stages[index].id);
    }
}

void bind_cpu_stage_binaries(BenchmarkCase& bench)
{
    const fs::path build_dir = fs::path(bench.case_dir) / "build";
    std::unordered_map<uint32_t, std::string> chiplet_type;
    for (const auto& c : bench.chiplets) {
        chiplet_type[c.id] = c.type;
    }

    for (auto& stage : bench.stages) {
        auto it = chiplet_type.find(stage.chiplet);
        if (it == chiplet_type.end() || it->second != "cpu") continue;

        const fs::path bin_path = build_dir / (stage.id + "_cpu");
        if (!fs::exists(bin_path)) {
            throw std::runtime_error(
                "prebuilt CPU binary not found for stage " + stage.id + ": " + bin_path.string());
        }
        stage.compiled_binary = fs::canonical(bin_path).string();
    }
}

void bind_gpu_stage_binaries(BenchmarkCase& bench)
{
    std::unordered_map<uint32_t, std::string> chiplet_type;
    for (const auto& c : bench.chiplets) {
        chiplet_type[c.id] = c.type;
    }

    for (auto& stage : bench.stages) {
        auto it = chiplet_type.find(stage.chiplet);
        if (it == chiplet_type.end()) {
            throw std::runtime_error("unknown chiplet id in stage: " + stage.id);
        }

        if (it->second != "gpu") {
            if (!stage.gpu_binary.empty() || !stage.gpu_workdir.empty() || !stage.gpu_args.empty()) {
                throw std::runtime_error(
                    "non-GPU stage must not declare gpu_binary/gpu_workdir/gpu_args: " + stage.id);
            }
            continue;
        }

        if (!stage.src.empty()) {
            throw std::runtime_error(
                "GPU stages must not declare src; use gpu_binary for prebuilt CUDA executables: " + stage.id);
        }

        // Relay stages run no backend, so they carry no executable.
        if (stage.stage_role == "relay") continue;

        if (stage.gpu_binary.empty()) {
            throw std::runtime_error(
                "missing gpu_binary for GPU stage: " + stage.id);
        }

        fs::path gpu_binary(stage.gpu_binary);
        if (gpu_binary.is_relative()) gpu_binary = fs::path(bench.case_dir) / gpu_binary;
        gpu_binary = gpu_binary.lexically_normal();
        if (!fs::exists(gpu_binary)) {
            throw std::runtime_error(
                "gpu_binary not found for stage " + stage.id + ": " + gpu_binary.string());
        }
        if (fs::is_directory(gpu_binary)) {
            throw std::runtime_error(
                "gpu_binary is a directory for stage " + stage.id + ": " + gpu_binary.string());
        }
        stage.gpu_binary = fs::canonical(gpu_binary).string();

        fs::path gpu_workdir = stage.gpu_workdir.empty()
            ? fs::path(bench.case_dir)
            : fs::path(stage.gpu_workdir);
        if (gpu_workdir.is_relative()) gpu_workdir = fs::path(bench.case_dir) / gpu_workdir;
        gpu_workdir = gpu_workdir.lexically_normal();
        if (!fs::exists(gpu_workdir) || !fs::is_directory(gpu_workdir)) {
            throw std::runtime_error(
                "gpu_workdir not found for stage " + stage.id + ": " + gpu_workdir.string());
        }
        stage.gpu_workdir = fs::canonical(gpu_workdir).string();
    }
}

} // namespace ctp
