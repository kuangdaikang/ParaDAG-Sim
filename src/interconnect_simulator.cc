#include "interconnect_simulator.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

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
    const std::string wrapped = "/bin/bash -lc " + shell_escape(command);
    std::array<char, 4096> buffer{};
    std::string output;
    FILE* pipe = popen(wrapped.c_str(), "r");
    if (!pipe) {
        throw std::runtime_error("failed to popen: " + command);
    }
    while (fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    const int rc = pclose(pipe);
    if (rc != 0) {
        std::string tail = output;
        if (tail.size() > 2000) tail = tail.substr(tail.size() - 2000);
        throw std::runtime_error("command exited with status " + std::to_string(rc)
            + " cmd=" + command + " tail_output=\n" + tail);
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
        const auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        out[line.substr(0, pos)] = line.substr(pos + 1);
    }
    return out;
}

std::string json_escape(const std::string& text)
{
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        switch (c) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += c; break;
        }
    }
    return out;
}

uint64_t to_u64(const std::unordered_map<std::string, std::string>& kv,
                const std::string& key)
{
    const auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) {
        throw std::runtime_error("missing bridge field: " + key);
    }
    return std::stoull(it->second);
}

double to_double(const std::unordered_map<std::string, std::string>& kv,
                 const std::string& key)
{
    const auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) {
        throw std::runtime_error("missing bridge field: " + key);
    }
    const double value = std::stod(it->second);
    if (!std::isfinite(value) || value < 0.0) {
        throw std::runtime_error("invalid bridge field: " + key);
    }
    return value;
}

std::unordered_map<std::string, uint64_t> build_stage_end_ns(
    const std::vector<StageTimeline>& timeline)
{
    std::unordered_map<std::string, uint64_t> out;
    for (const auto& tl : timeline) out[tl.stage_id] = tl.sim_end_ns;
    return out;
}

std::filesystem::path default_popnet_work_dir(const BenchmarkCase& bench)
{
    if (!bench.interconnect.work_dir.empty()) {
        return std::filesystem::path(bench.interconnect.work_dir);
    }
    return std::filesystem::path(bench.case_dir) / "popnet_work";
}

std::filesystem::path write_popnet_request(
    const BenchmarkCase& bench,
    const std::unordered_map<std::string, uint64_t>& stage_end_ns,
    const std::vector<TransferSimResult>& transfers)
{
    namespace fs = std::filesystem;

    const fs::path work_dir = default_popnet_work_dir(bench);
    fs::create_directories(work_dir);
    const fs::path request_path = work_dir / "popnet_bridge_request.json";

    std::ofstream fout(request_path);
    if (!fout) {
        throw std::runtime_error("cannot open PopNet request file: " + request_path.string());
    }

    const auto& ic = bench.interconnect;
    fout << "{\n";
    fout << "  \"mode\": \"" << json_escape(ic.mode) << "\",\n";
    fout << "  \"case_dir\": \"" << json_escape(bench.case_dir) << "\",\n";
    fout << "  \"popnet_binary\": \"" << json_escape(ic.popnet_binary) << "\",\n";
    fout << "  \"topology_file\": \"" << json_escape(ic.topology_file) << "\",\n";
    fout << "  \"work_dir\": \"" << json_escape(work_dir.string()) << "\",\n";
    fout << "  \"delay_output\": \"" << json_escape(ic.delay_output) << "\",\n";
    fout << "  \"noc_freq_ghz\": " << ic.noc_freq_ghz << ",\n";
    fout << "  \"ary_number\": " << ic.ary_number << ",\n";
    fout << "  \"cube_number\": " << ic.cube_number << ",\n";
    fout << "  \"routing_alg\": " << ic.routing_alg << ",\n";
    fout << "  \"flit_size_F\": " << ic.flit_size_F << ",\n";
    fout << "  \"virtual_channels\": " << ic.virtual_channels << ",\n";
    fout << "  \"buffer_size\": " << ic.buffer_size << ",\n";
    fout << "  \"outbuffer_size\": " << ic.outbuffer_size << ",\n";
    fout << "  \"link_length\": " << ic.link_length << ",\n";
    fout << "  \"sim_length\": " << ic.sim_length << ",\n";

    fout << "  \"chiplet_nodes\": {\n";
    size_t chiplet_idx = 0;
    for (const auto& [chiplet_id, nodes] : ic.chiplet_nodes) {
        fout << "    \"" << chiplet_id << "\": [";
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (i) fout << ", ";
            fout << nodes[i];
        }
        fout << "]";
        if (++chiplet_idx < ic.chiplet_nodes.size()) fout << ",";
        fout << "\n";
    }
    fout << "  },\n";

    fout << "  \"transfers\": [\n";
    for (size_t i = 0; i < transfers.size(); ++i) {
        const auto& tr = transfers[i];
        const auto it = stage_end_ns.find(tr.from_stage);
        if (it == stage_end_ns.end()) {
            throw std::runtime_error("missing producer end time for stage: " + tr.from_stage);
        }

        fout << "    {"
             << "\"from_stage\": \"" << json_escape(tr.from_stage) << "\", "
             << "\"to_stage\": \"" << json_escape(tr.to_stage) << "\", "
             << "\"from_chiplet\": " << tr.from_chiplet << ", "
             << "\"to_chiplet\": " << tr.to_chiplet << ", "
             << "\"bytes\": " << tr.bytes << ", "
             << "\"producer_end_ns\": " << it->second
             << "}";
        if (i + 1 < transfers.size()) fout << ",";
        fout << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";

    return request_path;
}

} // namespace

double refine_transfers_with_popnet_bridge(
    const BenchmarkCase& bench,
    std::vector<TransferSimResult>& transfers,
    const DAGScheduleResult& dag_analytic)
{
    using Clock = std::chrono::steady_clock;
    const auto wall_start = Clock::now();

    if (transfers.empty()) {
        return 0.0;
    }

    const auto stage_end_ns = build_stage_end_ns(dag_analytic.timeline);
    for (auto& tr : transfers) {
        tr.analytical_delay_ns = tr.transfer_ns;
        tr.initial_producer_finish_ns = stage_end_ns.at(tr.from_stage);
    }
    const auto request_path = write_popnet_request(bench, stage_end_ns, transfers);
    const auto project_root = find_project_root(bench.case_dir);
    const std::string bridge_script =
        (std::filesystem::path(project_root) / "src" / "bridge_scripts" / "popnet_runtime_bridge.py").string();

    std::ostringstream cmd;
    cmd << "python3 " << shell_escape(bridge_script)
        << " --request-json " << shell_escape(request_path.string()) << " 2>&1";
    const auto kv = parse_kv(run_command(cmd.str()));

    const uint64_t transfer_count = to_u64(kv, "transfer_count");
    if (transfer_count != transfers.size()) {
        throw std::runtime_error(
            "PopNet bridge transfer_count mismatch: expected "
            + std::to_string(transfers.size()) + ", got " + std::to_string(transfer_count));
    }

    for (size_t i = 0; i < transfers.size(); ++i) {
        auto& tr = transfers[i];
        const std::string idx = std::to_string(i);
        tr.inject_cycle = to_u64(kv, "transfer_" + idx + "_inject_cycle");
        tr.inject_time_ns = to_double(kv, "transfer_" + idx + "_inject_time_ns");
        tr.popnet_delay_cycles = to_double(kv, "transfer_" + idx + "_delay_cycles");
        tr.popnet_delay_ns = to_double(kv, "transfer_" + idx + "_delay_ns");
        tr.transfer_ns = to_u64(kv, "transfer_" + idx + "_transfer_ns");
        if (tr.transfer_ns == 0 || tr.popnet_delay_cycles == 0.0
            || tr.inject_time_ns < tr.initial_producer_finish_ns) {
            throw std::runtime_error("invalid PopNet timing for "
                + tr.from_stage + " -> " + tr.to_stage);
        }
    }

    return std::chrono::duration<double>(Clock::now() - wall_start).count();
}

} // namespace ctp
