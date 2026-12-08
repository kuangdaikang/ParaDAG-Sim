#include "power_model.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace ctp {

namespace {

double clamp01(double v)
{
    return std::clamp(v, 0.0, 1.0);
}

double to_nj(double power_mw, uint64_t duration_ns)
{
    const double dur_s = static_cast<double>(duration_ns) * 1e-9;
    return power_mw * dur_s * 1e6;
}

uint32_t manhattan_hops(const BenchmarkCase& bench, uint32_t from_chiplet, uint32_t to_chiplet)
{
    const auto from_it = bench.interconnect.chiplet_nodes.find(from_chiplet);
    const auto to_it = bench.interconnect.chiplet_nodes.find(to_chiplet);
    if (from_it == bench.interconnect.chiplet_nodes.end() ||
        to_it == bench.interconnect.chiplet_nodes.end()) {
        return 1;
    }
    const auto& from = from_it->second;
    const auto& to = to_it->second;
    if (from.empty() || to.empty() || from.size() != to.size()) {
        return 1;
    }

    long hops = 0;
    for (size_t i = 0; i < from.size(); ++i) {
        hops += std::llabs(from[i] - to[i]);
    }
    return static_cast<uint32_t>(std::max<long>(1, hops));
}

} // namespace

StagePowerBreakdown PowerModel::evaluate_stage(
    const BenchmarkCase& bench, const StageSimResult& stage_result)
{
    StagePowerBreakdown out;
    out.stage_id = stage_result.stage_id;
    out.chiplet_id = stage_result.chiplet_id;
    out.chiplet_type = stage_result.chiplet_type;
    out.duration_ns = stage_result.duration_ns;

    if (stage_result.has_cached_power) {
        out.dynamic_compute_mw = stage_result.dynamic_compute_mw;
        out.dynamic_mem_mw = stage_result.dynamic_mem_mw;
        out.dynamic_ctrl_mw = stage_result.dynamic_ctrl_mw;
        out.dynamic_total_mw = stage_result.dynamic_total_mw;
        out.dynamic_energy_nj = stage_result.dynamic_energy_nj;
        return out;
    }

    if (stage_result.chiplet_type == "cpu") {
        const auto& cfg = bench.power_model.cpu;
        const double ipc_norm = clamp01(
            stage_result.ipc
            / std::max(1e-9,
                       static_cast<double>(cfg.num_cores) * cfg.retire_width));
        const double mem_norm = clamp01(stage_result.mem_bw_gbps / std::max(1e-9, cfg.mem_bw_peak_gbps));
        const double miss_norm = clamp01(stage_result.cache_miss_rate);
        // Front-end / control pressure: gem5 bridge uses committed branch
        // misprediction rate (branchPred counters), else CPI fallback — see
        // ``src/bridge_scripts/gem5_runtime_bridge.py``.
        const double ctrl_norm = clamp01(stage_result.cpu_ctrl_spec_norm);

        out.dynamic_compute_mw = cfg.coeff_compute_mw * ipc_norm;
        out.dynamic_mem_mw = cfg.coeff_mem_mw * mem_norm + cfg.coeff_miss_mw * miss_norm;
        out.dynamic_ctrl_mw = cfg.coeff_ctrl_mw * ctrl_norm;
    } else if (stage_result.chiplet_type == "gpu") {
        const auto& cfg = bench.power_model.gpu;
        const double compute_norm = clamp01(stage_result.compute_util);
        const double dram_norm = clamp01(stage_result.dram_bw_gbps
            / std::max(1e-9, cfg.dram_bw_peak_gbps));
        const double miss_norm = clamp01(stage_result.cache_miss_rate);
        // Launch control: ρ = N / (N + C) with N = kernel launches, C = simulated
        // GPU cycles (trace-native). When C ≫ N, ρ ≈ N/C (kernels/cycle); no peak
        // launch-rate constant. Symmetric in spirit to cpu ctrl ∝ cpi/(cpi+1).
        double launch_ctrl_norm = 0.0;
        if (stage_result.gpu_sim_cycles > 0) {
            const double N = static_cast<double>(stage_result.kernel_count);
            const double C = static_cast<double>(stage_result.gpu_sim_cycles);
            launch_ctrl_norm = clamp01(N / (N + C));
        }

        out.dynamic_compute_mw = cfg.coeff_compute_mw * compute_norm;
        out.dynamic_mem_mw = cfg.coeff_dram_mw * dram_norm + cfg.coeff_miss_mw * miss_norm;
        out.dynamic_ctrl_mw = cfg.coeff_launch_mw * launch_ctrl_norm;
    } else if (stage_result.chiplet_type == "dnn") {
        const auto& cfg = bench.power_model.dnn;
        const double compute_norm = clamp01(stage_result.compute_util);
        const double sram_norm = clamp01(stage_result.mem_bw_gbps
            / std::max(1e-9, cfg.sram_bw_peak_gbps));
        const double dram_norm = clamp01(stage_result.dram_bw_gbps
            / std::max(1e-9, cfg.dram_bw_peak_gbps));

        out.dynamic_compute_mw = cfg.coeff_compute_mw * compute_norm;
        out.dynamic_mem_mw = cfg.coeff_sram_mw * sram_norm + cfg.coeff_dram_mw * dram_norm;
        out.dynamic_ctrl_mw = 0.0;
    } else {
        const auto& cfg = bench.power_model.generic;
        out.dynamic_compute_mw = cfg.coeff_util_mw * clamp01(stage_result.util);
    }

    // Per-stage dynamic power is the modeled stage-local activity. Explicit
    // inter-chiplet transfer energy is added separately by the DAG scheduler.
    out.dynamic_total_mw =
        out.dynamic_compute_mw + out.dynamic_mem_mw + out.dynamic_ctrl_mw;
    out.dynamic_energy_nj = to_nj(out.dynamic_total_mw, out.duration_ns);
    return out;
}

double PowerModel::interconnect_energy_nj(
    const BenchmarkCase& bench, const TransferSimResult& transfer)
{
    const auto& ic = bench.power_model.interconnect;
    const uint32_t hops = manhattan_hops(bench, transfer.from_chiplet, transfer.to_chiplet);
    const double hop_factor = 1.0 + static_cast<double>(std::max<uint32_t>(1, hops) - 1U)
        * ic.hop_energy_scale;
    const double bit_energy_nj = static_cast<double>(transfer.bytes) * 8.0
        * ic.default_epb_pj * 1e-3;
    return bit_energy_nj * hop_factor + ic.txrx_overhead_nj;
}

} // namespace ctp
