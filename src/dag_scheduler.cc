#include "dag_scheduler.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ctp {

namespace {

std::unordered_map<std::string, const StageDefinition*> stage_map(
    const BenchmarkCase& bench)
{
    std::unordered_map<std::string, const StageDefinition*> out;
    out.reserve(bench.stages.size());
    for (const auto& s : bench.stages) out[s.id] = &s;
    return out;
}

bool stage_is_role(const StageDefinition* stage, const char* role)
{
    return stage != nullptr && stage->stage_role == role;
}

int stage_frame_index(const std::string& stage_id)
{
    const auto pos = stage_id.rfind("_f");
    if (pos == std::string::npos) return 0;
    try {
        return std::stoi(stage_id.substr(pos + 2));
    } catch (...) {
        return 0;
    }
}

uint64_t compute_pipeline_period_ns(
    const BenchmarkCase& bench,
    const std::vector<StageTimeline>& timeline)
{
    const auto stages = stage_map(bench);
    std::vector<uint64_t> rx_starts;
    rx_starts.reserve(timeline.size());
    for (const auto& tl : timeline) {
        auto it = stages.find(tl.stage_id);
        if (it == stages.end()) continue;
        if (it->second->chiplet != 0) continue;
        if (!stage_is_role(it->second, "rx")) continue;
        rx_starts.push_back(tl.sim_start_ns);
    }
    std::sort(rx_starts.begin(), rx_starts.end());
    if (rx_starts.size() >= 2) {
        return rx_starts.back() - rx_starts[rx_starts.size() - 2];
    }
    return 0;
}

} // namespace

DAGScheduleResult DAGScheduler::schedule(
    const BenchmarkCase& bench,
    const std::vector<StageSimResult>& sim_results,
    const std::vector<TransferSimResult>& transfers,
    double popnet_wall_s)
{
    validate_benchmark_case(bench);
    DAGScheduleResult out;
    const auto& stages = bench.stages;
    const size_t n = stages.size();

    std::unordered_map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < n; ++i) {
        id_to_idx[stages[i].id] = i;
    }

    std::unordered_map<std::string, const StageSimResult*> result_map;
    for (const auto& r : sim_results) {
        if (id_to_idx.count(r.stage_id) == 0) {
            throw std::runtime_error("result for unknown stage: " + r.stage_id);
        }
        if (!result_map.emplace(r.stage_id, &r).second) {
            throw std::runtime_error("duplicate result for stage: " + r.stage_id);
        }
    }
    for (const auto& stage : stages) {
        if (result_map.count(stage.id) == 0) {
            throw std::runtime_error("missing result for stage: " + stage.id);
        }
    }
    if (n == 0) return out;

    // Build transfer lookup: key = "from_stage->to_stage"
    auto edge_key = [](const std::string& from, const std::string& to) {
        return from + "->" + to;
    };
    std::unordered_map<std::string, uint64_t> transfer_map;
    for (const auto& tr : transfers) {
        transfer_map[edge_key(tr.from_stage, tr.to_stage)] = tr.transfer_ns;
    }

    // Sequential total: sum of all stage durations + all transfer durations
    for (const auto& r : sim_results) {
        out.sequential_total_ns += r.duration_ns;
    }
    for (const auto& tr : transfers) {
        out.sequential_total_ns += tr.transfer_ns;
    }

    // Build DAG adjacency
    std::vector<std::vector<size_t>> predecessors(n);
    std::vector<std::vector<size_t>> successors(n);
    std::vector<uint32_t> in_degree(n, 0);
    for (size_t i = 0; i < n; ++i) {
        for (const auto& dep_id : stages[i].depends_on) {
            const size_t pred = id_to_idx.at(dep_id);
            predecessors[i].push_back(pred);
            successors[pred].push_back(i);
            ++in_degree[i];
        }
    }

    std::vector<uint32_t> unscheduled_preds = in_degree;

    // Per-stage duration
    std::vector<uint64_t> duration(n, 0);
    for (size_t i = 0; i < n; ++i) {
        duration[i] = result_map.at(stages[i].id)->duration_ns;
    }

    // Forward pass: event-driven list scheduling.
    // A stage becomes ready when all its predecessors have been scheduled and
    // their transfers have landed; it then starts as soon as its chiplet is
    // free. Among ready stages the earliest start wins, and stages that would
    // start at the same instant are ordered by their declaration index, so a
    // stage that is not ready yet never blocks its chiplet.
    // Record binding predecessors for resource-aware critical-path backtrack.
    std::map<uint32_t, uint64_t> chiplet_available;
    std::map<uint32_t, size_t> chiplet_last_stage;
    std::vector<uint64_t> sim_start(n, 0);
    std::vector<uint64_t> sim_end(n, 0);
    std::vector<uint64_t> dag_earliest(n, 0);
    std::vector<uint64_t> chiplet_ready_at_start(n, 0);
    std::vector<ssize_t> chiplet_pred(n, -1);
    std::vector<std::vector<TimingEdge>> timing_parents(n);
    std::vector<bool> scheduled(n, false);

    const auto edge_cost = [&](size_t from, size_t to) {
        if (stages[from].chiplet == stages[to].chiplet) return uint64_t{0};
        const auto found = transfer_map.find(edge_key(stages[from].id, stages[to].id));
        return found == transfer_map.end() ? uint64_t{0} : found->second;
    };

    // Data-readiness of one stage under the transfers already scheduled.
    const auto dag_ready = [&](size_t idx) {
        uint64_t earliest = 0;
        for (size_t pred : predecessors[idx]) {
            earliest = std::max(earliest, sim_end[pred] + edge_cost(pred, idx));
        }
        return earliest;
    };

    for (size_t step = 0; step < n; ++step) {
        size_t pick = n;
        uint64_t pick_start = 0;
        for (size_t idx = 0; idx < n; ++idx) {
            if (scheduled[idx] || unscheduled_preds[idx] != 0) continue;
            const uint64_t start = std::max(dag_ready(idx),
                                            chiplet_available[stages[idx].chiplet]);
            if (pick == n || start < pick_start
                || (start == pick_start && stages[idx].index < stages[pick].index)) {
                pick = idx;
                pick_start = start;
            }
        }
        const uint64_t earliest = dag_ready(pick);
        dag_earliest[pick] = earliest;

        const uint32_t chiplet_id = stages[pick].chiplet;
        const uint64_t chiplet_ready = chiplet_available[chiplet_id];
        chiplet_ready_at_start[pick] = chiplet_ready;
        auto lit = chiplet_last_stage.find(chiplet_id);
        if (lit != chiplet_last_stage.end()) {
            chiplet_pred[pick] = static_cast<ssize_t>(lit->second);
        }

        sim_start[pick] = std::max(earliest, chiplet_ready);
        sim_end[pick] = sim_start[pick] + duration[pick];
        chiplet_available[chiplet_id] = sim_end[pick];
        chiplet_last_stage[chiplet_id] = pick;
        scheduled[pick] = true;
        for (size_t succ : successors[pick]) {
            if (unscheduled_preds[succ] > 0) --unscheduled_preds[succ];
        }
    }

    out.parallel_total_ns = *std::max_element(sim_end.begin(), sim_end.end());

    if (out.parallel_total_ns > 0) {
        out.parallel_speedup = static_cast<double>(out.sequential_total_ns)
            / static_cast<double>(out.parallel_total_ns);
    }

    // A binding edge is an actual constraint equal to its consumer's start.
    // Keep all tied constraints, then choose one deterministic path separately.
    std::vector<bool> has_timing_successor(n, false);
    for (size_t i = 0; i < n; ++i) {
        for (size_t pred : predecessors[i]) {
            const uint64_t transfer_ns = edge_cost(pred, i);
            if (sim_end[pred] + transfer_ns == sim_start[i]) {
                timing_parents[i].push_back(
                    {stages[pred].id, stages[i].id, "dependency", transfer_ns});
            }
        }
        if (chiplet_pred[i] >= 0 && chiplet_ready_at_start[i] == sim_start[i]) {
            const size_t pred = static_cast<size_t>(chiplet_pred[i]);
            timing_parents[i].push_back({stages[pred].id, stages[i].id, "resource", 0});
        }
        std::sort(timing_parents[i].begin(), timing_parents[i].end(),
                  [&](const TimingEdge& a, const TimingEdge& b) {
                      const size_t ai = id_to_idx.at(a.from_stage);
                      const size_t bi = id_to_idx.at(b.from_stage);
                      if (stages[ai].index != stages[bi].index)
                          return stages[ai].index < stages[bi].index;
                      if (a.kind != b.kind) return a.kind < b.kind; // dependency first
                      return ai < bi;
                  });
        for (const auto& edge : timing_parents[i]) {
            out.binding_edges.push_back(edge);
            has_timing_successor[id_to_idx.at(edge.from_stage)] = true;
        }
    }

    size_t sink = n;
    for (size_t i = 0; i < n; ++i) {
        if (sim_end[i] != out.parallel_total_ns || has_timing_successor[i]) continue;
        if (sink == n || stages[i].index < stages[sink].index) sink = i;
    }
    std::vector<bool> on_critical(n, false);
    for (size_t current = sink;;) {
        on_critical[current] = true;
        out.critical_path.push_back(stages[current].id);
        if (timing_parents[current].empty()) break;
        const auto& parent = timing_parents[current].front();
        out.critical_edges.push_back(parent);
        out.critical_path_transfer_ns += parent.transfer_ns;
        current = id_to_idx.at(parent.from_stage);
    }
    std::reverse(out.critical_path.begin(), out.critical_path.end());
    std::reverse(out.critical_edges.begin(), out.critical_edges.end());

    // Build stage timeline
    out.timeline.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& tl = out.timeline[i];
        tl.stage_id = stages[i].id;
        tl.stage_index = stages[i].index;
        tl.chiplet_id = stages[i].chiplet;
        tl.sim_start_ns = sim_start[i];
        tl.sim_end_ns = sim_end[i];
        tl.duration_ns = duration[i];
        tl.dag_ready_ns = dag_earliest[i];
        tl.chiplet_ready_ns = chiplet_ready_at_start[i];
        tl.resource_wait_ns = sim_start[i] - dag_earliest[i];
        tl.timing_parents = timing_parents[i];
        if (!timing_parents[i].empty()) {
            tl.timing_parent = timing_parents[i].front().from_stage;
            tl.timing_parent_kind = timing_parents[i].front().kind;
        }
        tl.on_critical_path = on_critical[i];
    }

    std::stable_sort(out.timeline.begin(), out.timeline.end(),
              [](const StageTimeline& a, const StageTimeline& b) {
                  if (a.sim_start_ns != b.sim_start_ns) return a.sim_start_ns < b.sim_start_ns;
                  return a.stage_index < b.stage_index;
              });

    const auto stages_by_id = stage_map(bench);
    out.pipeline_period_ns = compute_pipeline_period_ns(bench, out.timeline);
    if (out.pipeline_period_ns == 0 && out.parallel_total_ns > 0) {
        int max_frame = 0;
        for (const auto& s : bench.stages) {
            max_frame = std::max(max_frame, stage_frame_index(s.id));
        }
        const int denom = std::max(1, max_frame);
        out.pipeline_period_ns = out.parallel_total_ns / static_cast<uint64_t>(denom);
    }

    // Build edge timeline
    for (const auto& tr : transfers) {
        EdgeTimeline e;
        e.from_stage = tr.from_stage;
        e.to_stage = tr.to_stage;
        e.transfer_ns = tr.transfer_ns;
        out.edges.push_back(e);
    }

    // Wall-clock speedup: compare dependency-ordered backend wall composition
    // (sync / LEGOSim-style stage invocation) against fully parallel stage backends.
    // Interconnect (PopNet) wall time is included in the parallel-side denominator.
    std::vector<double> wall_duration(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        auto it = result_map.find(stages[i].id);
        if (it != result_map.end()) {
            wall_duration[i] = std::max(
                0.0, it->second->wall_time_end_s - it->second->wall_time_start_s);
        }
    }

    // Dependency-only order: the wall composition below ignores chiplet
    // resources, so a plain topological order is enough.
    std::vector<size_t> topo_order;
    topo_order.reserve(n);
    {
        std::vector<uint32_t> pending = in_degree;
        std::queue<size_t> topo_queue;
        for (size_t i = 0; i < n; ++i) {
            if (pending[i] == 0) topo_queue.push(i);
        }
        while (!topo_queue.empty()) {
            const size_t cur = topo_queue.front();
            topo_queue.pop();
            topo_order.push_back(cur);
            for (size_t succ : successors[cur]) {
                if (--pending[succ] == 0) topo_queue.push(succ);
            }
        }
    }

    std::vector<double> wall_sched_start(n, 0.0);
    std::vector<double> wall_sched_end(n, 0.0);
    for (size_t idx : topo_order) {
        double earliest = 0.0;
        for (size_t pred : predecessors[idx]) {
            earliest = std::max(earliest, wall_sched_end[pred]);
        }
        wall_sched_start[idx] = earliest;
        wall_sched_end[idx] = earliest + wall_duration[idx];
    }

    out.sim_wall_critical_path_s = 0.0;
    for (double end_s : wall_sched_end) {
        out.sim_wall_critical_path_s = std::max(out.sim_wall_critical_path_s, end_s);
    }

    std::vector<double> wall_latest_start(n, out.sim_wall_critical_path_s);
    for (auto rit = topo_order.rbegin(); rit != topo_order.rend(); ++rit) {
        size_t idx = *rit;
        if (successors[idx].empty()) {
            wall_latest_start[idx] = out.sim_wall_critical_path_s - wall_duration[idx];
        } else {
            double ls = out.sim_wall_critical_path_s;
            for (size_t succ : successors[idx]) {
                ls = std::min(ls, wall_latest_start[succ]);
            }
            wall_latest_start[idx] = ls - wall_duration[idx];
        }
    }

    constexpr double kWallSlackEps = 1e-9;
    std::unordered_map<std::string, size_t> stage_idx_by_id;
    stage_idx_by_id.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        stage_idx_by_id[stages[i].id] = i;
    }
    for (auto& tl : out.timeline) {
        auto idx_it = stage_idx_by_id.find(tl.stage_id);
        if (idx_it == stage_idx_by_id.end()) continue;
        const size_t idx = idx_it->second;
        tl.wall_sched_start_s = wall_sched_start[idx];
        tl.wall_sched_end_s = wall_sched_end[idx];
        tl.on_wall_critical_path =
            std::abs(wall_sched_start[idx] - wall_latest_start[idx]) <= kWallSlackEps;
    }

    double wall_min_start = 1e18;
    double wall_max_end = 0.0;
    for (const auto& r : sim_results) {
        wall_min_start = std::min(wall_min_start, r.wall_time_start_s);
        wall_max_end = std::max(wall_max_end, r.wall_time_end_s);
    }
    out.sim_wall_stages_parallel_s = wall_max_end - wall_min_start;
    out.sim_wall_popnet_s = std::max(0.0, popnet_wall_s);
    out.sim_wall_parallel_s = out.sim_wall_stages_parallel_s + out.sim_wall_popnet_s;
    if (out.sim_wall_parallel_s > 0.0) {
        out.sim_wall_speedup =
            out.sim_wall_critical_path_s / out.sim_wall_parallel_s;
    }

    // Per-chiplet rollup metrics
    struct Accum {
        double stage_energy_nj = 0.0;
        double interconnect_energy_nj = 0.0;
        uint64_t busy_time_ns = 0;
    };
    std::map<uint32_t, Accum> accum;

    std::unordered_map<std::string, StageTimeline> timeline_by_stage;
    timeline_by_stage.reserve(out.timeline.size());
    for (const auto& tl : out.timeline) timeline_by_stage[tl.stage_id] = tl;

    for (const auto& r : sim_results) {
        auto b = PowerModel::evaluate_stage(bench, r);
        auto tit = timeline_by_stage.find(r.stage_id);
        if (tit != timeline_by_stage.end()) {
            b.sim_start_ns = tit->second.sim_start_ns;
            b.sim_end_ns = tit->second.sim_end_ns;
        }
        out.stage_power.push_back(b);

        auto& a = accum[r.chiplet_id];
        a.stage_energy_nj += b.dynamic_energy_nj;
        a.busy_time_ns += r.duration_ns;
    }

    for (const auto& tr : transfers) {
        const double half = tr.interconnect_energy_nj * 0.5;
        accum[tr.from_chiplet].interconnect_energy_nj += half;
        accum[tr.to_chiplet].interconnect_energy_nj += half;
        out.system_interconnect_energy_nj += tr.interconnect_energy_nj;
    }

    struct Event {
        uint64_t t_ns = 0;
        uint32_t chiplet_id = 0;
        double delta_dynamic_mw = 0.0;
    };

    std::vector<Event> events;
    events.reserve(out.stage_power.size() * 2);
    std::unordered_map<uint32_t, double> current_power_mw;
    std::unordered_map<uint32_t, double> peak_power_mw;
    std::unordered_map<uint32_t, double> energy_nj;

    for (const auto& c : bench.chiplets) {
        current_power_mw[c.id] = 0.0;
        peak_power_mw[c.id] = 0.0;
        energy_nj[c.id] = 0.0;
    }

    for (const auto& b : out.stage_power) {
        const double dynamic_mw = std::max(0.0, b.dynamic_total_mw);
        events.push_back({b.sim_start_ns, b.chiplet_id, dynamic_mw});
        events.push_back({b.sim_end_ns, b.chiplet_id, -dynamic_mw});
    }
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        if (a.t_ns != b.t_ns) return a.t_ns < b.t_ns;
        return a.delta_dynamic_mw < b.delta_dynamic_mw;
    });

    uint64_t prev_t = 0;
    double system_current_mw = 0.0;
    for (const auto& c : bench.chiplets) system_current_mw += current_power_mw[c.id];
    out.system_peak_power_mw = system_current_mw;

    size_t i = 0;
    while (i < events.size()) {
        const uint64_t t = events[i].t_ns;
        if (t > prev_t) {
            const double dur_s = static_cast<double>(t - prev_t) * 1e-9;
            for (const auto& c : bench.chiplets) {
                energy_nj[c.id] += current_power_mw[c.id] * dur_s * 1e6;
                peak_power_mw[c.id] = std::max(peak_power_mw[c.id], current_power_mw[c.id]);
            }
            out.system_stage_energy_nj += system_current_mw * dur_s * 1e6;
            out.system_peak_power_mw = std::max(out.system_peak_power_mw, system_current_mw);
            prev_t = t;
        }

        while (i < events.size() && events[i].t_ns == t) {
            auto& p = current_power_mw[events[i].chiplet_id];
            p += events[i].delta_dynamic_mw;
            p = std::max(0.0, p);
            ++i;
        }

        system_current_mw = 0.0;
        for (const auto& c : bench.chiplets) {
            system_current_mw += current_power_mw[c.id];
            peak_power_mw[c.id] = std::max(peak_power_mw[c.id], current_power_mw[c.id]);
        }
        out.system_peak_power_mw = std::max(out.system_peak_power_mw, system_current_mw);
    }

    if (out.parallel_total_ns > prev_t) {
        const double dur_s = static_cast<double>(out.parallel_total_ns - prev_t) * 1e-9;
        for (const auto& c : bench.chiplets) {
            energy_nj[c.id] += current_power_mw[c.id] * dur_s * 1e6;
            peak_power_mw[c.id] = std::max(peak_power_mw[c.id], current_power_mw[c.id]);
        }
        out.system_stage_energy_nj += system_current_mw * dur_s * 1e6;
        out.system_peak_power_mw = std::max(out.system_peak_power_mw, system_current_mw);
    }

    const double total_s = static_cast<double>(out.parallel_total_ns) * 1e-9;
    out.system_energy_nj = out.system_stage_energy_nj + out.system_interconnect_energy_nj;
    if (total_s > 0.0) {
        out.system_avg_power_mw = out.system_energy_nj / (total_s * 1e6);
    }

    for (const auto& c : bench.chiplets) {
        ChipletMetrics cm;
        cm.chiplet_id = c.id;
        cm.name = c.name;
        cm.type = c.type;

        auto it = accum.find(c.id);
        if (it != accum.end()) {
            cm.busy_time_ns = it->second.busy_time_ns;
            if (out.parallel_total_ns > 0) {
                cm.utilization = static_cast<double>(cm.busy_time_ns)
                    / static_cast<double>(out.parallel_total_ns);
            }
            cm.stage_energy_nj = energy_nj[c.id];
            cm.interconnect_energy_nj = it->second.interconnect_energy_nj;
            cm.energy_nj = cm.stage_energy_nj + cm.interconnect_energy_nj;
            cm.peak_power_mw = peak_power_mw[c.id];
            if (total_s > 0.0) {
                cm.avg_power_mw = cm.energy_nj / (total_s * 1e6);
            }
        }
        out.chiplet_metrics.push_back(cm);
    }

    return out;
}

} // namespace ctp
