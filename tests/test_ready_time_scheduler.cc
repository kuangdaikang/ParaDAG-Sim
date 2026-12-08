#include <cstdint>
#include <iostream>

#include "benchmark_loader.h"
#include "dag_scheduler.h"
#include "parallel_stage_simulator.h"

int main() {
    using namespace ctp;

    // A is declared first on chiplet 0 but waits for P; B is independent on
    // the same chiplet and ready at t=0. Ready-time scheduling must run B
    // first. Declaration-order occupancy would run A first and delay B.
    BenchmarkCase bench;
    bench.name = "ready_time_counterexample";
    bench.chiplets = {{0, "native", "c0"}, {1, "native", "c1"}};

    StageDefinition A, B, P;
    A.id = "A"; A.index = 0; A.chiplet = 0; A.depends_on = {"P"};
    B.id = "B"; B.index = 1; B.chiplet = 0;
    P.id = "P"; P.index = 2; P.chiplet = 1;
    bench.stages = {A, B, P};

    StageSimResult ra, rb, rp;
    ra.stage_id = "A"; ra.stage_index = 0; ra.chiplet_id = 0; ra.duration_ns = 10;
    rb.stage_id = "B"; rb.stage_index = 1; rb.chiplet_id = 0; rb.duration_ns = 10;
    rp.stage_id = "P"; rp.stage_index = 2; rp.chiplet_id = 1; rp.duration_ns = 100;

    auto out = DAGScheduler::schedule(bench, {ra, rb, rp}, {});

    uint64_t a_start = 0, b_start = 0, a_end = 0, b_end = 0, p_end = 0;
    for (const auto& tl : out.timeline) {
        if (tl.stage_id == "A") { a_start = tl.sim_start_ns; a_end = tl.sim_end_ns; }
        if (tl.stage_id == "B") { b_start = tl.sim_start_ns; b_end = tl.sim_end_ns; }
        if (tl.stage_id == "P") { p_end = tl.sim_end_ns; }
    }

    const bool ok = (b_start == 0 && b_end == 10 && a_start == 100 && a_end == 110
                     && p_end == 100 && out.parallel_total_ns == 110);
    if (!ok) {
        std::cerr << "FAIL A=[" << a_start << "," << a_end
                  << "] B=[" << b_start << "," << b_end
                  << "] P_end=" << p_end
                  << " T=" << out.parallel_total_ns << "\n";
        return 1;
    }
    std::cout << "PASS ready-time: B=[0,10], A=[100,110], T=110\n";
    return 0;
}
