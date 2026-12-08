#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark_loader.h"
#include "dag_scheduler.h"

namespace {

using namespace ctp;

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Operation>
void expect_failure(Operation operation, const std::string& diagnostic)
{
    try {
        operation();
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()).find(diagnostic) != std::string::npos,
                "wrong diagnostic: " + std::string(error.what()));
        return;
    }
    throw std::runtime_error("expected failure: " + diagnostic);
}

StageDefinition stage(const std::string& id, uint32_t index, uint32_t chiplet,
                      std::vector<std::string> dependencies = {})
{
    StageDefinition out;
    out.id = id;
    out.index = index;
    out.chiplet = chiplet;
    out.depends_on = std::move(dependencies);
    return out;
}

BenchmarkCase benchmark(std::vector<StageDefinition> stages)
{
    BenchmarkCase out;
    out.name = "dag_contracts";
    out.chiplets = {{0, "native", "c0"}, {1, "native", "c1"},
                    {2, "native", "c2"}, {3, "native", "c3"}};
    out.stages = std::move(stages);
    return out;
}

std::vector<StageSimResult> results(const BenchmarkCase& bench,
                                    const std::vector<uint64_t>& durations)
{
    std::vector<StageSimResult> out;
    for (size_t i = 0; i < bench.stages.size(); ++i) {
        StageSimResult result;
        result.stage_id = bench.stages[i].id;
        result.stage_index = bench.stages[i].index;
        result.chiplet_id = bench.stages[i].chiplet;
        result.chiplet_type = "native";
        result.duration_ns = durations.at(i);
        out.push_back(result);
    }
    return out;
}

TransferSimResult transfer(const std::string& from, const std::string& to,
                           uint64_t duration)
{
    TransferSimResult out;
    out.from_stage = from;
    out.to_stage = to;
    out.transfer_ns = duration;
    return out;
}

const StageTimeline& timeline(const DAGScheduleResult& out, const std::string& id)
{
    const auto found = std::find_if(out.timeline.begin(), out.timeline.end(),
        [&](const StageTimeline& entry) { return entry.stage_id == id; });
    require(found != out.timeline.end(), "missing timeline: " + id);
    return *found;
}

void test_dependency_edges()
{
    const auto bench = benchmark({stage("A", 0, 0), stage("B", 1, 1, {"A"}),
                                  stage("C", 2, 2, {"A", "B"})});
    const auto out = DAGScheduler::schedule(bench, results(bench, {10, 20, 10}),
        {transfer("A", "B", 5), transfer("A", "C", 2), transfer("B", "C", 3)});
    require(out.parallel_total_ns == 48, "dependency makespan");
    require(out.critical_path == std::vector<std::string>({"A", "B", "C"}),
            "dependency path order");
    require(out.critical_edges.size() == 2 && out.critical_path_transfer_ns == 8,
            "nonbinding A->C must not inflate path communication");
    require(out.binding_edges.size() == 2 && timeline(out, "C").timing_parent == "B",
            "only actual constraints may bind");
}

void test_resource_edges()
{
    const auto bench = benchmark({stage("A", 0, 0), stage("B", 1, 0),
                                  stage("C", 2, 1, {"B"})});
    const auto out = DAGScheduler::schedule(bench, results(bench, {20, 10, 5}),
                                          {transfer("B", "C", 2)});
    const auto b = timeline(out, "B");
    require(b.dag_ready_ns == 0 && b.chiplet_ready_ns == 20 && b.resource_wait_ns == 20,
            "resource wait must exclude DAG wait");
    require(b.timing_parent == "A" && b.timing_parent_kind == "resource",
            "serialize independent work on one chiplet");
    require(out.critical_edges.size() == 2 && out.critical_edges[0].kind == "resource"
                && out.critical_edges[0].transfer_ns == 0
                && out.critical_path_transfer_ns == 2 && out.parallel_total_ns == 37,
            "resource edge contributes no communication");
    require(out.chiplet_metrics[0].busy_time_ns == 30
                && std::abs(out.chiplet_metrics[0].utilization - 30.0 / 37.0) < 1e-12,
            "chiplet utilization is scheduled busy time / makespan");
}

void test_ties_and_zero_duration()
{
    const auto bench = benchmark({stage("A", 5, 0), stage("B", 2, 1),
                                  stage("C", 7, 2, {"A", "B"}), stage("D", 3, 3)});
    const auto transfers = std::vector<TransferSimResult>{transfer("A", "C", 3),
                                                          transfer("B", "C", 3)};
    auto out = DAGScheduler::schedule(bench, results(bench, {10, 10, 5, 0}), transfers);
    require(timeline(out, "C").timing_parents.size() == 2
                && timeline(out, "C").timing_parent == "B"
                && out.critical_path == std::vector<std::string>({"B", "C"}),
            "all tied parents retained, lowest index selects one path");
    out = DAGScheduler::schedule(bench, results(bench, {10, 10, 5, 18}), transfers);
    require(out.critical_path == std::vector<std::string>({"D"}),
            "tied terminal stage selected by index");

    const auto zero = benchmark({stage("A", 0, 0), stage("B", 1, 1, {"A"}),
                                 stage("C", 2, 1, {"B"}), stage("D", 3, 2)});
    out = DAGScheduler::schedule(zero, results(zero, {0, 0, 0, 0}), {});
    require(out.critical_path == std::vector<std::string>({"A", "B", "C"})
                && out.critical_edges.size() == 2
                && out.critical_edges[1].kind == "dependency",
            "zero-duration predecessors and serialization must not break the path");
}

void test_invalid_graphs_and_results()
{
    const auto valid = benchmark({stage("A", 0, 0), stage("B", 1, 1, {"A"})});
    auto invalid = valid;
    invalid.stages[1].id = "A";
    expect_failure([&] { DAGScheduler::schedule(invalid, {}, {}); }, "duplicate stage id");
    invalid = valid;
    invalid.stages[0].chiplet = 99;
    expect_failure([&] { validate_benchmark_case(invalid); }, "unknown chiplet");
    invalid = valid;
    invalid.stages[1].depends_on = {"missing"};
    expect_failure([&] { validate_benchmark_case(invalid); }, "unknown dependency");
    invalid = valid;
    invalid.stages[0].depends_on = {"B"};
    expect_failure([&] { DAGScheduler::schedule(invalid, {}, {}); }, "dependency cycle");
    auto simulated = results(valid, {10, 20});
    simulated.pop_back();
    expect_failure([&] { DAGScheduler::schedule(valid, simulated, {}); }, "missing result");
    simulated = results(valid, {10, 20});
    simulated.push_back(simulated[0]);
    expect_failure([&] { DAGScheduler::schedule(valid, simulated, {}); }, "duplicate result");
    simulated.back().stage_id = "missing";
    expect_failure([&] { DAGScheduler::schedule(valid, simulated, {}); }, "result for unknown stage");
}

void test_loader_validation()
{
    const auto directory = std::filesystem::temp_directory_path() / "paradag_dag_contract_test";
    std::filesystem::create_directories(directory);
    const auto load = [&](const std::string& stages, const std::string& diagnostic) {
        std::ofstream config(directory / "config.yaml");
        config << "name: invalid\nchiplets:\n  - {id: 0, type: native, name: c0}\nstages:\n"
               << stages;
        config.close();
        expect_failure([&] { load_benchmark_case(directory.string()); }, diagnostic);
    };
    try {
        load("  - id: A\n    chiplet: 0\n  - id: A\n    chiplet: 0\n", "duplicate stage id");
        load("  - id: A\n    chiplet: 99\n", "unknown chiplet");
        load("  - id: A\n    chiplet: 0\n    depends_on: [missing]\n", "unknown dependency");
        load("  - id: A\n    chiplet: 0\n    depends_on: [B]\n"
             "  - id: B\n    chiplet: 0\n    depends_on: [A]\n", "dependency cycle");
        load("  - id:\n    chiplet: 0\n", "stage id must not be empty");
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

} // namespace

int main()
{
    try {
        test_dependency_edges();
        test_resource_edges();
        test_ties_and_zero_duration();
        test_invalid_graphs_and_results();
        test_loader_validation();
        std::cout << "PASS DAG validation, binding edges, critical path, and utilization\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
