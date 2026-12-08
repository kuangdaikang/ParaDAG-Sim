#!/usr/bin/env python3
"""Generate Occamy dual-chiplet GCN validation benchmarks (webkb/cora/citeseer)."""

from __future__ import annotations

import json
import pathlib
import textwrap


ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMON = ROOT / "benchmark" / "occamy_gcn_common"
OCCAMY_NUM_CORES = 24
# Must match constexpr kRounds in benchmark/occamy_gcn_common/gcn_stage.cpp.
GCN_KERNEL_ROUNDS = 2

MAKEFILE_TEMPLATE = """\
BUILD = build
NUM_CORES := {num_cores}
SHARD_IDS := $(shell seq 0 $$(($(NUM_CORES)-1)))

CPU_CXX      := riscv64-linux-gnu-g++
CPU_SPMD_CXXFLAGS := -O2 -std=c++17 -static -no-pie -DGCN_SPMD=1
CPU_LDFLAGS  := -lm -static -static-libstdc++ -static-libgcc

GCN_SRC = ../occamy_gcn_common/gcn_stage.cpp
COMMON_FLAGS = -DGCN_FEATURE_DIM=144 -DGCN_GRAPH_SEED={graph_seed} -DGCN_SPMD_CORES=$(NUM_CORES)

DENSE_RECOMB_C0_SHARDS = $(addprefix $(BUILD)/dense_recomb_c0_cpu_t,$(SHARD_IDS))
DENSE_RECOMB_C1_SHARDS = $(addprefix $(BUILD)/dense_recomb_c1_cpu_t,$(SHARD_IDS))
SPARSE_AGG_C0_SHARDS   = $(addprefix $(BUILD)/sparse_agg_c0_cpu_t,$(SHARD_IDS))
SPARSE_AGG_C1_SHARDS   = $(addprefix $(BUILD)/sparse_agg_c1_cpu_t,$(SHARD_IDS))

CPU_TARGETS = \\
\t$(BUILD)/dense_recomb_c0_cpu \\
\t$(BUILD)/dense_recomb_c1_cpu \\
\t$(BUILD)/sparse_agg_c0_cpu \\
\t$(BUILD)/sparse_agg_c1_cpu \\
\t$(DENSE_RECOMB_C0_SHARDS) \\
\t$(DENSE_RECOMB_C1_SHARDS) \\
\t$(SPARSE_AGG_C0_SHARDS) \\
\t$(SPARSE_AGG_C1_SHARDS)

.PHONY: all cpu clean

all: cpu

cpu: $(CPU_TARGETS)

$(BUILD)/dense_recomb_c0_cpu_t%: $(GCN_SRC) | $(BUILD)
\t$(CPU_CXX) $(CPU_SPMD_CXXFLAGS) $(COMMON_FLAGS) -DGCN_SPMD_RANK=$(patsubst $(BUILD)/dense_recomb_c0_cpu_t%,%,$@) -DGCN_PHASE_DENSE=1 -DGCN_NODE_BEGIN=0 -DGCN_NODE_END={chiplet0_nodes} -DGCN_NUM_EDGES={num_edges} -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/dense_recomb_c1_cpu_t%: $(GCN_SRC) | $(BUILD)
\t$(CPU_CXX) $(CPU_SPMD_CXXFLAGS) $(COMMON_FLAGS) -DGCN_SPMD_RANK=$(patsubst $(BUILD)/dense_recomb_c1_cpu_t%,%,$@) -DGCN_PHASE_DENSE=1 -DGCN_NODE_BEGIN={chiplet0_nodes} -DGCN_NODE_END={num_nodes} -DGCN_NUM_EDGES={num_edges} -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/sparse_agg_c0_cpu_t%: $(GCN_SRC) | $(BUILD)
\t$(CPU_CXX) $(CPU_SPMD_CXXFLAGS) $(COMMON_FLAGS) -DGCN_SPMD_RANK=$(patsubst $(BUILD)/sparse_agg_c0_cpu_t%,%,$@) -DGCN_PHASE_DENSE=0 -DGCN_NODE_BEGIN=0 -DGCN_NODE_END={chiplet0_nodes} -DGCN_NUM_EDGES={num_edges} -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/sparse_agg_c1_cpu_t%: $(GCN_SRC) | $(BUILD)
\t$(CPU_CXX) $(CPU_SPMD_CXXFLAGS) $(COMMON_FLAGS) -DGCN_SPMD_RANK=$(patsubst $(BUILD)/sparse_agg_c1_cpu_t%,%,$@) -DGCN_PHASE_DENSE=0 -DGCN_NODE_BEGIN={chiplet0_nodes} -DGCN_NODE_END={num_nodes} -DGCN_NUM_EDGES={num_edges} -o $@ $< $(CPU_LDFLAGS)

$(BUILD)/dense_recomb_c0_cpu: $(BUILD)/dense_recomb_c0_cpu_t0
\tcp $< $@

$(BUILD)/dense_recomb_c1_cpu: $(BUILD)/dense_recomb_c1_cpu_t0
\tcp $< $@

$(BUILD)/sparse_agg_c0_cpu: $(BUILD)/sparse_agg_c0_cpu_t0
\tcp $< $@

$(BUILD)/sparse_agg_c1_cpu: $(BUILD)/sparse_agg_c1_cpu_t0
\tcp $< $@

$(BUILD):
\tmkdir -p $(BUILD)

clean:
\trm -f $(CPU_TARGETS)
"""

TOPOLOGY_GV = """\
// Occamy dual-chiplet D2D topology (PopNet local nodes 0 <-> 1).
graph occamy_dual_chiplet_d2d
{
    edge[weight=8000]
    node[pipeline_stage_delay=1]
    0--1
}
"""

CONFIG_TEMPLATE = """\
name: {benchmark_name}

interconnect:
  mode: popnet
  noc_freq_ghz: 1.0
  topology_file: topology/occamy_dual_chiplet_d2d.gv
  ary_number: 2
  cube_number: 1
  routing: graph
  flit_size_F: 32
  virtual_channels: 2
  buffer_size: 16
  outbuffer_size: 16
  link_length: 1000
  sim_length: 1000000
  chiplet_0: [0]
  chiplet_1: [1]

power_model:
  cpu:
    num_cores: {num_cores}
    cpu_clock: 1GHz
    cpu_type: occamy
    retire_width: 2.0
    mem_bw_peak_gbps: 409.0
    gem5_config: ../../backend/gem5/configs/example/riscv/occamy_start_se.py
    coeff_compute_mw: 12000.0
    coeff_mem_mw: 4500.0
    coeff_miss_mw: 1200.0
    coeff_ctrl_mw: 600.0
  generic:
    coeff_util_mw: 900.0
  interconnect:
    default_epb_pj: 1.0
    txrx_overhead_nj: 25.0
    hop_energy_scale: 0.1

chiplets:
  - {{id: 0, type: cpu, name: "occamy_compute_chiplet_0"}}
  - {{id: 1, type: cpu, name: "occamy_compute_chiplet_1"}}

stages:
  - id: dense_recomb_c0
    index: 1
    chiplet: 0
    src: ../occamy_gcn_common/gcn_stage.cpp
    transfer_bytes: {halo_bytes}
    depends_on: []
  - id: dense_recomb_c1
    index: 2
    chiplet: 1
    src: ../occamy_gcn_common/gcn_stage.cpp
    transfer_bytes: {halo_bytes}
    depends_on: []
  - id: sparse_agg_c0
    index: 3
    chiplet: 0
    src: ../occamy_gcn_common/gcn_stage.cpp
    transfer_bytes: 0
    depends_on: [dense_recomb_c0, dense_recomb_c1]
  - id: sparse_agg_c1
    index: 4
    chiplet: 1
    src: ../occamy_gcn_common/gcn_stage.cpp
    transfer_bytes: 0
    depends_on: [dense_recomb_c0, dense_recomb_c1]
"""

README_TEMPLATE = """\
# {benchmark_name}

Occamy dual-chiplet GCN layer validation ({graph_name}).

## Workload
- Single hidden GCN layer, 144×144 FP64 features (Occamy Fig. 11)
- Stage-DAG: dense recombination ×2 chiplets + sparse aggregation ×2 chiplets
- D2D halo exchange modeled by PopNet (8 GB/s wide link)

## Build (inside ParaDAG-Sim Docker)
```bash
cd benchmark/{benchmark_name}
make clean && make cpu
```

Requires `riscv64-linux-gnu-g++` for static RISC-V binaries consumed by gem5 SE.

## Run
```bash
cd /workspace/ParaDAG-Sim
./build/chiplet_sim --benchmark-dir benchmark/{benchmark_name} --threads 4 \\
  --report-json outputs/validation/{benchmark_name}.json
```

Or use the validation driver:
```bash
python3 scripts/run_validation_benchmarks.py --benchmarks {benchmark_name}
```
"""

GRAPHS = {
    "webkb": {
        "nodes": 877,
        "edges": 2958,
        "graph_seed": 0x7765626B,
        "published_gflops": 162.0,
        "source_anchor": "Occamy JSSC 2025 Fig. 11(a), webkb baseline (no SU)",
    },
    "cora": {
        "nodes": 2708,
        "edges": 5429,
        "graph_seed": 0x636F7261,
        "published_gflops": 178.0,
        "source_anchor": "Occamy JSSC 2025 Fig. 11(a), cora baseline (no SU)",
    },
    "citeseer": {
        "nodes": 3312,
        "edges": 4732,
        "graph_seed": 0x6369746573,
        "published_gflops": 188.0,
        "source_anchor": "Occamy JSSC 2025 Fig. 11(a), citeseer baseline (no SU)",
    },
}


def estimate_cross_edges(num_nodes: int, num_edges: int) -> int:
    """Approximate cross-chiplet edges for an even node-ID partition."""
    chiplet0 = num_nodes // 2
    # ~half of random edges cross the partition for citation-scale graphs.
    return max(1, int(num_edges * chiplet0 * (num_nodes - chiplet0) / max(1, num_nodes * num_nodes)))


def gcn_layer_gflops(num_nodes: int, num_edges: int) -> float:
    """Analytical DP-FLOP count for one GCN layer (144x144 FP64).

    Dense: ``2 * rounds * N * 144^2`` (mul+add GEMM per round).
    Sparse: ``2 * E * 144`` — two add-only rounds in gcn_stage.cpp equal one
    mul+add pass under standard DP-FLOP conventions.
    """
    dense = 2.0 * GCN_KERNEL_ROUNDS * num_nodes * 144.0 * 144.0
    sparse = 2.0 * num_edges * 144.0
    return (dense + sparse) / 1e9


def halo_bytes(num_nodes: int, num_edges: int) -> int:
    cross = estimate_cross_edges(num_nodes, num_edges)
    return cross * 144 * 8


def write_benchmark(graph_name: str, meta: dict[str, object]) -> pathlib.Path:
    benchmark_name = f"occamy_gcn_{graph_name}_validation"
    bench_dir = ROOT / "benchmark" / benchmark_name
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "topology").mkdir(exist_ok=True)

    num_nodes = int(meta["nodes"])
    num_edges = int(meta["edges"])
    chiplet0_nodes = num_nodes // 2
    gflops = gcn_layer_gflops(num_nodes, num_edges)
    halo = halo_bytes(num_nodes, num_edges)

    (bench_dir / "Makefile").write_text(
        MAKEFILE_TEMPLATE.format(
            graph_seed=int(meta["graph_seed"]),
            chiplet0_nodes=chiplet0_nodes,
            num_nodes=num_nodes,
            num_edges=num_edges,
            num_cores=OCCAMY_NUM_CORES,
        ),
        encoding="utf-8",
    )
    (bench_dir / "topology" / "occamy_dual_chiplet_d2d.gv").write_text(
        TOPOLOGY_GV, encoding="utf-8"
    )
    (bench_dir / "config.yaml").write_text(
        CONFIG_TEMPLATE.format(
            benchmark_name=benchmark_name,
            halo_bytes=halo,
            num_cores=OCCAMY_NUM_CORES,
        ),
        encoding="utf-8",
    )
    (bench_dir / "README.md").write_text(
        README_TEMPLATE.format(
            benchmark_name=benchmark_name,
            graph_name=graph_name,
        ),
        encoding="utf-8",
    )

    ref = {
        "benchmark": benchmark_name,
        "source": {
            "title": "Occamy: A 432-Core Dual-Chiplet Dual-HBM2E 768-DP-GFLOP/s RISC-V System",
            "pdf": "/rshome/daikang.kuang/chiplet_project/paper/related_work/Occamy.pdf",
        },
        "configuration": {
            "workload": "Single hidden GCN layer, 144x144 FP64 features",
            "graph": graph_name,
            "nodes": num_nodes,
            "edges": num_edges,
            "active_chiplets": 2,
            "num_cores_per_chiplet": OCCAMY_NUM_CORES,
            "mapping": (
                f"Even node-ID partition across dual compute chiplets; "
                f"{OCCAMY_NUM_CORES}-way SPMD gem5 SE (one process per timing CPU, "
                "matching orin_start_se.py mode-1 multi-core binding)"
            ),
            "topology": "Dual-chiplet D2D 8 GB/s (PopNet nodes 0<->1)",
            "kernel_rounds": GCN_KERNEL_ROUNDS,
            "gflop_count": round(gflops, 6),
            "halo_bytes_per_dense_stage": halo,
        },
        "metrics": [
            {
                "id": "occamy_gcn_layer_throughput_dp_gflops",
                "name": "GCN layer throughput",
                "unit": "DP-GFLOP/s",
                "published_value": float(meta["published_gflops"]),
                "source_anchor": meta["source_anchor"],
                "simulated": {
                    "type": "gcn_layer_throughput_dp_gflops",
                    "gflop_count": round(gflops, 6),
                },
            }
        ],
    }
    (bench_dir / "validation_reference.json").write_text(
        json.dumps(ref, indent=2) + "\n", encoding="utf-8"
    )
    return bench_dir


def main() -> int:
    if not COMMON.exists():
        raise SystemExit(f"missing shared kernel directory: {COMMON}")
    created = []
    for graph_name, meta in GRAPHS.items():
        path = write_benchmark(graph_name, meta)
        created.append(path.name)
    print("Generated Occamy GCN validation benchmarks:")
    for name in created:
        print(f"  - benchmark/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
