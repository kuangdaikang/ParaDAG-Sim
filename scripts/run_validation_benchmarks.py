#!/usr/bin/env python3
"""Run ParaDAG-Sim paper-validation benchmarks and summarize errors."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Any


DEFAULT_BENCHMARKS = [
    "simba_resnet50_c4_validation",
    "simba_resnet50_c8_validation",
    "simba_resnet50_c32_validation",
    "occamy_gcn_webkb_validation",
    "occamy_gcn_cora_validation",
    "occamy_gcn_citeseer_validation",
]


def project_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def load_json(path: pathlib.Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fin:
        return json.load(fin)


def stage_duration_ns(report: dict[str, Any], stage_id: str) -> float:
    for item in report.get("timeline", []):
        if item.get("stage") == stage_id:
            return float(item["duration_ns"])
    raise KeyError(f"stage not found in report: {stage_id}")


def simulated_value(metric: dict[str, Any], report: dict[str, Any]) -> tuple[float | None, str]:
    spec = metric.get("simulated", {})
    kind = spec.get("type")
    if kind == "parallel_total_ns_to_ms":
        return float(report["parallel_total_ns"]) / 1e6, "ok"
    if kind == "throughput_from_parallel_total_ns":
        total_ns = float(report["parallel_total_ns"])
        if total_ns <= 0:
            return None, "invalid_parallel_total_ns"
        return 1e9 / total_ns, "ok"
    if kind == "gcn_layer_throughput_dp_gflops":
        total_ns = float(report["parallel_total_ns"])
        gflop_count = float(spec.get("gflop_count", 0.0))
        if total_ns <= 0:
            return None, "invalid_parallel_total_ns"
        if gflop_count <= 0:
            return None, "invalid_gflop_count"
        return gflop_count * 1e9 / total_ns, "ok"
    if kind == "stage_duration_ns_to_us":
        return stage_duration_ns(report, spec["stage"]) / 1000.0, "ok"
    if kind == "not_comparable":
        return None, spec.get("reason", "not_comparable")
    return None, f"unknown_metric_type:{kind}"


def rel_error_percent(sim: float, ref: float) -> float:
    if ref == 0:
        return math.nan
    return abs(sim - ref) / abs(ref) * 100.0


def simulator_wall_speedup(report: dict[str, Any]) -> dict[str, Any]:
    """Extract ParaDAG-Sim wall speedup from chiplet_sim report JSON.

    Sync baseline (`sim_wall_critical_path_s`): dependency-ordered composition of
    per-stage backend wall durations (longest wall-time chain, no interconnect).

    Parallel side (`sim_wall_parallel_s` = `sim_wall_stages_parallel_s` +
    `sim_wall_popnet_s`): elapsed wall for parallel stage backends plus PopNet refine.
    """
    sync_s = report.get("sim_wall_critical_path_s")
    if sync_s is None:
        sync_s = report.get("sim_wall_sequential_s")
    stages_parallel_s = report.get("sim_wall_stages_parallel_s")
    popnet_s = report.get("sim_wall_popnet_s")
    parallel_s = report.get("sim_wall_parallel_s")
    if parallel_s is None and stages_parallel_s is not None:
        parallel_s = float(stages_parallel_s) + float(popnet_s or 0.0)
    speedup = report.get("sim_wall_speedup")
    timeline = report.get("timeline") or []
    wall_critical_stages = sum(
        1 for item in timeline
        if item.get("wall_critical") or (
            item.get("wall_critical") is None and item.get("critical")
        )
    )
    arch_critical_stages = sum(1 for item in timeline if item.get("critical"))
    base = {
        "sim_wall_critical_path_s": float(sync_s) if sync_s is not None else None,
        "sim_wall_stages_parallel_s": float(stages_parallel_s) if stages_parallel_s is not None else None,
        "sim_wall_popnet_s": float(popnet_s) if popnet_s is not None else None,
        "sim_wall_parallel_s": float(parallel_s) if parallel_s is not None else None,
        "wall_critical_path_stage_count": wall_critical_stages,
        "arch_critical_path_stage_count": arch_critical_stages,
        "critical_path_stage_count": wall_critical_stages,
        "total_stage_count": len(timeline) or report.get("num_stages"),
        "num_threads": report.get("num_threads"),
    }
    if sync_s is not None and parallel_s is not None and float(parallel_s) > 0:
        if speedup is None:
            speedup = float(sync_s) / float(parallel_s)
        base["sim_wall_speedup"] = float(speedup)
    else:
        base["sim_wall_speedup"] = float(speedup) if speedup is not None else None
    return base


def count_stages_in_config(bench_dir: pathlib.Path) -> int:
    config_path = bench_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"missing benchmark config: {config_path}")
    count = sum(
        1
        for line in config_path.read_text(encoding="utf-8").splitlines()
        if re.match(r"^\s+- id:", line)
    )
    if count == 0:
        raise ValueError(f"no stages found in {config_path}")
    return count


def resolve_threads(bench_dir: pathlib.Path, override: int | None) -> int:
    if override is not None:
        return max(1, override)
    return count_stages_in_config(bench_dir)


def run_chiplet_sim(root: pathlib.Path, benchmark: str, threads: int, output: pathlib.Path) -> None:
    binary = root / "build" / "chiplet_sim"
    bench_dir = root / "benchmark" / benchmark
    if not binary.exists():
        raise FileNotFoundError(f"chiplet_sim not found: {binary}")
    cmd = [
        str(binary),
        "--benchmark-dir",
        str(bench_dir),
        "--threads",
        str(threads),
        "--report-json",
        str(output),
    ]
    subprocess.run(cmd, cwd=str(root), check=True)


def markdown_summary(rows: list[dict[str, Any]], wall_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# ParaDAG-Sim Validation Summary",
        "",
        "| Benchmark | Metric | Published | Simulated | Unit | Error | Status | Source |",
        "|-----------|--------|-----------|-----------|------|-------|--------|--------|",
    ]
    for row in rows:
        published = row.get("published_value")
        simulated = row.get("simulated_value")
        error = row.get("relative_error_percent")
        lines.append(
            "| {benchmark} | {metric} | {published} | {simulated} | {unit} | {error} | {status} | {source} |".format(
                benchmark=row["benchmark"],
                metric=row["metric_id"],
                published="TODO" if published is None else f"{published:.6g}",
                simulated="n/a" if simulated is None else f"{simulated:.6g}",
                unit=row.get("unit", ""),
                error="n/a" if error is None or math.isnan(error) else f"{error:.3f}%",
                status=row["status"],
                source=row.get("source_anchor", "").replace("|", "/"),
            )
        )
    lines.append("")
    lines.append("All simulated values are generated from ParaDAG-Sim report JSON files.")
    lines.append("")
    lines.append("## Simulator wall speedup (stage backends)")
    lines.append("")
    lines.append(
        "Sync baseline (`sim_wall_critical_path_s`): dependency-ordered composition "
        "of per-stage backend wall durations (longest wall-time chain; no interconnect). "
        "Parallel side (`sim_wall_parallel_s`): `sim_wall_stages_parallel_s` + "
        "`sim_wall_popnet_s`. Speedup = sync / parallel."
    )
    lines.append("")
    lines.append(
        "| Benchmark | Threads | Wall-critical stages | Sync (s) | Stages par. (s) | PopNet (s) | Parallel (s) | Speedup |"
    )
    lines.append("|-----------|---------|----------------------|----------|-----------------|------------|--------------|---------|")
    for wall in wall_rows:
        sync = wall.get("sim_wall_critical_path_s")
        stages = wall.get("sim_wall_stages_parallel_s")
        popnet = wall.get("sim_wall_popnet_s")
        par = wall.get("sim_wall_parallel_s")
        sp = wall.get("sim_wall_speedup")
        lines.append(
            "| {benchmark} | {threads} | {crit_n}/{total_n} | {sync} | {stages} | {popnet} | {par} | {sp} |".format(
                benchmark=wall["benchmark"],
                threads=wall.get("threads", ""),
                crit_n=wall.get("wall_critical_path_stage_count", wall.get("critical_path_stage_count", "")),
                total_n=wall.get("total_stage_count", ""),
                sync="n/a" if sync is None else f"{sync:.3f}",
                stages="n/a" if stages is None else f"{stages:.3f}",
                popnet="n/a" if popnet is None else f"{popnet:.3f}",
                par="n/a" if par is None else f"{par:.3f}",
                sp="n/a" if sp is None else f"{sp:.4f}x",
            )
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="override parallel simulation threads; default: stage count from each benchmark config.yaml",
    )
    parser.add_argument("--skip-run", action="store_true", help="Summarize existing report JSON files only")
    parser.add_argument("--benchmarks", nargs="*", default=DEFAULT_BENCHMARKS)
    args = parser.parse_args()

    root = project_root()
    out_dir = root / "outputs" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    report_paths: dict[str, str] = {}
    wall_rows: list[dict[str, Any]] = []

    for benchmark in args.benchmarks:
        bench_dir = root / "benchmark" / benchmark
        ref_path = bench_dir / "validation_reference.json"
        report_path = out_dir / f"{benchmark}.json"
        if not ref_path.exists():
            raise FileNotFoundError(f"missing validation reference: {ref_path}")
        threads = resolve_threads(bench_dir, args.threads)
        if not args.skip_run:
            print(f"running {benchmark} with threads={threads}", flush=True)
            run_chiplet_sim(root, benchmark, threads, report_path)
        if not report_path.exists():
            raise FileNotFoundError(f"missing report JSON: {report_path}")

        ref = load_json(ref_path)
        report = load_json(report_path)
        report_paths[benchmark] = str(report_path)
        wall = simulator_wall_speedup(report)
        wall_row = {"benchmark": benchmark, "threads": threads, **wall}
        wall_rows.append(wall_row)
        if wall.get("sim_wall_speedup") is not None:
            print(
                f"  sim_wall_speedup={wall['sim_wall_speedup']:.4f}x "
                f"(sync_deps={wall['sim_wall_critical_path_s']:.3f}s / "
                f"parallel={wall.get('sim_wall_parallel_s', 'n/a')}s "
                f"[stages={wall.get('sim_wall_stages_parallel_s', 'n/a')}s + "
                f"popnet={wall.get('sim_wall_popnet_s', 'n/a')}s], "
                f"wall_critical_stages={wall.get('wall_critical_path_stage_count', wall.get('critical_path_stage_count', 'n/a'))}/"
                f"{wall['total_stage_count']})",
                flush=True,
            )
        for metric in ref.get("metrics", []):
            sim, status = simulated_value(metric, report)
            pub = metric.get("published_value")
            error = None
            final_status = status
            if sim is not None and pub is not None and status == "ok":
                if metric.get("error_policy") == "not_comparable":
                    error = None
                    final_status = "not_comparable"
                else:
                    error = rel_error_percent(float(sim), float(pub))
            elif pub is None and status == "ok":
                final_status = "reference_todo"
            elif status != "ok":
                final_status = status
            rows.append({
                "benchmark": benchmark,
                "metric_id": metric["id"],
                "name": metric.get("name", metric["id"]),
                "unit": metric.get("unit", ""),
                "threads": threads,
                "published_value": pub,
                "simulated_value": sim,
                "relative_error_percent": error,
                "status": final_status,
                "source_anchor": metric.get("source_anchor", ""),
                "report_json": str(report_path),
            })

    summary = {
        "benchmarks": args.benchmarks,
        "reports": report_paths,
        "metrics": rows,
        "simulator_wall_speedup": wall_rows,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "validation_summary.md").write_text(
        markdown_summary(rows, wall_rows), encoding="utf-8")

    print(f"summary_json={out_dir / 'validation_summary.json'}")
    print(f"summary_md={out_dir / 'validation_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
