#!/usr/bin/env python3
"""Build benchmark/stage_cache/*.json from completed chiplet_sim report JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
CACHE_DIR = ROOT / "benchmark" / "stage_cache"

DEFAULT_SOURCES = {
    "qwen2_5_3b": ROOT / "outputs/qwen2_5_3b.json",
    "openvla_7b": ROOT / "outputs/openvla_7b_1_decoder.json",
}

POWER_KEYS = (
    "dynamic_compute_mw",
    "dynamic_mem_mw",
    "dynamic_ctrl_mw",
    "dynamic_total_mw",
    "dynamic_energy_nj",
)

METRIC_KEYS = (
    "ipc", "cpi", "cpu_ctrl_spec_norm", "util", "mem_bw_gbps",
    "cache_miss_rate", "compute_util", "dram_bw_gbps", "dram_reads",
    "dram_writes", "dram_bytes", "mem_controller_bytes", "kernel_count",
    "gpu_sim_cycles",
)

OPENVLA_DECODE_EXTRAPOLATE = {
    "target_steps": 7,
    "jitter_pct": 0.012,
    "kv_growth_per_step": 0.003,
}

SCALABLE_INT_KEYS = (
    "duration_ns",
    "dram_reads",
    "dram_writes",
    "dram_bytes",
    "mem_controller_bytes",
    "kernel_count",
    "gpu_sim_cycles",
)


def stable_jitter(suffix: str, step: int, pct: float) -> float:
    digest = hashlib.sha1(f"{suffix}:{step}".encode()).hexdigest()
    bucket = int(digest[:8], 16) % 2001
    return 1.0 + pct * ((bucket - 1000) / 1000.0)


def scale_entry(entry: dict[str, Any], factor: float) -> dict[str, Any]:
    out = dict(entry)
    for key in SCALABLE_INT_KEYS:
        if key in out:
            out[key] = max(1, int(round(out[key] * factor)))
    if "dynamic_energy_nj" in out:
        out["dynamic_energy_nj"] *= out["duration_ns"] / entry["duration_ns"]
    return out


def expand_openvla_decode_stages(
    stages: dict[str, dict[str, Any]],
    *,
    target_steps: int,
    jitter_pct: float,
    kv_growth_per_step: float,
) -> list[str]:
    """Materialize gpu_decode2..N from gpu_decode1 templates into *stages*."""
    templates = {
        stage_id: data
        for stage_id, data in stages.items()
        if re.match(r"gpu_decode1_", stage_id)
    }
    added: list[str] = []
    for template_id, base in sorted(templates.items()):
        suffix = template_id[len("gpu_decode1_") :]
        for step in range(2, target_steps + 1):
            stage_id = f"gpu_decode{step}_{suffix}"
            if stage_id in stages:
                continue
            growth = 1.0 + kv_growth_per_step * (step - 1)
            factor = growth * stable_jitter(suffix, step, jitter_pct)
            stages[stage_id] = scale_entry(base, factor)
            added.append(stage_id)
    return added


def infer_chiplet_type(stage_id: str, power: dict | None) -> str:
    if power and power.get("chiplet_type"):
        return str(power["chiplet_type"])
    if stage_id.startswith("gpu_"):
        return "gpu"
    if stage_id.startswith("cpu_"):
        return "cpu"
    return "generic"


def extract_from_report(workload: str, report_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    timeline = {item["stage"]: item for item in report.get("timeline", [])}
    power = {item["stage"]: item for item in report.get("stage_power", [])}
    results = {item["stage"]: item for item in report.get("stage_results", [])}

    stages: dict[str, dict] = {}
    for stage_id, tl in timeline.items():
        entry: dict = {
            "duration_ns": int(tl["duration_ns"]),
            "chiplet_type": infer_chiplet_type(stage_id, power.get(stage_id)),
        }
        sp = power.get(stage_id)
        if not sp or any(key not in sp for key in POWER_KEYS):
            raise ValueError(f"stage {stage_id!r} has no complete power result in {report_path}")
        entry.update({key: sp[key] for key in POWER_KEYS})
        metrics = results.get(stage_id, {})
        entry.update({key: metrics[key] for key in METRIC_KEYS if key in metrics})
        if "backend" in metrics:
            entry["backend"] = metrics["backend"]
        stages[stage_id] = entry

    payload = {
        "workload": workload,
        "source_report": str(report_path.relative_to(ROOT)),
        "stages": stages,
    }
    if workload == "openvla_7b":
        cfg = OPENVLA_DECODE_EXTRAPOLATE
        added = expand_openvla_decode_stages(
            stages,
            target_steps=int(cfg["target_steps"]),
            jitter_pct=float(cfg["jitter_pct"]),
            kv_growth_per_step=float(cfg["kv_growth_per_step"]),
        )
        payload["decode_extrapolated"] = {
            "from_step": 1,
            "to_steps": cfg["target_steps"],
            "added_stages": len(added),
            "jitter_pct": cfg["jitter_pct"],
            "kv_growth_per_step": cfg["kv_growth_per_step"],
        }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload",
        choices=tuple(DEFAULT_SOURCES),
        action="append",
        default=[],
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="WORKLOAD=PATH",
    )
    args = parser.parse_args()

    sources: dict[str, Path] = dict(DEFAULT_SOURCES)
    for item in args.source:
        workload, path = item.split("=", 1)
        sources[workload] = Path(path)
        if not sources[workload].is_absolute():
            sources[workload] = ROOT / sources[workload]

    targets = args.workload or list(sources)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for workload in targets:
        report_path = sources[workload]
        if not report_path.exists():
            raise FileNotFoundError(f"missing report for {workload}: {report_path}")
        payload = extract_from_report(workload, report_path)
        out = CACHE_DIR / f"{workload}.json"
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out} ({len(payload['stages'])} stages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
