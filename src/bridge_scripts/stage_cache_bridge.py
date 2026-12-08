#!/usr/bin/env python3
"""Lookup cached per-stage simulator metrics (replaces gem5/GPGPU-Sim for one stage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-json", required=True, help="Stage cache JSON file")
    parser.add_argument("--stage-id", required=True, help="Benchmark stage id")
    return parser.parse_args()


def resolve_stage(stage_id: str, cache: dict[str, Any]) -> dict[str, Any]:
    stages = cache["stages"]
    if stage_id not in stages:
        raise KeyError(f"no cache entry for stage {stage_id!r}")
    metrics = dict(stages[stage_id])
    for key in ("duration_ns", "dynamic_compute_mw", "dynamic_mem_mw",
                "dynamic_ctrl_mw", "dynamic_total_mw", "dynamic_energy_nj"):
        if key not in metrics:
            raise KeyError(f"cache entry for stage {stage_id!r} is missing {key!r}")
    return metrics


def emit_kv(metrics: dict[str, Any]) -> None:
    skip = {"chiplet_type", "source_report", "workload"}
    for key, value in metrics.items():
        if key == "backend" and isinstance(value, str):
            print(f"{key}={value}")
            continue
        if key in skip or isinstance(value, str):
            continue
        if isinstance(value, bool):
            print(f"{key}={'1' if value else '0'}")
        elif isinstance(value, int):
            print(f"{key}={value}")
        elif isinstance(value, float):
            print(f"{key}={value!r}")


def main() -> int:
    args = parse_args()
    cache_path = Path(args.cache_json)
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    metrics = resolve_stage(args.stage_id, cache)
    emit_kv(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
