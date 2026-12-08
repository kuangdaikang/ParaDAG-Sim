#!/usr/bin/env python3
"""Run Section 5 DSE experiments with chiplet_sim and collect report JSON."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dse.dse_common import (  # noqa: E402
    BASE_WORKLOADS,
    DSE_CASES,
    OUTPUT_ROOT,
    SECTION_5_WORKLOADS,
    load_report,
    missing_gpu_binaries,
)


def project_root() -> Path:
    return SCRIPT_DIR.parent


def count_stages(config_path: Path) -> int:
    count = sum(
        1
        for line in config_path.read_text(encoding="utf-8").splitlines()
        if re.match(r"^\s+- id:", line)
    )
    if count == 0:
        raise ValueError(f"no stages found in {config_path}")
    return count


def verify_base_gpu_build(workload: str) -> None:
    base_dir = BASE_WORKLOADS[workload]
    missing = missing_gpu_binaries(base_dir)
    if missing:
        sample = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"base workload {workload} is missing {len(missing)} GPU binary(ies) "
            f"under {base_dir / 'build'} ({sample}{suffix}). "
            f"Run: cd benchmark/{workload} && make gpu"
        )


STAGE_CACHE_DIR = project_root() / "benchmark" / "stage_cache"


def default_stage_cache_map(root: Path) -> dict[str, Path]:
    return {workload: STAGE_CACHE_DIR / f"{workload}.json" for workload in BASE_WORKLOADS}


def workload_for_case(manifest: dict[str, Any], case_id: str) -> str:
    for item in manifest.get("cases", []):
        if item.get("case_id") == case_id:
            workload = item.get("workload")
            if workload:
                return workload
    raise KeyError(f"workload not found for case {case_id}")


def run_case(
    root: Path,
    case_id: str,
    threads: int | None,
    skip_existing: bool,
    stage_cache: Path | None = None,
) -> Path:
    binary = root / "build" / "chiplet_sim"
    case_dir = DSE_CASES / case_id
    config_path = case_dir / "config.yaml"
    if not binary.exists():
        raise FileNotFoundError(f"chiplet_sim not found: {binary} (run cmake build first)")
    if not config_path.exists():
        raise FileNotFoundError(f"missing DSE case: {case_dir} (edit benchmark/dse/cases/)")

    report_path = OUTPUT_ROOT / "reports" / f"{case_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and report_path.exists():
        print(f"skip existing {case_id}", flush=True)
        return report_path

    n_threads = threads if threads is not None else count_stages(config_path)
    cmd = [
        str(binary),
        "--benchmark-dir",
        str(case_dir),
        "--threads",
        str(n_threads),
        "--report-json",
        str(report_path),
    ]
    if stage_cache is not None:
        cmd.extend(["--stage-cache", str(stage_cache)])
    print(
        f"running {case_id} threads={n_threads}"
        + (f" stage_cache={stage_cache.name}" if stage_cache else ""),
        flush=True,
    )
    subprocess.run(cmd, cwd=str(root), check=True)
    return report_path


def filter_cases(manifest: dict[str, Any], section: str | None, workload: str | None) -> list[str]:
    cases = manifest.get("cases", [])
    out: list[str] = []
    for item in cases:
        if section is not None and item.get("section") != section:
            continue
        if workload is not None and item.get("workload") != workload:
            continue
        out.append(item["case_id"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("5.1", "5.2", "5.3"),
        help="run only one Section 5 case study",
    )
    parser.add_argument(
        "--workload",
        choices=SECTION_5_WORKLOADS,
        help="filter by base workload",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="run explicit case id(s); overrides section/workload filters",
    )
    parser.add_argument("--threads", type=int, default=None, help="override thread count")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip cases whose report JSON already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print selected cases without running chiplet_sim",
    )
    parser.add_argument(
        "--skip-gpu-check",
        action="store_true",
        help="do not verify base workload GPU binaries exist before running",
    )
    parser.add_argument(
        "--use-stage-cache",
        action="store_true",
        help="run chiplet_sim but lookup benchmark/stage_cache/<workload>.json at parallel sim",
    )
    parser.add_argument(
        "--cache",
        action="append",
        default=[],
        metavar="WORKLOAD=PATH",
        help="override stage cache JSON (--use-stage-cache)",
    )
    args = parser.parse_args()

    root = project_root()
    manifest_path = DSE_CASES.parent / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"missing {manifest_path}; edit benchmark/dse/manifest.json"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.case:
        case_ids = list(args.case)
    else:
        case_ids = filter_cases(manifest, args.section, args.workload)
    if not case_ids:
        raise SystemExit("no cases selected")

    if args.dry_run:
        for case_id in case_ids:
            print(case_id)
        return 0

    if not args.skip_gpu_check:
        workloads = {
            item["workload"]
            for item in manifest.get("cases", [])
            if item.get("case_id") in case_ids and item.get("workload")
        }
        if not args.use_stage_cache:
            for workload in sorted(workloads):
                verify_base_gpu_build(workload)

    cache_map: dict[str, Path] = {}
    if args.use_stage_cache:
        cache_map = default_stage_cache_map(root)
        for item in args.cache:
            workload, path = item.split("=", 1)
            cache_map[workload] = Path(path)
            if not cache_map[workload].is_absolute():
                cache_map[workload] = root / cache_map[workload]
        for workload in {
            workload_for_case(manifest, case_id) for case_id in case_ids
        }:
            path = cache_map.get(workload)
            if path is None or not path.exists():
                raise FileNotFoundError(
                    f"missing stage cache for {workload}: {path} "
                    f"(run scripts/build_stage_cache.py)"
                )

    run_log: list[dict[str, str]] = []
    for case_id in case_ids:
        stage_cache = None
        if args.use_stage_cache:
            workload = workload_for_case(manifest, case_id)
            stage_cache = cache_map[workload]
        report_path = run_case(
            root, case_id, args.threads, args.skip_existing, stage_cache=stage_cache
        )
        entry = {"case_id": case_id, "report_json": str(report_path)}
        if stage_cache is not None:
            entry["stage_cache"] = str(stage_cache)
        run_log.append(entry)

    log_path = OUTPUT_ROOT / "run_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps({"cases": run_log}, indent=2) + "\n", encoding="utf-8")
    print(f"run_log={log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
