#!/usr/bin/env python3
"""Run gem5 SE-mode simulation for one CPU stage binary and emit key=value stats.

Aggregates across all cores: ``ipc`` / ``cpi`` use committedInsts and the global
simulation cycle budget (``simSeconds`` × CPU frequency), matching the cluster
throughput seen by the power model.

Compute normalization: ``util_hint`` = ``ipc / (num_cores * retire_width)``,
where ``retire_width`` must match gem5 O3 ``commitWidth`` (Orin script: 4).

Control / front-end pressure: ``ctrl_spec_norm`` matches the ubench CPU path
(``collect_cpu_counters.py``): committed branch misprediction rate from gem5's
``BPredUnit`` stats on each core —
``branchPred.mispredicted::total`` / ``branchPred.committed::total`` (see
``gem5/src/cpu/pred/bpred_unit.cc``). Sums counts across the cluster. If those
lines are absent (e.g. CPU model without the usual branch predictor stats),
falls back to ``cpi / (cpi + 1)``.
"""
import argparse
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile


GEM5_ROOT = pathlib.Path(__file__).resolve().parents[2] / "backend" / "gem5"
DEFAULT_GEM5_BIN = os.environ.get("CTP_GEM5_BIN", str(GEM5_ROOT / "build/ALL/gem5.opt"))
DEFAULT_GEM5_CONFIG = os.environ.get(
    "CTP_GEM5_CONFIG", str(GEM5_ROOT / "configs/example/arm/orin_start_se.py"))
DEFAULT_CPU_TYPE = os.environ.get("CTP_GEM5_CPU_TYPE", "orin")
DEFAULT_CPU_CLOCK = os.environ.get("CTP_GEM5_CPU_CLOCK", "2.2GHz")
DEFAULT_NUM_CORES = int(os.environ.get("CTP_GEM5_NUM_CORES", "12"))

ORIN_GEM5_CONFIG = str(GEM5_ROOT / "configs/example/arm/orin_start_se.py")
OCCAMY_GEM5_CONFIG = str(GEM5_ROOT / "configs/example/riscv/occamy_start_se.py")

CPU_PROFILE_DEFAULTS = {
    "orin": {
        "gem5_config": ORIN_GEM5_CONFIG,
        "cpu_clock": "2.2GHz",
        "num_cores": 12,
        "retire_width": 4.0,
        "cpu_arg": "orin",
        "cache_mem_args": [
            "--l1d-size=64kB",
            "--l1i-size=64kB",
            "--l1d-assoc=4",
            "--l1i-assoc=4",
            "--l2-size=2MB",
            "--l2-assoc=16",
            "--mem-type=LPDDR5_6400_1x16_BG_BL32",
            "--mem-channels=4",
            "--mem-ranks=2",
            "--mem-size=8GiB",
            "--mem-clock=3.2GHz",
        ],
        "fallback_cpu_freq_hz": 2.2e9,
    },
    "occamy": {
        "gem5_config": OCCAMY_GEM5_CONFIG,
        "cpu_clock": "1GHz",
        "num_cores": 24,
        "retire_width": 2.0,
        "cpu_arg": "occamy",
        "cache_mem_args": [
            "--l1d-size=32kB",
            "--l1i-size=32kB",
            "--l1d-assoc=4",
            "--l1i-assoc=4",
            "--l2-size=512kB",
            "--l2-assoc=8",
            "--mem-type=HBM_2000_4H_1x64",
            "--mem-channels=8",
            "--mem-ranks=1",
            "--mem-size=16GiB",
            "--mem-clock=2GHz",
        ],
        "fallback_cpu_freq_hz": 1.0e9,
    },
    "riscv": None,  # alias of occamy
}
CPU_PROFILE_DEFAULTS["riscv"] = CPU_PROFILE_DEFAULTS["occamy"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate a CPU stage binary with gem5 and print duration/IPC.")
    parser.add_argument("--stage-id",   required=True,  help="Stage identifier (for labelling output)")
    parser.add_argument("--cpu-binary", required=True,  help="Path to the statically-linked CPU binary")
    parser.add_argument("--gem5-bin",   default=DEFAULT_GEM5_BIN,    help="gem5 executable")
    parser.add_argument("--gem5-config",default=DEFAULT_GEM5_CONFIG, help="gem5 SE-mode Python config script")
    parser.add_argument(
        "--cpu-type",
        default=DEFAULT_CPU_TYPE,
        help="gem5 CPU profile/model (orin, occamy/riscv, o3, minor, hpi, atomic)",
    )
    parser.add_argument("--cpu-clock",  default=DEFAULT_CPU_CLOCK,
                        help="gem5 CPU clock (e.g. 2.2GHz)")
    parser.add_argument("--num-cores",  type=int, default=DEFAULT_NUM_CORES,
                        help="Number of CPU cores in the cluster (default: 12 for Orin)")
    parser.add_argument(
        "--retire-width",
        type=float,
        default=4.0,
        help="gem5 O3 commit (retire) width per core; must match commitWidth in the config",
    )
    return parser.parse_args()


def read_stat(stats_text, name):
    match = re.search(rf"^{re.escape(name)}\s+([0-9eE+.\-]+)", stats_text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"missing gem5 stat: {name}")
    return float(match.group(1))


def read_stat_optional(stats_text, candidates, default=0.0):
    for name in candidates:
        try:
            return read_stat(stats_text, name)
        except RuntimeError:
            continue
    return default


def sum_stats_by_regex(stats_text, patterns):
    """Sum all matching scalar stats; return None if nothing matched."""
    total = 0.0
    matched = False
    for pattern in patterns:
        for m in re.finditer(pattern, stats_text, re.MULTILINE):
            try:
                total += float(m.group(1))
                matched = True
            except (ValueError, IndexError):
                continue
    return total if matched else None


def sum_per_core_stat(stats_text, suffix, num_cores):
    """Sum a per-core stat such as ``committedInsts`` across every CPU index.

    Tries both ``system.cpu_cluster.cpusN.<suffix>`` and the legacy
    ``system.cpuN.<suffix>`` naming. Falls back to the un-indexed
    ``system.cpu.<suffix>`` / ``system.cpu_cluster.cpus.<suffix>`` form when
    only a single core is present.
    """
    total = 0.0
    matched = False
    for idx in range(num_cores):
        for prefix in (
            f"system.cpu_cluster.cpus{idx}",
            f"system.cpu{idx}",
        ):
            name = f"{prefix}.{suffix}"
            try:
                total += read_stat(stats_text, name)
                matched = True
                break
            except RuntimeError:
                continue
    if matched:
        return total

    for name in (
        f"system.cpu_cluster.cpus.{suffix}",
        f"system.cpu.{suffix}",
    ):
        try:
            return read_stat(stats_text, name)
        except RuntimeError:
            continue
    return 0.0


def sum_per_core_stat_with_match(stats_text, suffix, num_cores):
    """Like ``sum_per_core_stat`` but returns ``(total, matched_any_line)``.

    ``matched_any_line`` is True if at least one per-core or singleton stat line
    was found (even when the value is 0.0).
    """
    total = 0.0
    matched = False
    for idx in range(num_cores):
        for prefix in (
            f"system.cpu_cluster.cpus{idx}",
            f"system.cpu{idx}",
        ):
            name = f"{prefix}.{suffix}"
            try:
                total += read_stat(stats_text, name)
                matched = True
                break
            except RuntimeError:
                continue
    if matched:
        return total, True

    for name in (
        f"system.cpu_cluster.cpus.{suffix}",
        f"system.cpu.{suffix}",
    ):
        try:
            return read_stat(stats_text, name), True
        except RuntimeError:
            continue
    return 0.0, False


def parse_freq_hz(text):
    """Parse a clock string like '2.2GHz' / '500MHz' / '1e9' into Hz."""
    s = str(text).strip()
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([GMk]?Hz)?$", s)
    if not m:
        try:
            return float(s)
        except ValueError:
            return 0.0
    value = float(m.group(1))
    unit = (m.group(2) or "Hz").lower()
    if unit == "ghz":
        return value * 1e9
    if unit == "mhz":
        return value * 1e6
    if unit == "khz":
        return value * 1e3
    return value


def resolve_profile(cpu_type):
    profile_key = (cpu_type or "orin").lower()
    if profile_key in CPU_PROFILE_DEFAULTS:
        return profile_key, CPU_PROFILE_DEFAULTS[profile_key]
    for generic in ("o3", "minor", "hpi", "atomic"):
        if profile_key == generic:
            return "orin", CPU_PROFILE_DEFAULTS["orin"]
    print(
        f"Warning: unknown cpu_type={cpu_type!r}, falling back to 'orin'",
        file=sys.stderr,
    )
    return "orin", CPU_PROFILE_DEFAULTS["orin"]


def resolve_gem5_commands(cpu_binary, num_cores, profile_key):
    """Return the argv tail passed to the gem5 config script.

    Orin/qwen uses pthread mode-2 (one multi-threaded binary, N CPUs).
    Occamy uses SPMD mode-1 when per-core shard binaries exist: N single-threaded
    processes mapped to N CPUs, matching orin_start_se.py's alternate path.
    """
    if profile_key not in ("occamy", "riscv"):
        return [cpu_binary]

    shard0 = f"{cpu_binary}_t0"
    if os.path.isfile(shard0):
        shards = [f"{cpu_binary}_t{i}" for i in range(num_cores)]
        missing = [path for path in shards if not os.path.isfile(path)]
        if missing:
            raise RuntimeError(
                "missing Occamy SPMD shard binaries (expected one per core): "
                + ", ".join(missing[:4])
                + (" ..." if len(missing) > 4 else ""))
        return shards
    return [cpu_binary]


def main():
    args = parse_args()

    profile_key, profile = resolve_profile(args.cpu_type)
    if not args.gem5_config or args.gem5_config == DEFAULT_GEM5_CONFIG:
        if profile_key in ("occamy", "riscv"):
            args.gem5_config = profile["gem5_config"]
        elif args.gem5_config == DEFAULT_GEM5_CONFIG:
            args.gem5_config = profile["gem5_config"]

    num_cores = max(1, int(args.num_cores))
    fallback_cpu_freq_hz = profile.get("fallback_cpu_freq_hz", 2.2e9)
    cpu_arg = profile.get("cpu_arg", profile_key)
    if profile_key == "orin" and args.cpu_type in ("o3", "minor", "hpi", "atomic"):
        cpu_arg = args.cpu_type

    temp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"gem5_{args.stage_id}_"))
    try:
        command = [
            args.gem5_bin,
            "-d",
            str(temp_dir),
            args.gem5_config,
            f"--cpu={cpu_arg}",
            f"--cpu-freq={args.cpu_clock}",
            f"--num-cores={num_cores}",
            *profile.get("cache_mem_args", []),
            *resolve_gem5_commands(args.cpu_binary, num_cores, profile_key),
        ]
        
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            raise RuntimeError(f"gem5 failed with rc={result.returncode}")

        stats_path = temp_dir / "stats.txt"
        if not stats_path.exists():
            raise RuntimeError(f"gem5 stats not found: {stats_path}")
        stats_text = stats_path.read_text(encoding="utf-8", errors="ignore")

        # 仿真总时间（CPU cluster 整段 wall-clock）
        sim_seconds = read_stat(stats_text, "simSeconds")
        if not math.isfinite(sim_seconds) or sim_seconds <= 0:
            raise RuntimeError(f"invalid gem5 simSeconds in {stats_path}: {sim_seconds}")
        cpu_freq_hz = parse_freq_hz(args.cpu_clock)
        if cpu_freq_hz <= 0.0:
            cpu_freq_hz = fallback_cpu_freq_hz

        # 集群口径的总指令数：把每个 core 上 committedInsts 累加。
        # simInsts 也是全集群累加值，可以作为兜底来源。
        total_insts = sum_per_core_stat(stats_text, "committedInsts", num_cores)
        if total_insts <= 0.0:
            total_insts = read_stat(stats_text, "simInsts")
        if not math.isfinite(total_insts) or total_insts <= 0:
            raise RuntimeError(f"missing or invalid committed instruction count in {stats_path}")

        # 集群口径的总周期数：以 wall-clock 为准，等同于
        # ``simSeconds * cpu_freq``，而不是把每个 core 的 numCycles 累加。
        total_cycles = max(1.0, sim_seconds * cpu_freq_hz)

        cluster_ipc = total_insts / total_cycles if total_cycles > 0 else 0.0
        cluster_cpi = total_cycles / total_insts if total_insts > 0 else 0.0

        retire_w = max(1e-9, float(args.retire_width))
        ipc_model_peak = max(1e-9, float(num_cores) * retire_w)
        ipc_norm = max(0.0, min(1.0, cluster_ipc / ipc_model_peak))

        bp_mis, bp_mis_ok = sum_per_core_stat_with_match(
            stats_text, "branchPred.mispredicted::total", num_cores)
        bp_com, bp_com_ok = sum_per_core_stat_with_match(
            stats_text, "branchPred.committed::total", num_cores)
        if bp_mis_ok and bp_com_ok:
            if bp_com > 0.0:
                ctrl_spec_norm = max(0.0, min(1.0, bp_mis / bp_com))
            else:
                ctrl_spec_norm = 0.0
        elif cluster_cpi > 0:
            ctrl_spec_norm = max(0.0, min(1.0, cluster_cpi / (cluster_cpi + 1.0)))
        else:
            ctrl_spec_norm = 0.0

        # L1D：每个 core 一份私有 L1，需要按 core 求和
        dcache_access = sum_per_core_stat(
            stats_text, "dcache.overallAccesses::total", num_cores)
        dcache_miss = sum_per_core_stat(
            stats_text, "dcache.overallMisses::total", num_cores)

        # L2/LLC：CPU cluster 内是共享的，直接读单一计数
        l2_access = read_stat_optional(stats_text, [
            "system.cpu_cluster.l2.overallAccesses::total",
            "system.l2.overallAccesses::total",
            "system.l2cache.overallAccesses::total",
            "system.l2cache.overallAccesses::total",
        ])
        l2_miss = read_stat_optional(stats_text, [
            "system.cpu_cluster.l2.overallMisses::total",
            "system.l2.overallMisses::total",
            "system.l2cache.overallMisses::total",
            "system.l2cache.overallMisses::total",
        ])

        # Memory bytes: prefer MemCtrl's system-side counters and sum over all channels.
        # Common names in gem5 forks/configs include:
        # - system.mem_ctrls0.bytesReadSys / bytesWrittenSys
        # - system.mem_ctrl.bytesReadSys / bytesWrittenSys
        # - system.mem_ctrls.bytesRead::total / bytesWritten::total
        # - system.memsys.mem_ctrls.bytes_read::total / bytes_written::total
        mem_bytes_read = sum_stats_by_regex(stats_text, [
            r"^system\.mem_ctrls_?\d+\.bytesReadSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrl\.bytesReadSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls\.bytesReadSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls_?\d+\.bytesRead::total\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrl\.bytesRead::total\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls\.bytesRead::total\s+([0-9eE+.\-]+)",
            r"^system\.memsys\.mem_ctrls\.bytes_read::total\s+([0-9eE+.\-]+)",
        ])
        mem_bytes_write = sum_stats_by_regex(stats_text, [
            r"^system\.mem_ctrls_?\d+\.bytesWrittenSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrl\.bytesWrittenSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls\.bytesWrittenSys\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls_?\d+\.bytesWritten::total\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrl\.bytesWritten::total\s+([0-9eE+.\-]+)",
            r"^system\.mem_ctrls\.bytesWritten::total\s+([0-9eE+.\-]+)",
            r"^system\.memsys\.mem_ctrls\.bytes_written::total\s+([0-9eE+.\-]+)",
        ])

        if mem_bytes_read is None or mem_bytes_write is None:
            raise RuntimeError(
                "missing gem5 memory byte stats: expected read/write counters such as "
                "system.mem_ctrls<N>.bytesReadSys and bytesWrittenSys. CPU memory "
                "power must be derived from gem5 stats, not config transfer_bytes.")

        duration_ns = max(1, int(round(sim_seconds * 1e9)))
        mem_bytes = max(0.0, mem_bytes_read + mem_bytes_write)
        mem_bw_gbps = (mem_bytes * 8.0) / max(duration_ns, 1)
        l1_miss_rate = dcache_miss / dcache_access if dcache_access > 0 else 0.0
        l2_miss_rate = l2_miss / l2_access if l2_access > 0 else 0.0
        cache_miss_rate = max(0.0, min(1.0, 0.7 * l1_miss_rate + 0.3 * l2_miss_rate))

        util_hint = ipc_norm

        print(f"stage_id={args.stage_id}")
        print(f"duration_ns={duration_ns}")
        print(f"num_cores={num_cores}")
        print(f"ipc={cluster_ipc:.6f}")
        print(f"cpi={cluster_cpi:.6f}")
        print(f"ctrl_spec_norm={ctrl_spec_norm:.6f}")
        print(f"util_hint={util_hint:.6f}")
        print(f"committed_insts={total_insts:.0f}")
        print(f"total_cycles={total_cycles:.0f}")
        print(f"mem_bytes={mem_bytes:.0f}")
        print(f"mem_bw_gbps={mem_bw_gbps:.6f}")
        print(f"cache_miss_rate={cache_miss_rate:.6f}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
