#!/usr/bin/env python3
"""Run a prebuilt CUDA executable through GPGPU-Sim and emit key=value stats.

GPGPU-Sim execution-driven mode intercepts the CUDA runtime through its
``libcudart.so``. The bridge sources ``setup_environment``, runs the configured
CUDA binary in its working directory, then parses GPGPU-Sim's cumulative stats
using the same key names consumed by ``ParallelStageSimulator``.
"""

import argparse
import math
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys


DEFAULT_GPGPUSIM_ROOT = str(pathlib.Path(__file__).resolve().parents[2] / "backend/gpgpu-sim_distribution")
DEFAULT_CUDA_INSTALL = "/usr/local/cuda"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate a prebuilt CUDA executable with GPGPU-Sim.")
    parser.add_argument("--stage-id", required=True, help="Stage identifier")
    parser.add_argument("--gpu-binary", required=True, help="CUDA executable to run")
    parser.add_argument("--gpu-workdir", required=True, help="Working directory for the executable")
    parser.add_argument("--gpu-args", default="", help="Optional CUDA executable arguments")
    parser.add_argument("--gpgpusim-root", default=os.environ.get("CTP_GPGPUSIM_ROOT", DEFAULT_GPGPUSIM_ROOT))
    parser.add_argument("--gpgpusim-setup", default=os.environ.get("CTP_GPGPUSIM_SETUP", ""))
    parser.add_argument("--config-path", default=os.environ.get("CTP_GPGPUSIM_CONFIG", ""),
                        help="Optional gpgpusim.config to symlink into gpu_workdir")
    parser.add_argument("--gpgpusim-build", default=os.environ.get("CTP_GPGPUSIM_BUILD", "release"),
                        help="setup_environment build argument, usually release or debug")
    parser.add_argument("--cuda-install-path", default=os.environ.get("CTP_CUDA_INSTALL_PATH", DEFAULT_CUDA_INSTALL))
    return parser.parse_args()


def parse_stat(text, pattern):
    matches = re.findall(pattern, text, re.MULTILINE)
    return matches[-1] if matches else None


def parse_int_stat(text, pattern, default=0):
    value = parse_stat(text, pattern)
    return int(value) if value is not None else default


def parse_float_stat(text, pattern, default=0.0):
    value = parse_stat(text, pattern)
    return float(value) if value is not None else default


def read_core_clock_mhz(config_text):
    match = re.search(r"^-gpgpu_clock_domains\s+([0-9.]+):", config_text, re.MULTILINE)
    return float(match.group(1)) if match else 1410.0


def read_config_uint(config_text, option, default):
    match = re.search(rf"^-{re.escape(option)}\s+([0-9]+)", config_text, re.MULTILINE)
    return int(match.group(1)) if match else default


def read_dram_atom_bytes(config_text):
    burst_length = read_config_uint(config_text, "gpgpu_dram_burst_length", 4)
    bus_width = read_config_uint(config_text, "gpgpu_dram_buswidth", 4)
    mem_per_ctrlr = read_config_uint(config_text, "gpgpu_n_mem_per_ctrlr", 1)
    return max(1, burst_length * bus_width * mem_per_ctrlr)


def read_l2_sector_bytes(config_text):
    return read_config_uint(config_text, "gpgpu_sector_size", 32)


def ensure_gpgpusim_config(workdir, config_path):
    local_config = workdir / "gpgpusim.config"
    if config_path:
        source = pathlib.Path(config_path).resolve()
        if not source.exists():
            raise RuntimeError(f"missing GPGPU-Sim config: {source}")
        if local_config.exists():
            return local_config, False
        os.symlink(source, local_config)
        return local_config, True

    if not local_config.exists():
        raise RuntimeError(
            f"missing {local_config}; provide gpu_workdir with gpgpusim.config "
            "or set CTP_GPGPUSIM_CONFIG/--config-path")
    return local_config, False


def count_kernel_launches(output):
    launch_uid = parse_stat(output, r"^kernel_launch_uid\s*=\s*(.*)$")
    if launch_uid:
        return len([item for item in launch_uid.split() if item.strip()])
    kernel_name = parse_stat(output, r"^kernel_name\s*=\s*(.*)$")
    if kernel_name:
        return len([item for item in kernel_name.split() if item.strip()])
    return len(re.findall(r"^kernel_name\s*=", output, re.MULTILINE))


def run_gpgpusim(args, setup_script, workdir):
    executable = pathlib.Path(args.gpu_binary).resolve()
    if not executable.exists():
        raise RuntimeError(f"missing GPU executable: {executable}")
    if not workdir.exists() or not workdir.is_dir():
        raise RuntimeError(f"missing GPU workdir: {workdir}")

    argv = [str(executable)] + shlex.split(args.gpu_args)
    quoted_argv = " ".join(shlex.quote(part) for part in argv)
    setup_arg = shlex.quote(args.gpgpusim_build) if args.gpgpusim_build else ""

    # errexit/pipefail are disabled while sourcing setup_environment: that script
    # contains `git log -n 1 | head -1`, and when head exits first git dies of
    # SIGPIPE, which pipefail would turn into a spurious failure of the whole
    # stage. They are re-enabled for the CUDA run itself.
    script = (
        f"export CUDA_INSTALL_PATH={shlex.quote(args.cuda_install_path)}; "
        "export LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:-}\"; "
        "export OPENCL_REMOTE_GPU_HOST=\"${OPENCL_REMOTE_GPU_HOST:-}\"; "
        f"source {shlex.quote(str(setup_script))} {setup_arg} >/dev/null 2>&1; "
        "set -eo pipefail; "
        f"export LD_LIBRARY_PATH={shlex.quote(str(workdir))}:$LD_LIBRARY_PATH; "
        f"cd {shlex.quote(str(workdir))}; "
        f"{quoted_argv}"
    )
    # GPGPU-Sim writes a very large trace to stdout. Route it to a file instead
    # of a pipe: when several stages run concurrently under the simulator's
    # thread pool, a pipe read end can be closed early and the CUDA process dies
    # with SIGPIPE. The LEGOSim baseline likewise gives each process a log file.
    # SIGPIPE is ignored and inherited by the child: when the simulator launches
    # stages concurrently, a child forked from its thread pool can inherit a pipe
    # whose read end is already closed, and the default SIGPIPE action would kill
    # the CUDA process before it runs.
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    log_path = workdir / "gpgpusim_stage.log"
    with open(log_path, "wb") as log_file:
        result = subprocess.run(
            ["bash", "-lc", script],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            restore_signals=False,
            check=False,
        )
    output = log_path.read_text(encoding="utf-8", errors="replace")
    if result.returncode != 0:
        sys.stderr.write(output[-4000:])
        raise RuntimeError(
            f"GPGPU-Sim CUDA execution failed with rc={result.returncode}; log: {log_path}")
    return output


def emit_stats(args, output, config_text):
    gpu_cycles_text = parse_stat(output, r"gpu_tot_sim_cycle\s*=\s*([0-9eE+.\-]+)")
    if gpu_cycles_text is None:
        sys.stderr.write(output[-4000:])
        raise RuntimeError("missing GPGPU-Sim stat: gpu_tot_sim_cycle")

    gpu_cycles = float(gpu_cycles_text)
    if not math.isfinite(gpu_cycles) or gpu_cycles <= 0:
        raise RuntimeError(f"invalid GPGPU-Sim gpu_tot_sim_cycle: {gpu_cycles_text}")
    core_clock_mhz = read_core_clock_mhz(config_text)
    duration_ns = max(1, int(round(gpu_cycles * 1000.0 / max(core_clock_mhz, 1.0))))

    dram_reads = parse_int_stat(output, r"total dram reads\s*=\s*([0-9]+)")
    dram_writes = parse_int_stat(output, r"total dram writes\s*=\s*([0-9]+)")
    dram_bytes = (dram_reads + dram_writes) * read_dram_atom_bytes(config_text)

    l2_bw_gbps = parse_float_stat(output, r"L2_BW\s*=\s*([0-9eE+.\-]+)\s*GB/Sec") * 8.0
    if l2_bw_gbps == 0.0:
        l2_bw_gbps = parse_float_stat(output, r"L2_BW\s*=\s*([0-9eE+.\-]+)\s*GB\/Sec") * 8.0

    l1_read_total = parse_int_stat(
        output, r"\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[TOTAL_ACCESS\]\s*=\s*([0-9]+)")
    l1_write_total = parse_int_stat(
        output, r"\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_W\]\[TOTAL_ACCESS\]\s*=\s*([0-9]+)")
    l1_read_hit = parse_int_stat(
        output, r"\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[HIT\]\s*=\s*([0-9]+)")
    l1_read_mshr_hit = parse_int_stat(
        output, r"\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_R\]\[MSHR_HIT\]\s*=\s*([0-9]+)")
    l1_write_hit = parse_int_stat(
        output, r"\s+Total_core_cache_stats_breakdown\[GLOBAL_ACC_W\]\[HIT\]\s*=\s*([0-9]+)")
    l1_accesses = l1_read_total + l1_write_total
    l1_hits = l1_read_hit + l1_read_mshr_hit + l1_write_hit
    l1_misses = max(0, l1_accesses - l1_hits)
    l1_miss_rate = (l1_misses / l1_accesses) if l1_accesses > 0 else 0.0

    l2_read_total = parse_int_stat(
        output, r"\s+L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[TOTAL_ACCESS\]\s*=\s*([0-9]+)")
    l2_write_total = parse_int_stat(
        output, r"\s+L2_cache_stats_breakdown\[GLOBAL_ACC_W\]\[TOTAL_ACCESS\]\s*=\s*([0-9]+)")
    l2_read_hit = parse_int_stat(
        output, r"\s+L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[HIT\]\s*=\s*([0-9]+)")
    l2_write_hit = parse_int_stat(
        output, r"\s+L2_cache_stats_breakdown\[GLOBAL_ACC_W\]\[HIT\]\s*=\s*([0-9]+)")
    l2_accesses = l2_read_total + l2_write_total
    l2_hits = l2_read_hit + l2_write_hit
    l2_misses = max(0, l2_accesses - l2_hits)
    l2_miss_rate = (l2_misses / l2_accesses) if l2_accesses > 0 else 0.0

    if l1_accesses > 0 and l2_accesses > 0:
        cache_miss_rate = max(0.0, min(1.0, 0.7 * l1_miss_rate + 0.3 * l2_miss_rate))
    elif l1_accesses > 0:
        cache_miss_rate = max(0.0, min(1.0, l1_miss_rate))
    else:
        cache_miss_rate = max(0.0, min(1.0, l2_miss_rate))

    l2_miss_bytes = l2_misses * read_l2_sector_bytes(config_text)
    mem_controller_bytes = dram_bytes if dram_bytes > 0 else l2_miss_bytes
    dram_bw_gbps = (mem_controller_bytes * 8.0) / max(duration_ns, 1)
    if dram_bw_gbps == 0.0 and l2_bw_gbps > 0.0:
        dram_bw_gbps = l2_bw_gbps

    occ = parse_stat(output, r"gpu_occupancy\s*=\s*([0-9eE+.\-%]+)")
    if not occ or not occ.endswith("%"):
        raise RuntimeError("missing GPGPU-Sim stat: gpu_occupancy")
    compute_util = max(0.0, min(1.0, float(occ[:-1]) / 100.0))

    print(f"stage_id={args.stage_id}")
    print(f"gpu_sim_cycles={int(round(gpu_cycles))}")
    print(f"duration_ns={duration_ns}")
    print(f"compute_util={compute_util}")
    print(f"dram_bw_gbps={dram_bw_gbps:.4f}")
    print(f"cache_miss_rate={cache_miss_rate:.6f}")
    print(f"dram_reads={dram_reads}")
    print(f"dram_writes={dram_writes}")
    print(f"dram_bytes={dram_bytes}")
    print(f"mem_controller_bytes={mem_controller_bytes}")
    print(f"kernel_count={count_kernel_launches(output)}")


def main():
    args = parse_args()
    root = pathlib.Path(args.gpgpusim_root).resolve()
    setup_script = pathlib.Path(args.gpgpusim_setup).resolve() if args.gpgpusim_setup else root / "setup_environment"
    workdir = pathlib.Path(args.gpu_workdir).resolve()

    if not setup_script.exists():
        raise RuntimeError(f"missing GPGPU-Sim setup script: {setup_script}")

    created_config_link = False
    config_file = None
    try:
        config_file, created_config_link = ensure_gpgpusim_config(workdir, args.config_path)
        config_text = config_file.read_text(encoding="utf-8", errors="ignore")
        output = run_gpgpusim(args, setup_script, workdir)
        try:
            emit_stats(args, output, config_text)
        except Exception as error:
            raise RuntimeError(f"{error}; log: {workdir / 'gpgpusim_stage.log'}") from error
    finally:
        if created_config_link and config_file is not None:
            try:
                config_file.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
