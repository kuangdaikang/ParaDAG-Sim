#!/usr/bin/env python3
"""Execute a stage binary natively (no timing simulator) and emit key=value stats.

Some chiplets in the official LEGOSim workloads are not backed by a timing
simulator: their programs run natively on the host and only participate in the
inter-chiplet synchronization APIs. This bridge reproduces that treatment so a
stage can reuse the same binary as the LEGOSim baseline.

``--duration-mode`` selects how the local cost is reported:

* ``zero``  -- report a negligible duration. This matches the official LEGOSim
  workloads, where a native chiplet program feeds the timestamp returned by one
  synchronization call straight into the next one, so its local compute
  contributes no simulated time (e.g. ``dsa.cpp`` reads at cycle 13778802 and
  writes at cycle 13778802 with a matrix multiply in between).
* ``wall``  -- use the measured native execution time as the stage duration.
"""

import argparse
import pathlib
import shlex
import subprocess
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a stage binary natively without a timing simulator.")
    parser.add_argument("--stage-id", required=True, help="Stage identifier")
    parser.add_argument("--binary", required=True, help="Executable to run")
    parser.add_argument("--args", default="", help="Optional executable arguments")
    parser.add_argument("--workdir", default="", help="Working directory (default: alongside binary)")
    parser.add_argument("--duration-mode", choices=["zero", "wall"], default="zero",
                        help="Report no local cost (zero, LEGOSim convention) or measured native time (wall)")
    return parser.parse_args()


def main():
    args = parse_args()
    executable = pathlib.Path(args.binary).resolve()
    if not executable.exists():
        raise RuntimeError(f"missing executable: {executable}")
    workdir = pathlib.Path(args.workdir).resolve() if args.workdir else executable.parent
    workdir.mkdir(parents=True, exist_ok=True)

    argv = [str(executable)] + shlex.split(args.args)
    start = time.perf_counter()
    result = subprocess.run(
        argv,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    elapsed_s = time.perf_counter() - start
    if result.returncode != 0:
        sys.stderr.write(result.stdout.decode("utf-8", errors="replace"))
        sys.stderr.write(result.stderr.decode("utf-8", errors="replace"))
        raise RuntimeError(f"native execution failed with rc={result.returncode}")

    duration_ns = 1 if args.duration_mode == "zero" else max(1, int(round(elapsed_s * 1e9)))

    print(f"stage_id={args.stage_id}")
    print(f"duration_ns={duration_ns}")
    print(f"native_wall_s={elapsed_s:.6f}")
    print(f"duration_mode={args.duration_mode}")
    print("util_hint=0.0")


if __name__ == "__main__":
    main()
