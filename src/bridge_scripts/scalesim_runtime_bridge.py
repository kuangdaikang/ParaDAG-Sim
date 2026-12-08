#!/usr/bin/env python3
"""SCALE-Sim runtime bridge: wraps SCALE-Sim and emits key=value stats for ParaDAG-Sim.

Reads per-layer CSV reports produced by SCALE-Sim and aggregates them into
a flat key=value list on stdout that the C++ simulation engine consumes.

Output keys
-----------
  duration_ns       Total simulation time in nanoseconds
                      = total_cycles / freq_ghz
  total_cycles      Aggregate cycles across all layers (incl. prefetch)
  compute_cycles    Cycles spent in actual computation (sum of per-layer)
  stall_cycles      Cycles spent in stalls (SRAM/DRAM data waits)
  compute_util      Overall compute utilisation (0-1, averaged across layers)
  stall_ratio       stall_cycles / total_cycles
  sram_bw_gbps      Average SRAM bandwidth across all layers (Gbps)
  dram_bw_gbps      Average DRAM bandwidth across all layers (Gbps)
  layer_count       Number of layers simulated
  mapping_eff       Average mapping efficiency across all layers (0-1)

Frequency
---------
Read from the ``Frequency`` (or ``frequency``) key in the architecture .cfg
file.  Defaults to 1.0 GHz when absent.
"""

import argparse
import csv
import math
import os
import pathlib
import sys
import tempfile


# ---------------------------------------------------------------------------
# Locate SCALE-Sim (override via env var)
# ---------------------------------------------------------------------------
_SCALESIM_ROOT = os.environ.get(
    "CTP_SCALESIM_ROOT",
    str(pathlib.Path(__file__).resolve().parents[2] / "backend/SCALE-Sim"),
)
if _SCALESIM_ROOT not in sys.path:
    sys.path.insert(0, _SCALESIM_ROOT)

from scalesim.scale_sim import scalesim  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def parse_config_freq(config_path: str) -> float:
    """Extract the accelerator clock frequency (GHz) from the .cfg file.

    Looks for a ``Frequency`` or ``frequency`` top-level key.  Falls back to
    1.0 GHz.
    """
    freq_ghz = 1.0
    try:
        with open(config_path) as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("#") or stripped.startswith("["):
                    continue
                if "=" in stripped:
                    k, v = stripped.split("=", 1)
                    k = k.strip().lower()
                    if k in ("frequency",):
                        v = v.strip()
                        if "ghz" in v.lower():
                            freq_ghz = float(v.lower().replace("ghz", "").strip())
                        elif "mhz" in v.lower():
                            freq_ghz = float(v.lower().replace("mhz", "").strip()) / 1000.0
                        else:
                            freq_ghz = float(v) / 1e9  # treat as Hz
                        break
    except Exception:
        pass
    return freq_ghz


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="SCALE-Sim bridge for ParaDAG-Sim multi-chiplet simulation")
    p.add_argument("--stage-id", required=True,
                   help="Stage identifier (for labelling output)")
    p.add_argument("--topology", required=True,
                   help="Path to the layer topology CSV file")
    p.add_argument("--config", required=True,
                   help="Path to the SCALE-Sim architecture .cfg file")
    p.add_argument("--input-type", default="conv",
                   choices=["conv", "gemm"],
                   help="Type of topology input (default: conv)")
    p.add_argument("--layout", default="",
                   help="Optional inter-layer layout CSV file")
    return p.parse_args()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # ---------- validate inputs ----------
    topo_path = pathlib.Path(args.topology)
    cfg_path = pathlib.Path(args.config)
    layout_path = pathlib.Path(args.layout) if args.layout else None

    if not topo_path.exists():
        print(f"ERROR: topology file not found: {args.topology}", file=sys.stderr)
        sys.exit(1)
    if not cfg_path.exists():
        print(f"ERROR: config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)
    if layout_path is not None and not layout_path.exists():
        print(f"ERROR: layout file not found: {args.layout}", file=sys.stderr)
        sys.exit(1)

    freq_ghz = parse_config_freq(str(cfg_path))
    gemm_mode = (args.input_type == "gemm")

    # ---------- run SCALE-Sim ----------
    out_dir = tempfile.mkdtemp(prefix=f"scalesim_{args.stage_id}_")
    s = scalesim(
        save_disk_space=True,          # faster — no trace files written
        verbose=False,
        config=str(cfg_path),
        topology=str(topo_path),
        layout=str(layout_path) if layout_path else "",
        input_type_gemm=gemm_mode,
    )
    s.run_scale(top_path=out_dir)

    # SCALE-Sim writes results into  out_dir / <run_name> /
    report_dir = out_dir
    for entry in pathlib.Path(out_dir).iterdir():
        if entry.is_dir():
            report_dir = str(entry)
            break

    # ---------- parse COMPUTE_REPORT.csv ----------
    compute_csv = os.path.join(report_dir, "COMPUTE_REPORT.csv")
    total_cycles = 0       # incl. prefetch (overall_cycles)
    compute_cycles = 0     # excl. prefetch
    stall_cycles = 0
    sum_overall_util = 0.0
    sum_mapping_eff = 0.0
    sum_compute_util = 0.0
    layer_count = 0

    with open(compute_csv, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise RuntimeError(f"empty SCALE-Sim compute report: {compute_csv}")

        col_map = {}
        for idx, token in enumerate(header):
            token_clean = token.strip().lower().replace(" ", "_")
            if "total_cycles" in token_clean and "prefetch" not in token_clean:
                col_map["total_cycles"] = idx
            elif "total_cycles" in token_clean and "prefetch" in token_clean:
                col_map["overall_cycles"] = idx
            elif "stall" in token_clean:
                col_map["stall_cycles"] = idx
            elif "overall_util" in token_clean:
                col_map["overall_util"] = idx
            elif "mapping_eff" in token_clean:
                col_map["mapping_eff"] = idx
            elif "compute_util" in token_clean:
                col_map["compute_util"] = idx

        # Positional defaults match SCALE-Sim's fixed non-sparse report format.
        names = ("overall_cycles", "total_cycles", "stall_cycles",
                 "overall_util", "mapping_eff", "compute_util")
        indices = [col_map.get(name, idx) for idx, name in enumerate(names, 1)]
        for row in reader:
            if not row:
                continue
            try:
                values = [float(row[idx]) for idx in indices]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("non-finite statistic")
                overall, total, stall = (int(value) for value in values[:3])
                ou, me, cu = values[3:]
            except (ValueError, IndexError) as error:
                raise RuntimeError(f"invalid SCALE-Sim statistics in {compute_csv}: {row}") from error
            layer_count += 1
            total_cycles += overall
            compute_cycles += total
            stall_cycles += stall
            sum_overall_util += ou
            sum_mapping_eff += me
            sum_compute_util += cu

    if layer_count == 0 or total_cycles <= 0:
        raise RuntimeError(f"missing layer/cycle statistics in {compute_csv}")

    # ---------- parse BANDWIDTH_REPORT.csv ----------
    bw_csv = os.path.join(report_dir, "BANDWIDTH_REPORT.csv")
    sum_sram_bw = 0.0
    sum_dram_bw = 0.0
    bw_layer_count = 0

    with open(bw_csv, newline="") as fh:
        reader = csv.reader(fh)
        if not next(reader, None):
            raise RuntimeError(f"empty SCALE-Sim bandwidth report: {bw_csv}")
        # Non-sparse report: LayerID, three SRAM BWs, three DRAM BWs.
        for row in reader:
            if not row:
                continue
            try:
                values = [float(row[idx]) for idx in range(1, 7)]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("non-finite statistic")
            except (ValueError, IndexError) as error:
                raise RuntimeError(f"invalid SCALE-Sim statistics in {bw_csv}: {row}") from error
            bw_layer_count += 1
            sum_sram_bw += sum(values[:3])
            sum_dram_bw += sum(values[3:])
    if bw_layer_count != layer_count:
        raise RuntimeError(f"incomplete layer bandwidth statistics in {bw_csv}")

    # ---------- aggregate ----------
    n_layers = max(layer_count, 1)
    avg_overall_util = sum_overall_util / n_layers   # in %
    avg_compute_util = sum_compute_util / n_layers   # in %
    avg_mapping_eff  = sum_mapping_eff / n_layers    # in %
    stall_ratio = stall_cycles / max(1, total_cycles)

    # duration_ns: cycles → ns using accelerator frequency
    duration_ns = int(total_cycles / freq_ghz)

    # Bandwidth: words/cycle → Gbps
    # Default word size = 2 B (FP16 / BF16).  Override via CTP_SCALESIM_WORD_BYTES.
    word_bytes = int(os.environ.get("CTP_SCALESIM_WORD_BYTES", "2"))
    bw_n_layers = max(bw_layer_count, 1)
    sram_bw_gbps = (sum_sram_bw * word_bytes * 8 * freq_ghz) / bw_n_layers / 1e9
    dram_bw_gbps = (sum_dram_bw * word_bytes * 8 * freq_ghz) / bw_n_layers / 1e9

    # ---------- emit key=value ----------
    print(f"duration_ns={duration_ns}")
    print(f"total_cycles={total_cycles}")
    print(f"compute_cycles={compute_cycles}")
    print(f"stall_cycles={stall_cycles}")
    print(f"compute_util={avg_compute_util / 100.0:.6f}")
    print(f"stall_ratio={stall_ratio:.6f}")
    print(f"sram_bw_gbps={sram_bw_gbps:.3f}")
    print(f"dram_bw_gbps={dram_bw_gbps:.3f}")
    print(f"layer_count={layer_count}")
    print(f"mapping_eff={avg_mapping_eff / 100.0:.6f}")


if __name__ == "__main__":
    main()
