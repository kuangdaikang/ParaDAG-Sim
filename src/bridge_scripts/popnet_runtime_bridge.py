#!/usr/bin/env python3
"""Run PopNet for all inter-chiplet transfers and emit key=value results."""
import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
from collections import defaultdict


DEFAULT_POPNET_CANDIDATES = [
    os.environ.get("CTP_POPNET_BIN", str(pathlib.Path(__file__).resolve().parents[2] / "backend/popnet_chiplet/build/popnet")),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PopNet from a JSON request and print refined transfer latencies.")
    parser.add_argument("--request-json", required=True, help="Path to bridge request JSON")
    return parser.parse_args()


def parse_delay_line(line, cube_number):
    parts = line.split()
    expect = 2 * cube_number + 2
    if len(parts) != expect:
        raise RuntimeError(f"invalid PopNet delay record: {line}")

    start_cycle = int(parts[0])
    src = tuple(int(parts[i]) for i in range(1, 1 + cube_number))
    dst = tuple(int(parts[i]) for i in range(1 + cube_number, 1 + 2 * cube_number))
    delay_cycles = float(parts[-1])
    if start_cycle < 0 or not math.isfinite(delay_cycles) or delay_cycles <= 0.0:
        raise RuntimeError(f"invalid PopNet delay record: {line}")
    return {
        "start_cycle": start_cycle,
        "src": src,
        "dst": dst,
        "delay_cycles": delay_cycles,
        "used": False,
    }


def load_request(path):
    with open(path, "r", encoding="utf-8") as fin:
        return json.load(fin)


def read_topology_edge_weight(topology_file):
    if not topology_file:
        return 20000
    path = pathlib.Path(topology_file)
    if not path.exists():
        return 20000
    match = re.search(r"edge\[weight=(\d+)\]", path.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else 20000


def estimate_transfer_delay_cycles(bytes_val, flit_size_f, edge_weight):
    """Conservative PopNet cycle estimate for one transfer.

    Calibrated against Qwen DSE runs with flit_size_F=8 and edge weight=20000,
    where ~2.8MB payloads land near 7.4e7 cycles end-to-end.
    """
    bytes_per_flit = max(1, flit_size_f * 8)
    flits = max(1, math.ceil(int(bytes_val) / bytes_per_flit))
    cycles_per_flit = max(64, int(round(edge_weight / 10.0)))
    return flits * cycles_per_flit


def estimate_required_sim_length(transfers, flit_size_f, edge_weight):
    """Upper-bound PopNet -T from inject times and serialized source egress."""
    by_source = defaultdict(list)
    max_inject_cycle = 0
    for tr in transfers:
        inject_cycle = tr["inject_cycle"]
        delay_cycles = estimate_transfer_delay_cycles(
            int(tr["bytes"]), flit_size_f, edge_weight
        )
        by_source[int(tr["from_chiplet"])].append((inject_cycle, delay_cycles))
        max_inject_cycle = max(max_inject_cycle, inject_cycle)

    max_end_cycle = max_inject_cycle
    for items in by_source.values():
        items.sort(key=lambda item: item[0])
        egress_free_cycle = 0
        for inject_cycle, delay_cycles in items:
            start_cycle = max(inject_cycle, egress_free_cycle)
            max_end_cycle = max(max_end_cycle, start_cycle + delay_cycles)
            egress_free_cycle = start_cycle + delay_cycles

    return int(max_end_cycle * 1.1) + 10_000_000


def main():
    args = parse_args()
    request = load_request(args.request_json)
    if request.get("mode") != "popnet":
        raise RuntimeError("interconnect.mode must be popnet")

    cube_number = int(request["cube_number"])
    if cube_number < 1:
        raise RuntimeError("cube_number must be >= 1")

    noc_freq_ghz = float(request["noc_freq_ghz"])
    if not math.isfinite(noc_freq_ghz) or noc_freq_ghz <= 0.0:
        raise RuntimeError("noc_freq_ghz must be > 0")

    topology_file = request.get("topology_file", "")
    routing_alg = int(request["routing_alg"])
    if routing_alg in (4, 5):
        if not topology_file:
            raise RuntimeError("topology_file is required for graph routing")
        if not pathlib.Path(topology_file).exists():
            raise RuntimeError(f"topology_file not found: {topology_file}")

    work_dir = pathlib.Path(request["work_dir"]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    flit_size_f = int(request["flit_size_F"])
    if flit_size_f < 1:
        raise RuntimeError("flit_size_F must be >= 1 (64-bit words per flit)")
    bytes_per_flit = flit_size_f * 8
    transfers = request["transfers"]
    chiplet_nodes = {
        int(key): tuple(value)
        for key, value in request["chiplet_nodes"].items()
    }

    if not transfers:
        print("transfer_count=0")
        return

    trace_path = work_dir / "ctp_interconnect.trace"
    delay_name = request.get("delay_output", "") or "delayInfo.txt"
    delay_path = work_dir / delay_name
    if delay_path.exists():
        delay_path.unlink()

    trace_lines = []
    used_trace_keys = set()
    for tr in transfers:
        from_chiplet = int(tr["from_chiplet"])
        to_chiplet = int(tr["to_chiplet"])
        if from_chiplet not in chiplet_nodes or to_chiplet not in chiplet_nodes:
            raise RuntimeError(
                f"missing chiplet_N entry for transfer {tr['from_stage']} -> {tr['to_stage']}"
            )
        src = chiplet_nodes[from_chiplet]
        dst = chiplet_nodes[to_chiplet]
        if len(src) != cube_number or len(dst) != cube_number:
            raise RuntimeError("chiplet_N coordinates must match cube_number")

        producer_end_ns = int(tr["producer_end_ns"])
        inject_cycle = math.ceil(producer_end_ns * noc_freq_ghz)
        # delayInfo identifies packets only by request cycle and endpoints.
        # Shift only colliding keys; never inject before production finishes.
        while (inject_cycle, src, dst) in used_trace_keys:
            inject_cycle += 1
        used_trace_keys.add((inject_cycle, src, dst))
        flits = max(1, (int(tr["bytes"]) + bytes_per_flit - 1) // bytes_per_flit)
        tr["inject_cycle"] = inject_cycle
        trace_lines.append((inject_cycle, (*src, *dst, flits)))

    with open(trace_path, "w", encoding="utf-8") as fout:
        for inject_cycle, fields in sorted(trace_lines, key=lambda item: item[0]):
            fout.write(" ".join(map(str, (inject_cycle, *fields))) + "\n")

    configured_sim_length = int(request["sim_length"])
    edge_weight = read_topology_edge_weight(topology_file)
    required_sim_length = estimate_required_sim_length(
        transfers, flit_size_f, edge_weight
    )
    # PopNet -T must cover the last packet delivery, not just the last inject time.
    sim_length = max(configured_sim_length, required_sim_length)

    popnet_bin = request.get("popnet_binary") or DEFAULT_POPNET_CANDIDATES[0]
    command = [
        popnet_bin,
        "-A", str(request["ary_number"]),
        "-c", str(cube_number),
        "-V", str(request["virtual_channels"]),
        "-B", str(request["buffer_size"]),
        "-O", str(request["outbuffer_size"]),
        "-F", str(request["flit_size_F"]),
        "-L", str(request["link_length"]),
        "-T", str(sim_length),
        "-r", "1",
        "-I", trace_path.name,
        "-R", str(routing_alg),
        "-D", delay_name,
    ]
    if routing_alg in (4, 5):
        command.extend(["-G", str(pathlib.Path(topology_file).resolve())])

    result = subprocess.run(
        command,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    with open(work_dir / "popnet.log", "a", encoding="utf-8") as log:
        log.write(result.stdout)
        log.write(result.stderr)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(
            f"popnet failed with rc={result.returncode}; command={command}; "
            f"log={work_dir / 'popnet.log'}")

    if not delay_path.exists():
        raise RuntimeError(f"PopNet did not produce delay file: {delay_path}")

    delay_records = []
    with open(delay_path, "r", encoding="utf-8", errors="ignore") as fin:
        for raw in fin:
            line = raw.strip()
            if not line:
                continue
            delay_records.append(parse_delay_line(line, cube_number))

    print(f"transfer_count={len(transfers)}")
    for idx, tr in enumerate(transfers):
        src = tuple(chiplet_nodes[int(tr["from_chiplet"])])
        dst = tuple(chiplet_nodes[int(tr["to_chiplet"])])
        inject_cycle = int(tr["inject_cycle"])

        matched = None
        for record in delay_records:
            if record["used"]:
                continue
            if record["start_cycle"] != inject_cycle:
                continue
            if record["src"] != src or record["dst"] != dst:
                continue
            matched = record
            record["used"] = True
            break

        if matched is None:
            raise RuntimeError(
                f"failed to match PopNet delay for {tr['from_stage']} -> {tr['to_stage']} "
                f"(inject_cycle={inject_cycle})"
            )

        inject_time_ns = inject_cycle / noc_freq_ghz
        delay_ns = matched["delay_cycles"] / noc_freq_ghz
        # PopNet records tail arrival minus the requested injection cycle. The
        # final DAG edge also includes quantization/key-disambiguation waiting.
        transfer_ns = math.ceil((inject_cycle + matched["delay_cycles"]) / noc_freq_ghz) \
            - int(tr["producer_end_ns"])
        print(f"transfer_{idx}_from={tr['from_stage']}")
        print(f"transfer_{idx}_to={tr['to_stage']}")
        print(f"transfer_{idx}_inject_cycle={inject_cycle}")
        print(f"transfer_{idx}_inject_time_ns={inject_time_ns:.17g}")
        print(f"transfer_{idx}_delay_cycles={matched['delay_cycles']:.17g}")
        print(f"transfer_{idx}_delay_ns={delay_ns:.17g}")
        print(f"transfer_{idx}_transfer_ns={transfer_ns}")


if __name__ == "__main__":
    main()
