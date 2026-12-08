"""Shared helpers for Section 5 DSE experiment runs and result analysis."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DSE_ROOT = PROJECT_ROOT / "benchmark" / "dse"
DSE_CASES = DSE_ROOT / "cases"
DSE_TOPO = DSE_ROOT / "topologies"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dse"

BASE_WORKLOADS = {
    "qwen2_5_3b": PROJECT_ROOT / "benchmark" / "qwen2_5_3b",
    "openvla_7b": PROJECT_ROOT / "benchmark" / "openvla_7b",
}

SECTION_5_WORKLOADS = ("qwen2_5_3b", "openvla_7b")

GPU_SIM_ROOT = PROJECT_ROOT / "benchmark" / "gpu_sim"
REALISTIC_GPU_BENCHMARKS = SECTION_5_WORKLOADS

QWEN_VOCAB_SIZE = 151_936
# Qwen2.5-3B hidden size (matches generate_realistic_gpu_stages.QWEN3B).
QWEN_HIDDEN_SIZE = 2048

# Deployment-scale I/O for interconnect modeling. GPU kernels keep shortened
# sequence lengths for tractable GPGPU-Sim; transfer_bytes reflect realistic
# TensorRT/PyTorch host/device traffic (prompt KV, logits, vision pixels).
QWEN_IO_PROFILE: dict[str, dict[str, int]] = {
    "qwen2_5_3b": {
        "prompt_len": 1024,
        "num_layers": 36,
        "num_kv_heads": 2,
        "head_dim": 128,
        "hidden_size": QWEN_HIDDEN_SIZE,
    },
}

OPENVLA_IO_PROFILE: dict[str, int] = {
    "image_size": 224,
    "prompt_tokens": 32,
    "prefill_seq_len": 512,
    "decode_steps": 7,
    "d2h_action_tokens": 8,
    "num_layers": 32,
    "num_kv_heads": 32,
    "head_dim": 128,
}

# GPU kernels use shortened seq; full deployment I/O is scaled so chiplet
# transfer stays ~2–3% of parallel_total (typical LLM inference on D2D links).
TRANSFER_IO_SCALE = 0.22
# OpenVLA KV handoffs are an order of magnitude smaller for tractable PopNet runs.
OPENVLA_TRANSFER_IO_SCALE = 0.022
OPENVLA_POPNET_SIM_LENGTH = 500_000_000
QWEN_3B_POPNET_SIM_LENGTH = 800_000_000


def scaled_transfer_bytes(raw_bytes: int) -> int:
    return max(1, int(round(raw_bytes * TRANSFER_IO_SCALE)))


def openvla_scaled_transfer_bytes(raw_bytes: int) -> int:
    return max(1, int(round(raw_bytes * OPENVLA_TRANSFER_IO_SCALE)))


def qwen_kv_cache_bytes(workload: str, seq_len: int) -> int:
    profile = QWEN_IO_PROFILE[workload]
    return (
        profile["num_layers"]
        * 2
        * profile["num_kv_heads"]
        * profile["head_dim"]
        * seq_len
        * 2
    )


def qwen_logits_fp16_bytes() -> int:
    return QWEN_VOCAB_SIZE * 2


def qwen_prefill_h2d_bytes(workload: str) -> int:
    profile = QWEN_IO_PROFILE[workload]
    control = profile["prompt_len"] * 8 * 3
    raw = control + qwen_kv_cache_bytes(workload, 1)
    return scaled_transfer_bytes(raw)


def qwen_prefill_d2h_bytes(workload: str) -> int:
    profile = QWEN_IO_PROFILE[workload]
    raw = qwen_logits_fp16_bytes() + qwen_kv_cache_bytes(workload, profile["prompt_len"])
    return scaled_transfer_bytes(raw)


def qwen_decode_h2d_bytes(workload: str) -> int:
    profile = QWEN_IO_PROFILE[workload]
    past_len = profile["prompt_len"]
    attn_len = past_len + 1
    control = 8 * 3 + attn_len * 8
    raw = control + qwen_kv_cache_bytes(workload, past_len)
    return scaled_transfer_bytes(raw)


def qwen_decode_d2h_bytes(workload: str) -> int:
    profile = QWEN_IO_PROFILE[workload]
    seq_len = profile["prompt_len"] + 1
    raw = qwen_logits_fp16_bytes() + qwen_kv_cache_bytes(workload, seq_len)
    return scaled_transfer_bytes(raw)


def qwen_pipeline_activation_bytes(workload: str, *, phase: str) -> int:
    """Pipeline-parallel residual/activation handoff between consecutive GPU stages.

    Prefill sends the full prompt activation [prompt_len, hidden] fp16.
    Decode sends the new-token residual [1, hidden] fp16 (KV stays local to
    the stage that owns those layers).
    """
    profile = QWEN_IO_PROFILE[workload]
    hidden = int(profile.get("hidden_size", QWEN_HIDDEN_SIZE))
    if phase == "prefill":
        seq_len = profile["prompt_len"]
    elif phase == "decode":
        seq_len = 1
    else:
        raise ValueError(f"unknown qwen pipeline phase: {phase}")
    raw = hidden * seq_len * 2
    return scaled_transfer_bytes(raw)


def openvla_kv_cache_bytes(seq_len: int) -> int:
    profile = OPENVLA_IO_PROFILE
    return (
        profile["num_layers"]
        * 2
        * profile["num_kv_heads"]
        * profile["head_dim"]
        * seq_len
        * 2
    )


def openvla_h2d_transfer_bytes() -> int:
    profile = OPENVLA_IO_PROFILE
    img = profile["image_size"]
    tokens = profile["prompt_tokens"]
    pixel_branch = 3 * img * img * 2
    raw = 2 * pixel_branch + tokens * 8 * 2
    return openvla_scaled_transfer_bytes(raw)


def openvla_lm_head_d2h_bytes() -> int:
    # 8 int64 action tokens; D2H is small enough to keep at full byte count.
    return OPENVLA_IO_PROFILE["d2h_action_tokens"] * 8 * 2


def openvla_cross_gpu_payload_bytes(*, decode_steps_completed: int) -> int:
    seq_len = OPENVLA_IO_PROFILE["prefill_seq_len"] + decode_steps_completed
    hidden = 4096
    raw = openvla_kv_cache_bytes(seq_len) + hidden * seq_len * 2
    return openvla_scaled_transfer_bytes(raw)


def missing_gpu_binaries(base_dir: Path) -> list[str]:
    _, stages, _ = load_base_config(base_dir / "config.yaml")
    missing: list[str] = []
    for stage in stages:
        if not stage.gpu_binary:
            continue
        bin_path = base_dir / stage.gpu_binary
        if not bin_path.exists():
            missing.append(stage.gpu_binary)
    return missing


@dataclass
class StageSpec:
    id: str
    index: int
    chiplet: int
    depends_on: list[str] = field(default_factory=list)
    transfer_bytes: int = 0
    src: str = ""
    gpu_binary: str = ""
    gpu_workdir: str = ""
    gpu_args: str = ""
    extra_lines: list[str] = field(default_factory=list)


def parse_inline_list(value: str) -> list[str]:
    value = value.strip()
    if not value or value in ("[]", "~"):
        return []
    if value.startswith("["):
        value = value[1:]
    if value.endswith("]"):
        value = value[:-1]
    out: list[str] = []
    for item in value.split(","):
        item = item.strip().strip("'\"")
        if item:
            out.append(item)
    return out


def load_base_config(path: Path) -> tuple[str, list[StageSpec], str]:
    text = path.read_text(encoding="utf-8")
    name_match = re.search(r"^name:\s*(\S+)\s*$", text, re.M)
    if not name_match:
        raise ValueError(f"missing name in {path}")
    name = name_match.group(1)

    power_start = text.index("power_model:")
    chiplet_start = text.index("chiplets:")
    stages_start = text.index("stages:")
    power_model_text = text[power_start:chiplet_start].rstrip() + "\n"

    stages: list[StageSpec] = []
    current: dict[str, Any] | None = None
    extra_lines: list[str] = []
    for raw in text[stages_start:].splitlines():
        line = raw.rstrip()
        if re.match(r"^\s+- id:\s*", line):
            if current is not None:
                stages.append(_stage_from_dict(current, extra_lines))
            current = {"id": line.split(":", 1)[1].strip()}
            extra_lines = []
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("index:"):
            current["index"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("chiplet:"):
            current["chiplet"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("depends_on:"):
            current["depends_on"] = parse_inline_list(stripped.split(":", 1)[1])
        elif stripped.startswith("transfer_bytes:"):
            current["transfer_bytes"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("src:"):
            current["src"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("gpu_binary:"):
            current["gpu_binary"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("gpu_workdir:"):
            current["gpu_workdir"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("gpu_args:"):
            current["gpu_args"] = stripped.split(":", 1)[1].strip()
        elif stripped and not stripped.startswith("#"):
            extra_lines.append(line)
    if current is not None:
        stages.append(_stage_from_dict(current, extra_lines))
    return name, stages, power_model_text


def _stage_from_dict(data: dict[str, Any], extra_lines: list[str]) -> StageSpec:
    return StageSpec(
        id=data["id"],
        index=int(data["index"]),
        chiplet=int(data["chiplet"]),
        depends_on=list(data.get("depends_on", [])),
        transfer_bytes=int(data.get("transfer_bytes", 0)),
        src=str(data.get("src", "")),
        gpu_binary=str(data.get("gpu_binary", "")),
        gpu_workdir=str(data.get("gpu_workdir", "")),
        gpu_args=str(data.get("gpu_args", "")),
        extra_lines=list(extra_lines),
    )


def router_node_count(num_gpus: int) -> int:
    if num_gpus >= 5:
        return 6
    return 4 if num_gpus <= 2 else 5


def load_report(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fin:
        return json.load(fin)


def critical_path_transfer_delay_ns(report: dict[str, Any]) -> int:
    """Sum transfer_ns over edges whose endpoints are both on the critical path."""
    timeline = {item["stage"]: item for item in report.get("timeline", [])}
    total = 0
    for edge in report.get("transfers", []):
        from_stage = edge.get("from")
        to_stage = edge.get("to")
        if from_stage not in timeline or to_stage not in timeline:
            continue
        if timeline[from_stage].get("critical") and timeline[to_stage].get("critical"):
            total += int(edge.get("transfer_ns", 0))
    return total


def average_gpu_utilization(report: dict[str, Any]) -> float:
    total_ns = int(report.get("parallel_total_ns", 0))
    if total_ns <= 0:
        return 0.0
    gpu_ids = sorted(
        {
            int(item.get("id"))
            for item in report.get("chiplets", [])
            if item.get("type") == "gpu"
        }
    )
    if not gpu_ids:
        return 0.0
    busy = {chiplet_id: 0 for chiplet_id in gpu_ids}
    for item in report.get("timeline", []):
        chiplet_id = item.get("chiplet")
        if chiplet_id in busy:
            busy[chiplet_id] += int(item.get("duration_ns", 0))
    utils = [busy[chiplet_id] / total_ns for chiplet_id in gpu_ids]
    return sum(utils) / len(utils)


def total_transfer_bytes(report: dict[str, Any]) -> int:
    return sum(int(item.get("bytes", 0)) for item in report.get("transfers", []))


def total_transfer_delay_ns(report: dict[str, Any]) -> int:
    """Sum transfer_ns over all cross-chiplet edges (not only critical-path)."""
    return sum(int(item.get("transfer_ns", 0)) for item in report.get("transfers", []))


def extract_metrics(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "parallel_total_ns": int(report.get("parallel_total_ns", 0)),
        "parallel_total_ms": int(report.get("parallel_total_ns", 0)) / 1e6,
        "critical_path_transfer_delay_ns": critical_path_transfer_delay_ns(report),
        "total_transfer_delay_ns": total_transfer_delay_ns(report),
        "gpu_utilization": average_gpu_utilization(report),
        "transfer_bytes_total": total_transfer_bytes(report),
        "num_transfers": len(report.get("transfers", [])),
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    lines = ["| " + " | ".join(headers) + " |", sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
