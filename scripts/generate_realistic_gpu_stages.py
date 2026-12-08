#!/usr/bin/env python3
"""Generate realistic per-stage CUDA sources for Qwen/OpenVLA GPU benchmarks.

Each stage is an independent .cu file that executes structurally faithful
transformer/vision operators compatible with GPGPU-Sim (no cuBLAS/cuDNN).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dse.dse_common import (  # noqa: E402
    GPU_SIM_ROOT,
    OPENVLA_POPNET_SIM_LENGTH,
    OPENVLA_TRANSFER_IO_SCALE,
    QWEN_3B_POPNET_SIM_LENGTH,
    REALISTIC_GPU_BENCHMARKS,
    TRANSFER_IO_SCALE,
    openvla_h2d_transfer_bytes,
    openvla_lm_head_d2h_bytes,
    qwen_decode_d2h_bytes,
    qwen_decode_h2d_bytes,
    qwen_prefill_d2h_bytes,
    qwen_prefill_h2d_bytes,
    QWEN_IO_PROFILE,
    OPENVLA_IO_PROFILE,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = ROOT / "benchmark"
GPU_SIM = GPU_SIM_ROOT
ORIN = ROOT / "benchmark_orin"
GPU_NVCCFLAGS_LINE = (
    "GPU_NVCCFLAGS ?= -O2 -std=c++17 -gencode arch=compute_86,code=compute_86 "
    "-cudart=none -Igpu -I../gpu_sim"
)

QWEN05 = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_heads": 14,
    "num_kv_heads": 2,
    "head_dim": 64,
    "vocab_size": 151936,
    "num_layers": 24,
    "rms_eps": 1e-6,
    "prefill_past_len": 1,
    "prefill_attn_len": 2,
    "decode_past_len": 2,
    "decode_attn_len": 3,
    "layer_groups": (8, 8, 8),
}

QWEN3B = {
    "hidden_size": 2048,
    "intermediate_size": 11008,
    "num_heads": 16,
    "num_kv_heads": 2,
    "head_dim": 128,
    "vocab_size": 151936,
    "num_layers": 36,
    "rms_eps": 1e-6,
    "prefill_past_len": 1,
    "prefill_attn_len": 2,
    "decode_past_len": 2,
    "decode_attn_len": 3,
    "layer_groups": (12, 12, 12),
}

OPENVLA_VISION = {
    # I/O-only scale for tractable GPGPU-Sim runtime; ViT block count / hidden unchanged.
    "image_size": 28,
    "patch_size": 14,
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_heads": 16,
    "dinov2_blocks": 6,
    "siglip_blocks": 6,
}

OPENVLA_LLAMA = {
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_heads": 32,
    "num_kv_heads": 32,
    "head_dim": 128,
    "vocab_size": 32000,
    "num_layers": 32,
    "rms_eps": 1e-5,
    "prefill_seq_len": 4,
    "decode_steps": 7,
    "layer_groups": (8, 8, 8, 8),
}

# CPU-side I/O aligned with GPU prefill (H2D sizing in config transfer_bytes).
OPENVLA_CPU = {
    "image_size": 28,
    "prompt_tokens": 4,
    "d2h_action_tokens": 8,
}


def openvla_num_patches() -> int:
    patch = OPENVLA_VISION["patch_size"]
    size = OPENVLA_VISION["image_size"]
    if size % patch != 0:
        raise ValueError(f"image_size {size} must be divisible by patch_size {patch}")
    return (size // patch) ** 2


def openvla_gpu_stage_ids() -> list[str]:
    groups = OPENVLA_LLAMA["layer_groups"]
    prefill = [
        "gpu_prefill_vision_dinov2",
        "gpu_prefill_vision_siglip",
        "gpu_prefill_projector_fusion",
    ]
    prefill.extend(f"gpu_prefill_decoder_g{i}" for i in range(len(groups)))
    prefill.append("gpu_prefill_lm_head")
    decode: list[str] = []
    for step in range(1, OPENVLA_LLAMA["decode_steps"] + 1):
        decode.append(f"gpu_decode{step}_bootstrap")
        decode.extend(f"gpu_decode{step}_decoder_g{i}" for i in range(len(groups)))
        decode.append(f"gpu_decode{step}_lm_head")
    return prefill + decode


def openvla_d2h_transfer_bytes() -> int:
    return openvla_lm_head_d2h_bytes()


def write_qwen_config_yaml(name: str) -> None:
    bench_dir = BENCHMARK_ROOT / name
    config_path = bench_dir / "config.yaml"
    raw = config_path.read_text(encoding="utf-8")
    if "stages:" not in raw:
        raise ValueError(f"unexpected config layout in {config_path}")
    prefix = raw.split("stages:", 1)[0].rstrip() + "\n\n"
    if name == "qwen2_5_3b":
        prefix = re.sub(
            r"(\n  sim_length: )\d+",
            f"\\g<1>{QWEN_3B_POPNET_SIM_LENGTH}",
            prefix,
            count=1,
        )

    prompt = QWEN_IO_PROFILE[name]["prompt_len"]
    h2d = qwen_prefill_h2d_bytes(name)
    d2h_pre = qwen_prefill_d2h_bytes(name)
    h2d_dec = qwen_decode_h2d_bytes(name)
    d2h_dec = qwen_decode_d2h_bytes(name)
    prefill_parallel = True
    prefill_ids = [
        "gpu_prefill_bootstrap",
        "gpu_prefill_decoder_g0",
        "gpu_prefill_decoder_g1",
        "gpu_prefill_decoder_g2",
        "gpu_prefill_logits_tail",
    ]
    decode_ids = [
        "gpu_decode_bootstrap",
        "gpu_decode_decoder_g0",
        "gpu_decode_decoder_g1",
        "gpu_decode_decoder_g2",
        "gpu_decode_logits_tail",
    ]

    lines = [
        "stages:",
        f"  # I/O: deployment prompt_len={prompt}, scaled x{TRANSFER_IO_SCALE} for ~2-3% xfer share;",
        "  # GPU kernels still use shortened seq for GPGPU-Sim tractability.",
        "  - id: cpu_prompt_tokenize",
        "    index: 1",
        "    chiplet: 1",
        "    src: cpu/1.cpp",
        "    transfer_bytes: 0",
        "    depends_on: []",
        "",
        "  - id: cpu_prefill_host_setup",
        "    index: 2",
        "    chiplet: 1",
        "    src: cpu/2.cpp",
        f"    # H2D: int64 control ({prompt} tokens) + fp16 past KV at past_len=1.",
        f"    transfer_bytes: {h2d}",
        "    depends_on: [cpu_prompt_tokenize]",
        "",
    ]

    if prefill_parallel:
        lines.append("  # Prefill GPU: fully parallel after cpu_prefill_host_setup.")
    else:
        lines.append("  # Prefill GPU: serial chain.")
    lines.append("")

    idx = 3
    prev = "cpu_prefill_host_setup"
    for sid in prefill_ids:
        dep = "cpu_prefill_host_setup" if prefill_parallel else prev
        tb = d2h_pre if sid == "gpu_prefill_logits_tail" else 0
        comment = ""
        if sid == "gpu_prefill_logits_tail":
            comment = f"    # D2H: fp16 logits + fp16 KV at prompt_len={prompt} (scaled).\n"
        lines.extend([
            f"  - id: {sid}",
            f"    index: {idx}",
            "    chiplet: 2",
            f"    gpu_binary: build/{sid}_gpu",
            "    gpu_workdir: build",
            f'    gpu_args: "--stage {sid}"',
            f"    transfer_bytes: {tb}",
        ])
        if comment:
            lines.insert(-1, comment.rstrip())
        lines.append(f"    depends_on: [{dep}]")
        lines.append("")
        idx += 1
        if not prefill_parallel:
            prev = sid

    prefill_barrier = prefill_ids if prefill_parallel else ["gpu_prefill_logits_tail"]
    decode_idx = idx
    lines.extend([
        "  - id: cpu_decode_control",
        f"    index: {decode_idx}",
        "    chiplet: 1",
        "    src: cpu/3.cpp",
        f"    # H2D: sampled token/mask + fp16 KV at past_len={prompt} (scaled).",
        f"    transfer_bytes: {h2d_dec}",
        f"    depends_on: [{', '.join(prefill_barrier)}]",
        "",
        "  # Decode GPU: fully parallel after cpu_decode_control.",
        "",
    ])
    idx = decode_idx + 1

    for sid in decode_ids:
        tb = d2h_dec if sid == "gpu_decode_logits_tail" else 0
        block = [
            f"  - id: {sid}",
            f"    index: {idx}",
            "    chiplet: 2",
            f"    gpu_binary: build/{sid}_gpu",
            "    gpu_workdir: build",
            f'    gpu_args: "--stage {sid}"',
            f"    transfer_bytes: {tb}",
            "    depends_on: [cpu_decode_control]",
            "",
        ]
        if sid == "gpu_decode_logits_tail":
            block.insert(-2, f"    # D2H: fp16 logits + fp16 KV at seq_len={prompt + 1} (scaled).")
        lines.extend(block)
        idx += 1

    lines.extend([
        "  - id: cpu_detokenize",
        f"    index: {idx}",
        "    chiplet: 1",
        "    src: cpu/4.cpp",
        "    transfer_bytes: 0",
        f"    depends_on: [{', '.join(decode_ids)}]",
        "",
    ])
    config_path.write_text(prefix + "\n".join(lines), encoding="utf-8")


def qwen_cu(stage_id: str, cfg: dict, *, kind: str, phase: str, layer_start: int, layer_count: int,
            past_len: int, attn_len: int, work_repeat: int = 1) -> str:
    kind_map = {
        "bootstrap": "qwen2::StageKind::kBootstrap",
        "decoder": "qwen2::StageKind::kDecoder",
        "logits": "qwen2::StageKind::kLogits",
    }
    phase_map = {"prefill": "qwen2::Phase::kPrefill", "decode": "qwen2::Phase::kDecode"}
    token_id = 1000 if phase == "prefill" else 1001
    position_id = past_len
    return textwrap.dedent(
        f"""\
        // Realistic Qwen2 GPU stage for GPGPU-Sim.
        // Mirrors TensorRT infer_step operator mix from benchmark_orin (embedding / decoder / LM head).
        #include "qwen2_kernels.cuh"

        int main() {{
            const qwen2::ModelConfig cfg = {{
                {cfg["hidden_size"]},
                {cfg["intermediate_size"]},
                {cfg["num_heads"]},
                {cfg["num_kv_heads"]},
                {cfg["head_dim"]},
                {cfg["vocab_size"]},
                {cfg["num_layers"]},
                {cfg["rms_eps"]}f,
            }};
            const qwen2::StagePlan plan = {{
                "{stage_id}",
                {kind_map[kind]},
                {phase_map[phase]},
                {layer_start},
                {layer_count},
                {attn_len},
                {past_len},
                {token_id},
                {position_id},
                {work_repeat},
            }};
            qwen2::run_stage(cfg, plan);
            std::printf("stage_id=%s\\n", plan.stage_id);
            return 0;
        }}
        """
    )


def openvla_cu(stage_id: str, *, kind: str, block_start: int, block_count: int, seq_len: int,
               past_len: int, work_repeat: int = 1) -> str:
    kind_map = {
        "vision_dino": "openvla::StageKind::kVision",
        "vision_siglip": "openvla::StageKind::kVision",
        "projector": "openvla::StageKind::kProjector",
        "fusion": "openvla::StageKind::kFusion",
        "bootstrap": "openvla::StageKind::kBootstrap",
        "decoder": "openvla::StageKind::kDecoder",
        "lm_head": "openvla::StageKind::kLmHead",
    }
    vcfg = OPENVLA_VISION
    blocks = vcfg["dinov2_blocks"] if "dinov2" in stage_id else vcfg["siglip_blocks"]
    if kind == "vision_dino":
        block_count = blocks
    elif kind == "vision_siglip":
        block_count = blocks
    token_id = 32000
    position_id = past_len
    return textwrap.dedent(
        f"""\
        // Realistic OpenVLA GPU stage for GPGPU-Sim.
        // Maps to PyTorch OpenVLA prefill/decode path in benchmark_orin/run_openvla_latency.py.
        #include "openvla_kernels.cuh"

        int main() {{
            const openvla::VisionConfig vcfg = {{
                {vcfg["image_size"]},
                {vcfg["patch_size"]},
                {vcfg["hidden_size"]},
                {vcfg["intermediate_size"]},
                {vcfg["num_heads"]},
                {block_count},
            }};
            const openvla::LlamaConfig lcfg = {{
                {OPENVLA_LLAMA["hidden_size"]},
                {OPENVLA_LLAMA["intermediate_size"]},
                {OPENVLA_LLAMA["num_heads"]},
                {OPENVLA_LLAMA["num_kv_heads"]},
                {OPENVLA_LLAMA["head_dim"]},
                {OPENVLA_LLAMA["vocab_size"]},
                {OPENVLA_LLAMA["num_layers"]},
                {OPENVLA_LLAMA["rms_eps"]}f,
            }};
            const openvla::StagePlan plan = {{
                "{stage_id}",
                {kind_map[kind]},
                {block_start},
                {block_count},
                {seq_len},
                {past_len},
                {token_id},
                {position_id},
                {work_repeat},
            }};
            openvla::run_stage(vcfg, lcfg, plan);
            std::printf("stage_id=%s\\n", plan.stage_id);
            return 0;
        }}
        """
    )


def write_qwen_benchmark(name: str, cfg: dict) -> list[str]:
    gpu_dir = BENCHMARK_ROOT / name / "gpu"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    groups = cfg["layer_groups"]
    starts = [0]
    for g in groups[:-1]:
        starts.append(starts[-1] + g)
    written: list[str] = []

    stages = [
        ("gpu_prefill_bootstrap", "bootstrap", "prefill", 0, 0),
        ("gpu_prefill_decoder_g0", "decoder", "prefill", starts[0], groups[0]),
        ("gpu_prefill_decoder_g1", "decoder", "prefill", starts[1], groups[1]),
        ("gpu_prefill_decoder_g2", "decoder", "prefill", starts[2], groups[2]),
        ("gpu_prefill_logits_tail", "logits", "prefill", 0, 0),
        ("gpu_decode_bootstrap", "bootstrap", "decode", 0, 0),
        ("gpu_decode_decoder_g0", "decoder", "decode", starts[0], groups[0]),
        ("gpu_decode_decoder_g1", "decoder", "decode", starts[1], groups[1]),
        ("gpu_decode_decoder_g2", "decoder", "decode", starts[2], groups[2]),
        ("gpu_decode_logits_tail", "logits", "decode", 0, 0),
    ]
    for stage_id, kind, phase, layer_start, layer_count in stages:
        past = cfg["prefill_past_len"] if phase == "prefill" else cfg["decode_past_len"]
        attn = cfg["prefill_attn_len"] if phase == "prefill" else cfg["decode_attn_len"]
        path = gpu_dir / f"{stage_id}.cu"
        path.write_text(qwen_cu(stage_id, cfg, kind=kind, phase=phase, layer_start=layer_start,
                                layer_count=layer_count, past_len=past, attn_len=attn),
                        encoding="utf-8")
        written.append(str(path.relative_to(ROOT)))
    return written


def write_openvla_benchmark() -> list[str]:
    gpu_dir = BENCHMARK_ROOT / "openvla_7b" / "gpu"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    groups = OPENVLA_LLAMA["layer_groups"]
    starts = [0]
    for g in groups[:-1]:
        starts.append(starts[-1] + g)
    prefill_past = OPENVLA_LLAMA["prefill_seq_len"]
    decode_steps = OPENVLA_LLAMA["decode_steps"]
    num_patches = openvla_num_patches()

    prefill_sim_seq = min(prefill_past, 32)
    prefill_repeat = max(1, (prefill_past + prefill_sim_seq - 1) // prefill_sim_seq)

    prefill = [
        ("gpu_prefill_vision_dinov2", "vision_dino", 0, 0, num_patches, 0, 1),
        ("gpu_prefill_vision_siglip", "vision_siglip", 0, 0, num_patches, 0, 1),
        ("gpu_prefill_projector_fusion", "fusion", 0, 0, prefill_sim_seq, 0, 1),
    ]
    for i, count in enumerate(groups):
        prefill.append((f"gpu_prefill_decoder_g{i}", "decoder", starts[i], count,
                        prefill_sim_seq, 0, prefill_repeat))
    prefill.append(("gpu_prefill_lm_head", "lm_head", 0, 0, prefill_sim_seq, 0, 1))

    stage_specs: list[tuple] = list(prefill)
    for step in range(1, decode_steps + 1):
        past = prefill_past + (step - 1)
        decode = [
            (f"gpu_decode{step}_bootstrap", "bootstrap", 0, 0, 1, past, 1),
        ]
        for i, count in enumerate(groups):
            decode.append((f"gpu_decode{step}_decoder_g{i}", "decoder", starts[i], count,
                           past + 1, past, 1))
        decode.append((f"gpu_decode{step}_lm_head", "lm_head", 0, 0, past + 1, past, 1))
        stage_specs.extend(decode)

    expected = {f"{sid}.cu" for sid, *_ in stage_specs}
    for stale in gpu_dir.glob("*.cu"):
        if stale.name not in expected:
            stale.unlink()

    for stage_id, kind, bstart, bcount, seq_len, past_len, work_repeat in stage_specs:
        path = gpu_dir / f"{stage_id}.cu"
        path.write_text(openvla_cu(stage_id, kind=kind, block_start=bstart, block_count=bcount,
                                   seq_len=seq_len, past_len=past_len, work_repeat=work_repeat),
                        encoding="utf-8")
        written.append(str(path.relative_to(ROOT)))
    return written


def write_openvla_makefile() -> None:
    bench_dir = BENCHMARK_ROOT / "openvla_7b"
    gpu_targets = "\n".join(
        f"\t$(BUILD)/{sid}_gpu \\" for sid in openvla_gpu_stage_ids()
    ).rstrip(" \\")
    img = OPENVLA_CPU["image_size"]
    seq = OPENVLA_LLAMA["prefill_seq_len"]
    decode = OPENVLA_LLAMA["decode_steps"]
    lines = [
        "BUILD    = build",
        "",
        "# Match power_model.cpu.num_cores in config.yaml (threads spawned at runtime).",
        "CTP_CPU_THREADS ?= 12",
        "# OpenVLA-only: min loop iterations per pthread context (larger => fewer workers; eases gem5 SE).",
        "CTP_CPU_MIN_ITERS_PER_THREAD ?= 4096",
        "",
        "CPU_CXX      := aarch64-linux-gnu-g++",
        "CPU_CXXFLAGS := -O2 -std=c++17 -static -no-pie -pthread "
        "-DCTP_CPU_THREADS=$(CTP_CPU_THREADS) -DCTP_CPU_MIN_ITERS_PER_THREAD=$(CTP_CPU_MIN_ITERS_PER_THREAD)",
        "CPU_LDFLAGS  := -lm -static -pthread \\",
        "                -Wl,--whole-archive -lpthread -Wl,--no-whole-archive \\",
        "                -static-libstdc++ -static-libgcc",
        "",
        "CUDA_INSTALL_PATH ?= /usr/local/cuda",
        "GPU_NVCC      ?= $(CUDA_INSTALL_PATH)/bin/nvcc",
        "PARADAG_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)",
        "GPGPUSIM_CONFIG ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/configs/tested-cfgs/SM86_RTX3070/gpgpusim.config",
        "GPGPUSIM_LIBDIR ?= $(PARADAG_ROOT)/backend/gpgpu-sim_distribution/lib/gcc-13.3.0/cuda-12080/release",
        "GPGPUSIM_LIBCUDART ?= $(GPGPUSIM_LIBDIR)/libcudart.so",
        "GPU_NVCCFLAGS ?= -O2 -std=c++17 -gencode arch=compute_86,code=compute_86 -cudart=none -Igpu -I../gpu_sim",
        "GPU_LDFLAGS   ?= -L$(GPGPUSIM_LIBDIR) -lcudart",
        "",
        "CPU_TARGETS = \\",
        "\t$(BUILD)/cpu_image_preprocess_cpu \\",
        "\t$(BUILD)/cpu_prompt_tokenize_cpu \\",
        "\t$(BUILD)/cpu_prefill_host_setup_cpu \\",
        "\t$(BUILD)/cpu_action_detokenize_cpu",
        "",
        f"# Generated by scripts/generate_realistic_gpu_stages.py "
        f"(I/O: {img}x{img}, prefill_seq={seq}, decode_steps={decode}).",
        "GPU_TARGETS = \\",
        gpu_targets,
        "",
        ".PHONY: all cpu gpu clean",
        "",
        "all: cpu gpu",
        "",
        "cpu: $(CPU_TARGETS)",
        "",
        "gpu: $(GPU_TARGETS) $(BUILD)/gpgpusim.config $(BUILD)/libcudart.so.12",
        "",
        "$(BUILD)/cpu_image_preprocess_cpu: cpu/1.cpp | $(BUILD)",
        "\t$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)",
        "",
        "$(BUILD)/cpu_prompt_tokenize_cpu: cpu/2.cpp | $(BUILD)",
        "\t$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)",
        "",
        "$(BUILD)/cpu_prefill_host_setup_cpu: cpu/3.cpp | $(BUILD)",
        "\t$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)",
        "",
        "$(BUILD)/cpu_action_detokenize_cpu: cpu/4.cpp | $(BUILD)",
        "\t$(CPU_CXX) $(CPU_CXXFLAGS) -o $@ $< $(CPU_LDFLAGS)",
        "",
        "$(BUILD)/%_gpu: gpu/%.cu | $(BUILD)",
        "\t$(GPU_NVCC) $(GPU_NVCCFLAGS) -o $@ $< $(GPU_LDFLAGS)",
        "",
        "$(BUILD)/gpgpusim.config: | $(BUILD)",
        '\t@if [ ! -f "$(GPGPUSIM_CONFIG)" ]; then echo "missing GPGPUSIM_CONFIG=$(GPGPUSIM_CONFIG)"; exit 1; fi',
        "\tln -sf $(GPGPUSIM_CONFIG) $@",
        "",
        "$(BUILD)/libcudart.so.12: | $(BUILD)",
        '\t@if [ ! -f "$(GPGPUSIM_LIBCUDART)" ]; then echo "missing GPGPUSIM_LIBCUDART=$(GPGPUSIM_LIBCUDART)"; exit 1; fi',
        "\tln -sf $(GPGPUSIM_LIBCUDART) $@",
        "",
        "$(BUILD):",
        "\tmkdir -p $(BUILD)",
        "",
        "clean:",
        "\trm -f $(CPU_TARGETS) $(GPU_TARGETS) $(BUILD)/gpgpusim.config $(BUILD)/libcudart.so.12",
        "",
    ]
    (bench_dir / "Makefile").write_text("\n".join(lines), encoding="utf-8")


def write_openvla_config_yaml() -> None:
    bench_dir = BENCHMARK_ROOT / "openvla_7b"
    config_path = bench_dir / "config.yaml"
    raw = config_path.read_text(encoding="utf-8")
    if "interconnect:" not in raw or "stages:" not in raw:
        raise ValueError(f"unexpected config layout in {config_path}")
    interconnect_block = raw.split("interconnect:", 1)[1].split("stages:", 1)[0].rstrip()
    interconnect_block = re.sub(
        r"(\n  sim_length: )\d+",
        f"\\g<1>{OPENVLA_POPNET_SIM_LENGTH}",
        interconnect_block,
        count=1,
    )
    img = OPENVLA_CPU["image_size"]
    seq = OPENVLA_LLAMA["prefill_seq_len"]
    decode_steps = OPENVLA_LLAMA["decode_steps"]
    h2d = openvla_h2d_transfer_bytes()
    d2h = openvla_d2h_transfer_bytes()

    header = (
        "name: openvla_7b\n"
        "\n"
        "# GPU kernels use shortened I/O for tractable GPGPU-Sim (model dims unchanged):\n"
        f"#   sim prefill_seq_len={seq}, sim image={img}x{img}, decode_steps={decode_steps}\n"
        f"# Interconnect transfer_bytes use deployment I/O: image={OPENVLA_IO_PROFILE['image_size']}, "
        f"prefill_seq={OPENVLA_IO_PROFILE['prefill_seq_len']}\n"
        "\n"
        f"interconnect:{interconnect_block}\n"
        "\n"
    )

    stages: list[str] = []
    idx = 1

    def add_cpu_stage(stage_id: str, src: str, *, depends_on: list[str], transfer_bytes: int = 0) -> None:
        nonlocal idx
        dep = ", ".join(depends_on)
        dep_field = f"[{dep}]" if depends_on else "[]"
        stages.append(
            f"  - id: {stage_id}\n"
            f"    index: {idx}\n"
            f"    chiplet: 1\n"
            f"    src: {src}\n"
            f"    transfer_bytes: {transfer_bytes}\n"
            f"    depends_on: {dep_field}"
        )
        idx += 1

    def add_gpu_stage(stage_id: str, *, depends_on: list[str], transfer_bytes: int = 0,
                      comment: str | None = None) -> None:
        nonlocal idx
        dep = ", ".join(depends_on)
        if comment:
            stages.append(f"  # {comment}")
        stages.append(
            f"  - id: {stage_id}\n"
            f"    index: {idx}\n"
            f"    chiplet: 2\n"
            f"    gpu_binary: build/{stage_id}_gpu\n"
            f"    gpu_workdir: build\n"
            f"    gpu_args: \"--stage {stage_id}\"\n"
            f"    transfer_bytes: {transfer_bytes}\n"
            f"    depends_on: [{dep}]"
        )
        idx += 1

    add_cpu_stage("cpu_image_preprocess", "cpu/1.cpp", depends_on=[])
    add_cpu_stage("cpu_prompt_tokenize", "cpu/2.cpp", depends_on=["cpu_image_preprocess"])
    add_cpu_stage(
        "cpu_prefill_host_setup",
        "cpu/3.cpp",
        depends_on=["cpu_prompt_tokenize"],
        transfer_bytes=h2d,
    )

    gpu_ids = openvla_gpu_stage_ids()
    prefill_ids = [sid for sid in gpu_ids if sid.startswith("gpu_prefill_")]
    prev_prefill = ["cpu_prefill_host_setup"]
    for sid in prefill_ids:
        add_gpu_stage(sid, depends_on=prev_prefill)
        prev_prefill = [sid]

    decode_steps_list: list[list[str]] = []
    current: list[str] = []
    for sid in gpu_ids:
        if sid.startswith("gpu_prefill_"):
            continue
        if sid.endswith("_bootstrap") and current:
            decode_steps_list.append(current)
            current = [sid]
        else:
            current.append(sid)
    if current:
        decode_steps_list.append(current)

    for step_idx, block in enumerate(decode_steps_list, start=1):
        if step_idx == 1:
            prev_block = list(prefill_ids)
        else:
            prev_block = list(decode_steps_list[step_idx - 2])
        stages.append(f"  # Decode step {step_idx} (after all stages in previous major step)")
        for sid in block:
            tb = d2h if sid == block[-1] else 0
            comment = None
            if tb:
                comment = (
                    f"Final D2H: generated_ids for processor.decode, "
                    f"{OPENVLA_CPU['d2h_action_tokens']} int64 tokens."
                )
            add_gpu_stage(sid, depends_on=prev_block, transfer_bytes=tb, comment=comment)

    last_decode_block = list(decode_steps_list[-1])
    add_cpu_stage(
        "cpu_action_detokenize",
        "cpu/4.cpp",
        depends_on=last_decode_block,
    )

    body = "stages:\n  # Prefill: fully serial CPU then GPU chain.\n"
    body += "\n\n".join(stages) + "\n"
    config_path.write_text(header + body, encoding="utf-8")


def write_openvla_cpu_sources() -> None:
    bench_dir = BENCHMARK_ROOT / "openvla_7b" / "cpu"
    img = OPENVLA_CPU["image_size"]
    tokens = OPENVLA_CPU["prompt_tokens"]

    def patch(path: Path, replacements: list[tuple[str, int]]) -> None:
        text = path.read_text(encoding="utf-8")
        for const_name, value in replacements:
            text, n = re.subn(
                rf"(constexpr int {const_name} = )\d+;",
                rf"\g<1>{value};",
                text,
                count=1,
            )
            if n != 1:
                raise ValueError(f"{path}: could not patch {const_name}")
        path.write_text(text, encoding="utf-8")

    patch(bench_dir / "1.cpp", [("kImageH", img), ("kImageW", img)])
    patch(bench_dir / "2.cpp", [("kPromptTokens", tokens)])
    patch(bench_dir / "3.cpp", [("kPromptTokens", tokens), ("kImageH", img), ("kImageW", img)])


def sync_openvla_benchmark() -> list[str]:
    written = write_openvla_benchmark()
    write_openvla_makefile()
    write_openvla_config_yaml()
    write_openvla_cpu_sources()
    return written


def remove_legacy_gpu_proxy(benchmark_name: str) -> None:
    legacy = BENCHMARK_ROOT / benchmark_name / "gpu" / "common.cuh"
    if legacy.exists():
        legacy.unlink()


def patch_makefile(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    text = text.replace("-I../../gpu_sim", "-I../gpu_sim")
    text = re.sub(
        r"\$\(BUILD\)/%_gpu: gpu/%.cu gpu/common\.cuh \| \$\(BUILD\)",
        "$(BUILD)/%_gpu: gpu/%.cu | $(BUILD)",
        text,
    )
    lines: list[str] = []
    replaced_nvccflags = False
    for line in text.splitlines():
        if line.startswith("GPU_NVCCFLAGS ?="):
            lines.append(GPU_NVCCFLAGS_LINE)
            replaced_nvccflags = True
        else:
            lines.append(line)
    if not replaced_nvccflags:
        raise ValueError(f"GPU_NVCCFLAGS line not found in {path}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all(benchmark: str = "all") -> dict[str, list[str]]:
    manifest: dict[str, list[str]] = {}
    targets = REALISTIC_GPU_BENCHMARKS if benchmark == "all" else (benchmark,)
    for name in targets:
        remove_legacy_gpu_proxy(name)
        if name == "openvla_7b":
            written = sync_openvla_benchmark()
        else:
            cfg = QWEN05 if name == "qwen2_5_0_5b" else QWEN3B
            written = write_qwen_benchmark(name, cfg)
            write_qwen_config_yaml(name)
            patch_makefile(BENCHMARK_ROOT / name / "Makefile")
        manifest[name] = written
    out = GPU_SIM / "generated_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=(*REALISTIC_GPU_BENCHMARKS, "all"),
        default="all",
    )
    args = parser.parse_args()

    manifest = generate_all(args.benchmark)
    total = sum(len(v) for v in manifest.values())
    print(f"generated {total} gpu stage .cu files")
    print(f"manifest={GPU_SIM / 'generated_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
