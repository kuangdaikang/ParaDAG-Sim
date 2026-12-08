#!/usr/bin/env python3
"""Summarize Section 5 DSE report JSON into tables and figures for the paper."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dse.dse_common import (  # noqa: E402
    DSE_CASES,
    OUTPUT_ROOT,
    SECTION_5_WORKLOADS,
    extract_metrics,
    load_report,
    markdown_table,
)

TOPOLOGY_ORDER = ["mesh", "ring", "hierarchical", "torus", "nvl"]
TOPOLOGY_DISPLAY = {
    "mesh": "mesh",
    "ring": "ring",
    "hierarchical": "hierarchical",
    "torus": "torus",
    "nvl": "dense",
}
WORKLOAD_LABELS = {
    "qwen2_5_3b": "Qwen2.5-3B",
    "openvla_7b": "OpenVLA-7B",
}
SECTION_5_2_GPU_COUNTS = [1, 2, 3, 5]


def group_max(values: list[float]) -> float:
    """Return the maximum finite value in a comparison group."""
    finite = [v for v in values if not math.isnan(v)]
    if not finite:
        return math.nan
    return max(finite)


def normalize(value: float, divisor: float) -> float:
    """Return value / divisor; divisor maps to 1.0."""
    if divisor <= 0 or math.isnan(divisor):
        return math.nan
    return value / divisor


def fmt_ns(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1e6:.3f} ms"
    if value >= 1_000:
        return f"{value / 1e3:.3f} us"
    return f"{value} ns"


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def fmt_ratio(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value:.3f}"



def load_manifest() -> dict[str, Any]:
    path = DSE_CASES.parent / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"missing manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def report_aliases_from_manifest(manifest: dict[str, Any]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for item in manifest.get("cases", []):
        source = item.get("report_source")
        if source:
            aliases[item["case_id"]] = str(source)
    return aliases


def report_for_case(
    case_id: str,
    report_aliases: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    path = OUTPUT_ROOT / "reports" / f"{case_id}.json"
    if path.exists():
        return load_report(path)
    alias = (report_aliases or {}).get(case_id)
    if alias:
        alias_path = OUTPUT_ROOT / "reports" / f"{alias}.json"
        if alias_path.exists():
            return load_report(alias_path)
    return None


def table_5_1(manifest: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    rows: list[list[str]] = []

    for item in manifest["cases"]:
        if item.get("section") != "5.1":
            continue
        case_id = item["case_id"]
        report = report_for_case(case_id)
        if report is None:
            continue
        metrics = extract_metrics(report)
        workload = item["workload"]
        topology = item["topology"]
        raw[workload][topology] = {
            "latency_ns": float(metrics["parallel_total_ns"]),
            "critical_path_xfer_ns": float(metrics["critical_path_transfer_delay_ns"]),
        }

    normalized: dict[str, dict[str, dict[str, float]]] = {
        "latency": defaultdict(dict),
        "critical_path_xfer": defaultdict(dict),
    }
    for workload, topo_map in raw.items():
        present = [t for t in TOPOLOGY_ORDER if t in topo_map]
        if not present:
            continue
        max_latency = group_max([topo_map[t]["latency_ns"] for t in present])
        max_xfer = group_max([topo_map[t]["critical_path_xfer_ns"] for t in present])
        for topology in present:
            point = topo_map[topology]
            norm_latency = normalize(point["latency_ns"], max_latency)
            norm_xfer = normalize(point["critical_path_xfer_ns"], max_xfer)
            normalized["latency"][workload][topology] = norm_latency
            normalized["critical_path_xfer"][workload][topology] = norm_xfer
            rows.append([
                workload,
                topology,
                fmt_ns(int(point["latency_ns"])),
                fmt_ratio(norm_latency),
                fmt_ns(int(point["critical_path_xfer_ns"])),
                fmt_ratio(norm_xfer),
            ])

    md = "# Table 4: Interconnect topology comparison\n\n"
    md += (
        "Normalization per workload: each metric is divided by its maximum across "
        "the compared topologies (worst case plots as 1.000).\n\n"
    )
    md += markdown_table(
        [
            "Workload",
            "Topology",
            "End-to-end latency",
            "Norm. latency",
            "Crit.-path transfer delay",
            "Norm. transfer delay",
        ],
        rows,
    )
    return md, {
        "fig3_topology_normalized": normalized,
        "fig3_topology_order": TOPOLOGY_ORDER,
    }


def table_5_2(
    manifest: dict[str, Any],
    report_aliases: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    raw: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    rows: list[list[str]] = []

    for item in manifest["cases"]:
        if item.get("section") != "5.2":
            continue
        case_id = item["case_id"]
        report = report_for_case(case_id, report_aliases)
        if report is None:
            continue
        metrics = extract_metrics(report)
        workload = item["workload"]
        gpu_count = int(item["gpu_chiplets"])
        raw[workload][gpu_count] = {
            "latency_ns": float(metrics["parallel_total_ns"]),
            # Scale-out cares about aggregate interconnect cost as GPU count grows.
            "total_xfer_ns": float(metrics["total_transfer_delay_ns"]),
            "gpu_utilization": float(metrics["gpu_utilization"]),
            "flit_size_F": int(item.get("flit_size_F", 128)),
        }

    normalized: dict[str, dict[str, dict[int, float]]] = {
        "latency": defaultdict(dict),
        "total_xfer": defaultdict(dict),
        "gpu_utilization": defaultdict(dict),
    }
    for workload, points in raw.items():
        present = [g for g in SECTION_5_2_GPU_COUNTS if g in points]
        if not present:
            continue
        max_latency = group_max([points[g]["latency_ns"] for g in present])
        max_xfer = group_max([points[g]["total_xfer_ns"] for g in present])
        max_util = group_max([points[g]["gpu_utilization"] for g in present])
        for gpu_count in present:
            point = points[gpu_count]
            norm_latency = normalize(point["latency_ns"], max_latency)
            norm_xfer = normalize(point["total_xfer_ns"], max_xfer)
            norm_util = normalize(point["gpu_utilization"], max_util)
            normalized["latency"][workload][gpu_count] = norm_latency
            normalized["total_xfer"][workload][gpu_count] = norm_xfer
            normalized["gpu_utilization"][workload][gpu_count] = norm_util
            rows.append([
                workload,
                str(gpu_count),
                str(point["flit_size_F"]),
                fmt_ns(int(point["latency_ns"])),
                fmt_ratio(norm_latency),
                fmt_ns(int(point["total_xfer_ns"])),
                fmt_ratio(norm_xfer),
                fmt_pct(point["gpu_utilization"]),
                fmt_ratio(norm_util),
            ])

    md = "# Table 5: Chiplet scale-out under fixed mesh and unified NoP bandwidth\n\n"
    md += (
        "Normalization per workload: each metric is divided by its maximum across "
        "the compared GPU chiplet counts (worst case plots as 1.000). "
        "Transfer delay is the sum of all cross-chiplet PopNet edges "
        "(not only critical-path endpoints).\n\n"
    )
    md += markdown_table(
        [
            "Workload",
            "GPU chiplets",
            "NoP flit_size_F",
            "End-to-end latency",
            "Norm. latency",
            "Total xfer delay",
            "Norm. xfer",
            "GPU utilization",
            "Norm. util.",
        ],
        rows,
    )
    return md, {
        "fig4_scaleout_normalized": normalized,
        "fig4_gpu_counts": SECTION_5_2_GPU_COUNTS,
    }


def table_5_3(manifest: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    rows: list[list[str]] = []
    util_plot: dict[str, dict[str, float]] = defaultdict(dict)
    xfer_plot: dict[str, dict[str, float]] = defaultdict(dict)

    for item in manifest["cases"]:
        if item.get("section") != "5.3":
            continue
        case_id = item["case_id"]
        report = report_for_case(case_id)
        if report is None:
            continue
        metrics = extract_metrics(report)
        workload = item["workload"]
        mapping = item["mapping"]
        rows.append([
            workload,
            mapping.replace("_", " "),
            fmt_ns(metrics["parallel_total_ns"]),
            fmt_pct(metrics["gpu_utilization"]),
            str(metrics["transfer_bytes_total"]),
        ])
        util_plot[workload][mapping] = metrics["gpu_utilization"]
        xfer_plot[workload][mapping] = metrics["transfer_bytes_total"]

    md = "# Table 6: LLM parallel mapping comparison\n\n"
    md += markdown_table(
        [
            "Workload",
            "Mapping strategy",
            "End-to-end latency",
            "GPU utilization",
            "Cross-chiplet transfer volume (bytes)",
        ],
        rows,
    )
    return md, {"fig5_utilization": util_plot, "fig5_transfer_bytes": xfer_plot}


# LEGOSim Fig. 7 / Fig. 16–style palette (muted fill + hatch + dark edge).
_FIG3_BAR_FACE = "#E8DCC8"
_FIG3_BAR_EDGE = "#2B2B2B"
_FIG3_LINE = "#5A8FB8"
_FIG4_UTIL_LINE = "#2F6B58"
_FIG3_YMIN = 0.80
_FIG3_YTICK_STEP = 0.05
_FIG3_YTOP = 1.03  # small headroom above 1.0; solid top spine seals the frame
_FIG3_TRAFFIC_YMIN = 0.0
# Keep twin-axis pixel alignment: traffic_top / 1.0 == (ytop - ymin) / (1.0 - ymin)
_FIG3_TRAFFIC_YTOP = _FIG3_TRAFFIC_YMIN + (1.0 - _FIG3_TRAFFIC_YMIN) * (
    (_FIG3_YTOP - _FIG3_YMIN) / (1.0 - _FIG3_YMIN)
)
# Fig. 4 scale-out: all three normalized metrics share one [0,1] axis.
_FIG4_YMIN = 0.0
_FIG4_YTICK_STEP = 0.25
_FIG4_YTOP = 1.03
_FIG3_AXIS_COLOR = "#000000"
_BAR_WIDTH_FIG3 = 0.56
_BAR_WIDTH_FIG4 = 0.38
_FIG3_X_GAP = 2.20  # spread tick labels (e.g. hierarchical / torus)
_FIG4_X_GAP = 1.35  # spread 4 GPU-count categories
_PANEL_WIDTH = 4.8
_PANEL_WIDTH_FIG3 = 7.2
_PANEL_WIDTH_FIG4 = 6.6  # slightly narrower than Fig. 3 (7.2)
_PANEL_HEIGHT = 4.5
_PANEL_HEIGHT_FIG3 = 5.2
_PANEL_HEIGHT_FIG4 = 4.0  # flatter than Fig. 3 / prior Fig. 4
_WSPACE_FIG3 = 0.55
# Single y-axis: tighten mid-gap by ~2 em vs prior twin-axis layout (0.52).
_WSPACE_FIG4 = 0.52 - 6.5 * (16.0 / 72.0) / _PANEL_WIDTH_FIG4
# Font sizes for Fig. 4 (and shared defaults).
_PLOT_FS = {
    "title": 17,
    "axis_label": 16,
    "tick": 15,
    "legend": 14,
}
# Fig. 4 legend: sit in bottom margin below x tick labels (not on top of them).
_FIG4_LEGEND_Y = 0.02
# Fig. 3 fonts (+2 pt vs previous Fig. 3 sizes).
_PLOT_FS_FIG3 = {
    "title": 21,
    "axis_label": 20,
    "tick": 19,
    "legend": 18,
}


def _axis_ticks(ymin: float, step: float, stop: float = 1.0) -> list[float]:
    ticks: list[float] = []
    tick = ymin
    while tick <= stop + 1e-9:
        ticks.append(round(tick, 2))
        tick += step
    return ticks


def _fig3_y_ticks() -> list[float]:
    """Latency ticks through 1.00 only (headroom above 1 has no tick)."""
    return _axis_ticks(_FIG3_YMIN, _FIG3_YTICK_STEP)


def _fig3_traffic_ticks() -> list[float]:
    """Right-axis ticks aligned with left: 0.80↔0.0, 0.85↔0.25, ..., 1.00↔1.0."""
    span_l = 1.0 - _FIG3_YMIN
    span_r = 1.0 - _FIG3_TRAFFIC_YMIN
    return [
        round((tick - _FIG3_YMIN) / span_l * span_r + _FIG3_TRAFFIC_YMIN, 2)
        for tick in _fig3_y_ticks()
    ]


def _fig4_y_ticks() -> list[float]:
    return _axis_ticks(_FIG4_YMIN, _FIG4_YTICK_STEP)


def _style_latency_axis(
    ax,
    *,
    ymin: float,
    ytop: float,
    yticks: list[float],
    fs: dict[str, int] = _PLOT_FS,
    x_pad: int = 7,
) -> None:
    from matplotlib.ticker import FormatStrFormatter

    ax.set_ylim(ymin, ytop)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", which="major", linestyle=":", linewidth=0.6, color="#B0B0B0", alpha=0.55, zorder=0)
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(_FIG3_AXIS_COLOR)
    ax.spines["top"].set_linewidth(1.1)
    ax.tick_params(axis="both", labelsize=fs["tick"], colors=_FIG3_AXIS_COLOR)
    ax.tick_params(axis="x", pad=x_pad)
    ax.yaxis.label.set_color(_FIG3_AXIS_COLOR)
    ax.xaxis.label.set_color(_FIG3_AXIS_COLOR)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_FIG3_AXIS_COLOR)


def _style_traffic_axis(
    ax,
    *,
    ymin: float,
    ytop: float,
    yticks: list[float],
    fs: dict[str, int] = _PLOT_FS,
) -> None:
    from matplotlib.ticker import FormatStrFormatter

    ax.set_ylim(ymin, ytop)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(_FIG3_AXIS_COLOR)
    ax.spines["top"].set_linewidth(1.1)
    ax.tick_params(axis="y", labelsize=fs["tick"], colors=_FIG3_AXIS_COLOR)
    ax.yaxis.label.set_color(_FIG3_AXIS_COLOR)
    ax.spines["right"].set_color(_FIG3_AXIS_COLOR)


def _style_fig3_latency_axis(ax, *, fs: dict[str, int] = _PLOT_FS, x_pad: int = 7) -> None:
    _style_latency_axis(
        ax,
        ymin=_FIG3_YMIN,
        ytop=_FIG3_YTOP,
        yticks=_fig3_y_ticks(),
        fs=fs,
        x_pad=x_pad,
    )


def _style_fig3_traffic_axis(ax, *, fs: dict[str, int] = _PLOT_FS) -> None:
    _style_traffic_axis(
        ax,
        ymin=_FIG3_TRAFFIC_YMIN,
        ytop=_FIG3_TRAFFIC_YTOP,
        yticks=_fig3_traffic_ticks(),
        fs=fs,
    )


def _style_fig3_axis(ax, *, fs: dict[str, int] = _PLOT_FS, x_pad: int = 7) -> None:
    """Fig. 4 / shared single-axis styling (latency-scale ylim)."""
    _style_fig3_latency_axis(ax, fs=fs, x_pad=x_pad)
    ax.spines["right"].set_visible(False)


def _tighten_panel_xlim(ax, n_categories: int, *, x_gap: float = 1.0) -> None:
    """Trim horizontal padding; x_gap > 1 spreads category centers (Fig. 3)."""
    span = (n_categories - 1) * x_gap
    pad = 0.58 + 0.12 * (x_gap - 1.0)
    ax.set_xlim(-pad, span + pad * 0.85)


def _finalize_combined_figure(
    fig,
    axes,
    *,
    ncol: int,
    wspace: float,
    legend_y: float = 0.062,
    bottom_rect: float = 0.16,
    legend_fs: int | None = None,
) -> None:
    """Shared bottom-centered legend (LEGOSim Fig. 16 style)."""
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, bottom_rect, 1, 0.98))
    fig.subplots_adjust(wspace=wspace)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, legend_y),
        bbox_transform=fig.transFigure,
        ncol=ncol,
        fontsize=legend_fs if legend_fs is not None else _PLOT_FS["legend"],
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=1.4,
        handlelength=1.6,
    )


def _plot_fig3_panel(
    ax,
    *,
    x_labels: list[str],
    latency: list[float],
    xfer: list[float],
    title: str,
    xlabel: str,
    bar_width: float = _BAR_WIDTH_FIG3,
    x_gap: float = _FIG3_X_GAP,
    fs: dict[str, int] = _PLOT_FS_FIG3,
) -> object:
    """Dual-axis panel: left = normalized latency, right = normalized traffic."""
    from matplotlib.patches import Rectangle

    x_pos = [i * x_gap for i in range(len(x_labels))]
    bar_handles = []
    for x, height in zip(x_pos, latency):
        h = max(0.0, float(height) - _FIG3_YMIN)
        rect = Rectangle(
            (x - bar_width / 2.0, _FIG3_YMIN),
            bar_width,
            h,
            facecolor=_FIG3_BAR_FACE,
            edgecolor=_FIG3_BAR_EDGE,
            linewidth=1.2,
            hatch="///",
            zorder=2,
            label="End-to-end latency" if not bar_handles else None,
        )
        ax.add_patch(rect)
        bar_handles.append(rect)
        # Closed outline on top of hatch (full rectangle border).
        outline = Rectangle(
            (x - bar_width / 2.0, _FIG3_YMIN),
            bar_width,
            h,
            facecolor="none",
            edgecolor=_FIG3_BAR_EDGE,
            linewidth=1.4,
            zorder=5,
        )
        ax.add_patch(outline)
    _style_fig3_latency_axis(ax, fs=fs, x_pad=2)
    _tighten_panel_xlim(ax, len(x_labels), x_gap=x_gap)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        x_labels,
        rotation=28,
        ha="center",
        va="top",
    )
    ax.tick_params(axis="x", pad=2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs["axis_label"])
    ax.set_ylabel("Normalized latency", fontsize=fs["axis_label"], labelpad=6)
    ax.set_title(title, fontsize=fs["title"], pad=12, color=_FIG3_AXIS_COLOR)

    ax_r = ax.twinx()
    (line,) = ax_r.plot(
        x_pos,
        xfer,
        color=_FIG3_LINE,
        marker="o",
        linewidth=2.0,
        markersize=9.5,
        markerfacecolor="white",
        markeredgecolor=_FIG3_LINE,
        markeredgewidth=1.3,
        label="Critical-path transfer delay",
        zorder=6,
    )
    _style_fig3_traffic_axis(ax_r, fs=fs)
    ax_r.set_ylabel("Normalized transfer delay", fontsize=fs["axis_label"], labelpad=8)
    ax_r.set_xlim(ax.get_xlim())
    return bar_handles[0], line


def write_fig3_topology_combined(
    *,
    panels: list[tuple[str, list[str], list[float], list[float]]],
    path: Path,
) -> None:
    """Side-by-side topology plots for Section 5.1 workloads (dual y-axes)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(_PANEL_WIDTH_FIG3 * len(panels), _PANEL_HEIGHT_FIG3),
        sharey=False,
    )
    if len(panels) == 1:
        axes = [axes]
    legend_handles = None
    for ax, (title, x_labels, latency, xfer) in zip(axes, panels):
        bars, line = _plot_fig3_panel(
            ax,
            x_labels=x_labels,
            latency=latency,
            xfer=xfer,
            title=title,
            xlabel="",
        )
        if legend_handles is None:
            legend_handles = [bars, line]
    # Extra bottom room so slanted x labels clear; legend left of center.
    fig.subplots_adjust(wspace=_WSPACE_FIG3, left=0.08, right=0.92, bottom=0.32, top=0.90)
    fig.legend(
        legend_handles,
        ["End-to-end latency", "Critical-path transfer delay"],
        loc="lower center",
        bbox_to_anchor=(0.49, 0.008),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=_PLOT_FS_FIG3["legend"],
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=1.4,
        handlelength=1.6,
    )
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _plot_fig4_panel(
    ax,
    *,
    x_labels: list[str],
    latency: list[float],
    xfer: list[float],
    util: list[float],
    title: str,
    xlabel: str,
    bar_width: float = _BAR_WIDTH_FIG4,
    x_gap: float = _FIG4_X_GAP,
) -> tuple[object, object, object]:
    """Single-axis panel: normalized latency / transfer / utilization."""
    from matplotlib.patches import Rectangle

    x_pos = [i * x_gap for i in range(len(x_labels))]
    bar_handles = []
    for x, height in zip(x_pos, latency):
        h = max(0.0, float(height) - _FIG4_YMIN)
        rect = Rectangle(
            (x - bar_width / 2.0, _FIG4_YMIN),
            bar_width,
            h,
            facecolor=_FIG3_BAR_FACE,
            edgecolor=_FIG3_BAR_EDGE,
            linewidth=1.2,
            hatch="///",
            zorder=2,
            label="End-to-end latency" if not bar_handles else None,
        )
        ax.add_patch(rect)
        bar_handles.append(rect)
        outline = Rectangle(
            (x - bar_width / 2.0, _FIG4_YMIN),
            bar_width,
            h,
            facecolor="none",
            edgecolor=_FIG3_BAR_EDGE,
            linewidth=1.4,
            zorder=5,
        )
        ax.add_patch(outline)
    (xfer_line,) = ax.plot(
        x_pos,
        xfer,
        color=_FIG3_LINE,
        marker="o",
        linewidth=2.0,
        markersize=8.0,
        markerfacecolor="white",
        markeredgecolor=_FIG3_LINE,
        markeredgewidth=1.3,
        label="Total transfer delay",
        zorder=6,
    )
    (util_line,) = ax.plot(
        x_pos,
        util,
        color=_FIG4_UTIL_LINE,
        marker="D",
        linewidth=2.0,
        markersize=7.5,
        markerfacecolor="white",
        markeredgecolor=_FIG4_UTIL_LINE,
        markeredgewidth=1.3,
        label="GPU utilization",
        zorder=6,
    )
    _style_latency_axis(
        ax,
        ymin=_FIG4_YMIN,
        ytop=_FIG4_YTOP,
        yticks=_fig4_y_ticks(),
        fs=_PLOT_FS,
        x_pad=6,
    )
    # Close the frame on the right (no twin axis / ticks).
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color(_FIG3_AXIS_COLOR)
    ax.spines["right"].set_linewidth(1.1)
    ax.tick_params(axis="y", which="both", right=False, labelright=False)
    _tighten_panel_xlim(ax, len(x_labels), x_gap=x_gap)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=_PLOT_FS["axis_label"])
    ax.set_ylabel(
        "Normalized value",
        fontsize=_PLOT_FS["axis_label"],
        labelpad=6,
    )
    ax.set_title(title, fontsize=_PLOT_FS["title"], pad=10, color=_FIG3_AXIS_COLOR)
    return bar_handles[0], xfer_line, util_line


def write_fig4_scaleout_combined(
    *,
    panels: list[tuple[str, list[str], list[float], list[float], list[float]]],
    path: Path,
) -> None:
    """Side-by-side scale-out plots for Section 5.2 workloads (single y-axis)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(_PANEL_WIDTH_FIG4 * len(panels), _PANEL_HEIGHT_FIG4),
        sharey=False,
    )
    if len(panels) == 1:
        axes = [axes]
    legend_handles = None
    for ax, (title, x_labels, latency, xfer, util) in zip(axes, panels):
        bars, xfer_line, util_line = _plot_fig4_panel(
            ax,
            x_labels=x_labels,
            latency=latency,
            xfer=xfer,
            util=util,
            title=title,
            xlabel="GPU chiplet count",
        )
        if legend_handles is None:
            legend_handles = [bars, xfer_line, util_line]
    fig.subplots_adjust(
        wspace=_WSPACE_FIG4,
        left=0.10,
        right=0.97,
        bottom=0.30,
        top=0.90,
    )
    fig.legend(
        legend_handles,
        ["End-to-end latency", "Total transfer delay", "GPU utilization"],
        loc="lower center",
        bbox_to_anchor=(0.49, _FIG4_LEGEND_Y),
        bbox_transform=fig.transFigure,
        ncol=3,
        fontsize=_PLOT_FS["legend"],
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=1.4,
        handlelength=1.6,
    )
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def write_figures(plot_payload: dict[str, Any], out_dir: Path, make_plots: bool) -> list[str]:
    written: list[str] = []
    if not make_plots:
        return written

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure generation", file=sys.stderr)
        return written

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    out_dir.mkdir(parents=True, exist_ok=True)

    fig3 = plot_payload.get("fig3_topology_normalized")
    topo_order = plot_payload.get("fig3_topology_order", TOPOLOGY_ORDER)
    if fig3:
        panels: list[tuple[str, list[str], list[float], list[float]]] = []
        for workload in SECTION_5_WORKLOADS:
            if workload not in fig3["latency"]:
                continue
            topo_keys = [t for t in topo_order if t in fig3["latency"][workload]]
            labels = [TOPOLOGY_DISPLAY.get(t, t) for t in topo_keys]
            latency = [fig3["latency"][workload][t] for t in topo_keys]
            xfer = [fig3["critical_path_xfer"][workload][t] for t in topo_keys]
            label = WORKLOAD_LABELS.get(workload, workload)
            panels.append((label, labels, latency, xfer))
        if panels:
            path = out_dir / "fig3_topology.png"
            write_fig3_topology_combined(panels=panels, path=path)
            written.append(str(path))

    fig4 = plot_payload.get("fig4_scaleout_normalized")
    gpu_counts = plot_payload.get("fig4_gpu_counts", SECTION_5_2_GPU_COUNTS)
    if fig4:
        x_labels = [str(g) for g in gpu_counts]
        panels4: list[tuple[str, list[str], list[float], list[float], list[float]]] = []
        for workload in SECTION_5_WORKLOADS:
            if workload not in fig4["latency"]:
                continue
            latency = [fig4["latency"][workload].get(g, math.nan) for g in gpu_counts]
            xfer = [fig4["total_xfer"][workload].get(g, math.nan) for g in gpu_counts]
            util = [fig4["gpu_utilization"][workload].get(g, math.nan) for g in gpu_counts]
            label = WORKLOAD_LABELS.get(workload, workload)
            panels4.append((label, x_labels, latency, xfer, util))
        if panels4:
            path = out_dir / "fig4_chiplet_scaleout.png"
            write_fig4_scaleout_combined(panels=panels4, path=path)
            written.append(str(path))

    fig5_util = plot_payload.get("fig5_utilization")
    fig5_xfer = plot_payload.get("fig5_transfer_bytes")
    if fig5_util and fig5_xfer:
        mappings = ["single", "pipeline", "layer_group"]
        labels = ["single", "pipeline", "layer-group"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        width = 0.25
        workloads = sorted(fig5_util.keys())
        for idx, workload in enumerate(workloads):
            offset = (idx - (len(workloads) - 1) / 2) * width
            utils = [fig5_util[workload].get(m, 0.0) for m in mappings]
            xfers = [fig5_xfer[workload].get(m, 0.0) for m in mappings]
            axes[0].bar([i + offset for i in range(len(labels))], utils, width=width, label=workload)
            axes[1].bar([i + offset for i in range(len(labels))], xfers, width=width, label=workload)
        for ax, title, ylabel in (
            (axes[0], "GPU utilization", "Utilization"),
            (axes[1], "Cross-chiplet transfer volume", "Bytes"),
        ):
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.legend()
        path = out_dir / "fig5_mapping_tradeoffs.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        written.append(str(path))

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("5.1", "5.2", "5.3", "all"),
        default="all",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="generate markdown/json tables only",
    )
    args = parser.parse_args()

    manifest = load_manifest()
    report_aliases = report_aliases_from_manifest(manifest)
    tables_dir = OUTPUT_ROOT / "tables"
    figures_dir = OUTPUT_ROOT / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)

    combined_md: list[str] = ["# Section 5 DSE Results\n"]
    plot_payload: dict[str, Any] = {}
    summary_cases: list[dict[str, Any]] = []

    for case in manifest["cases"]:
        report = report_for_case(case["case_id"], report_aliases)
        if report is None:
            continue
        summary_cases.append({
            "case_id": case["case_id"],
            **case,
            **extract_metrics(report),
        })

    if args.section in ("5.1", "all"):
        md, plots = table_5_1(manifest)
        combined_md.append(md)
        (tables_dir / "table_5_1_topology.md").write_text(md, encoding="utf-8")
        plot_payload.update(plots)

    if args.section in ("5.2", "all"):
        md, plots = table_5_2(manifest, report_aliases)
        combined_md.append(md)
        (tables_dir / "table_5_2_scaleout.md").write_text(md, encoding="utf-8")
        plot_payload.update(plots)

    if args.section in ("5.3", "all"):
        md, plots = table_5_3(manifest)
        combined_md.append(md)
        (tables_dir / "table_5_3_mapping.md").write_text(md, encoding="utf-8")
        plot_payload.update(plots)

    figure_paths = write_figures(plot_payload, figures_dir, make_plots=not args.no_plots)
    summary = {
        "cases_with_reports": summary_cases,
        "figure_paths": figure_paths,
    }
    summary_path = OUTPUT_ROOT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUTPUT_ROOT / "section5_results.md").write_text("\n".join(combined_md) + "\n", encoding="utf-8")

    print(f"summary={summary_path}")
    print(f"markdown={OUTPUT_ROOT / 'section5_results.md'}")
    for path in figure_paths:
        print(f"figure={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
