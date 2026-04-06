"""Generate grouped bar charts and concise analysis from benchmark summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def _load_summary(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_metrics(summary: Dict[str, object]) -> Tuple[List[int], List[str], Dict[str, List[float]], Dict[str, List[float]]]:
    benchmarks = summary.get("benchmarks", {})
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise ValueError("summary.json has no benchmark records")

    batches = sorted(int(batch) for batch in benchmarks.keys())

    first_modes = benchmarks[str(batches[0])]
    if not isinstance(first_modes, dict) or not first_modes:
        raise ValueError("summary.json first benchmark row is invalid")

    preferred_order = ["eager", "compile", "fused", "auto"]
    mode_names = [name for name in preferred_order if name in first_modes]
    for name in first_modes:
        if name not in mode_names:
            mode_names.append(name)

    median_ms: Dict[str, List[float]] = {mode: [] for mode in mode_names}
    throughput: Dict[str, List[float]] = {mode: [] for mode in mode_names}

    for batch in batches:
        row = benchmarks[str(batch)]
        if not isinstance(row, dict):
            raise ValueError(f"invalid benchmark row for batch={batch}")
        for mode in mode_names:
            values = row.get(mode)
            if not isinstance(values, dict):
                raise ValueError(f"missing mode={mode} in batch={batch}")
            median_ms[mode].append(float(values["median_ms"]))
            throughput[mode].append(float(values["throughput_samples_per_s"]))

    return batches, mode_names, median_ms, throughput


def _plot_grouped_bars(
    batches: List[int],
    mode_names: List[str],
    median_ms: Dict[str, List[float]],
    throughput: Dict[str, List[float]],
    output_path: Path,
) -> None:
    x = np.arange(len(batches), dtype=np.float64)
    width = min(0.22, 0.86 / max(len(mode_names), 1))

    colors = {
        "eager": "#4C78A8",
        "compile": "#F58518",
        "fused": "#54A24B",
        "auto": "#E45756",
    }

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), constrained_layout=True)

    for i, mode in enumerate(mode_names):
        offsets = x + (i - (len(mode_names) - 1) / 2.0) * width
        axes[0].bar(offsets, median_ms[mode], width=width, label=mode, color=colors.get(mode))
        axes[1].bar(offsets, throughput[mode], width=width, label=mode, color=colors.get(mode))

    axes[0].set_yscale("log")
    axes[0].set_title("Latency Comparison by Batch Size (median, ms)")
    axes[0].set_ylabel("Median Latency (ms, log scale)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].set_title("Throughput Comparison by Batch Size")
    axes[1].set_ylabel("Throughput (samples/s)")
    axes[1].set_xlabel("Batch Size")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    tick_labels = [str(batch) for batch in batches]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=max(1, len(mode_names)), frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _build_analysis_markdown(
    batches: List[int],
    mode_names: List[str],
    median_ms: Dict[str, List[float]],
    throughput: Dict[str, List[float]],
) -> str:
    best_latency_rows = []
    best_throughput_rows = []

    fused_to_compile_crossover = None
    if "fused" in mode_names and "compile" in mode_names:
        for idx, batch in enumerate(batches):
            if median_ms["compile"][idx] <= median_ms["fused"][idx]:
                fused_to_compile_crossover = batch
                break

    for idx, batch in enumerate(batches):
        latency_pairs = [(mode, median_ms[mode][idx]) for mode in mode_names]
        best_latency_mode, best_latency_value = min(latency_pairs, key=lambda item: item[1])

        throughput_pairs = [(mode, throughput[mode][idx]) for mode in mode_names]
        best_tp_mode, best_tp_value = max(throughput_pairs, key=lambda item: item[1])

        best_latency_rows.append(f"| {batch} | {best_latency_mode} | {best_latency_value:.4f} |")
        best_throughput_rows.append(f"| {batch} | {best_tp_mode} | {best_tp_value:.2f} |")

    lines = [
        "# 1-1024 Batch 对比分析",
        "",
        "## 关键结论",
        "",
    ]

    if fused_to_compile_crossover is None:
        lines.append("- 在本次数据里，fused 在所有 batch 的延迟都不高于 compile。")
    else:
        lines.append(f"- fused 与 compile 的延迟拐点约在 batch={fused_to_compile_crossover}。")

    lines.extend(
        [
            "- 小 batch（通常 <=64）中，fused/auto 往往受益于更少 kernel launch 与中间张量访存。",
            "- 大 batch（通常 >=128）中，compile/auto 更容易获胜，说明算力利用率与编译优化开始主导。",
            "",
            "## 各 batch 最优延迟模式",
            "",
            "| batch | best_mode | median_ms |",
            "| --- | --- | --- |",
            *best_latency_rows,
            "",
            "## 各 batch 最优吞吐模式",
            "",
            "| batch | best_mode | throughput_samples_per_s |",
            "| --- | --- | --- |",
            *best_throughput_rows,
            "",
        ]
    )

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot benchmark comparison bars from summary.json")
    parser.add_argument("--input", type=str, default="results/summary.json", help="path to benchmark summary.json")
    parser.add_argument(
        "--output",
        type=str,
        default="results/latency_throughput_comparison_1_1024.png",
        help="output image path",
    )
    parser.add_argument(
        "--analysis-md",
        type=str,
        default="results/bar_analysis.md",
        help="output analysis markdown path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    analysis_path = Path(args.analysis_md)

    summary = _load_summary(input_path)
    batches, mode_names, median_ms, throughput = _extract_metrics(summary)

    _plot_grouped_bars(batches, mode_names, median_ms, throughput, output_path)

    analysis = _build_analysis_markdown(batches, mode_names, median_ms, throughput)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.write_text(analysis + "\n", encoding="utf-8")

    print(f"Saved chart: {output_path}")
    print(f"Saved analysis: {analysis_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
