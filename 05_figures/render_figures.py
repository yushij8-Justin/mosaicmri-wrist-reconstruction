#!/usr/bin/env python3
"""Render manuscript figures from locked S4 CSV and JSON reports."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator


FIGURES = Path(__file__).resolve().parent
RESULTS = FIGURES.parent / "04_analysis" / "results"
INK = "#1b2631"
GRAY = "#52606d"
LINE = "#8695a3"
GRID = "#e3e9ed"
BLUE = "#00669c"
ORANGE = "#ac4e16"
METHODS = (
    ("varnet", "VarNet", BLUE, "o"),
    ("espirit", "ESPIRiT", ORANGE, "s"),
    ("zero_fill", "Zero-filled\n(descriptive)", GRAY, "^"),
)
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": LINE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flow_figure(flow):
    upstream = flow["input_flow"]
    anatomy = upstream["archive_anatomy_counts"]
    archive_count = upstream["archive_hdf5_volumes"]
    candidates = flow["wrist_candidate_volumes"]
    eligible = flow["input_eligible_volumes"]
    slices = flow["input_eligible_slices"]
    excluded = flow["input_excluded_volumes"]
    complete = flow["complete_pair_volumes"]
    if not (archive_count == sum(anatomy.values()) and candidates == anatomy["wrist"]
            and candidates == eligible + excluded):
        raise ValueError("Flow counts do not reconcile.")
    other_anatomies = ", ".join(
        f"{count} {label}" for label, count in sorted(anatomy.items()) if label != "wrist"
    )
    other_total = archive_count - candidates

    fig = Figure(figsize=(7.15, 4.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1), frame_on=False)
    ax.set_axis_off()

    def box(center, width, height, title, detail, *, highlight=False, muted=False):
        x, y = center
        face = "#ebf4fb" if highlight else "white"
        edge = BLUE if highlight else LINE
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.005,rounding_size=0.012",
            facecolor=face, edgecolor=edge, linewidth=0.85, zorder=2,
        ))
        ax.text(x, y + 0.019, title, ha="center", va="center",
                fontsize=9.5, weight="bold", zorder=3)
        ax.text(x, y - 0.024, detail, ha="center", va="center",
                fontsize=8.5, color=GRAY if muted else INK, zorder=3)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, zorder=1, arrowprops={
            "arrowstyle": "-|>", "color": LINE, "lw": 0.95, "mutation_scale": 9,
            "shrinkA": 0, "shrinkB": 0,
        })

    main_x = 0.395
    box((main_x, 0.902), 0.49, 0.129, "Combined MosaicMRI test archive",
        f"{archive_count} acquisition volumes")
    box((main_x, 0.710), 0.49, 0.119, "Wrist-labelled candidates",
        f"{candidates} volumes", highlight=True)
    box((0.832, 0.805), 0.255, 0.122, "Other anatomy",
        f"{other_total} volumes ({other_anatomies})", muted=True)
    box((main_x, 0.518), 0.49, 0.133, "Eligible after input QC",
        f"{eligible} volumes, {slices} slices  ·  {excluded} excluded")
    arrow((main_x, 0.834), (main_x, 0.774))
    arrow((main_x, 0.805), (0.697, 0.805))
    arrow((main_x, 0.645), (main_x, 0.590))
    ax.text(0.419, 0.407, "Shared 8× mask", ha="left", va="center", fontsize=8.5, color=GRAY)
    ax.plot([main_x, main_x], [0.447, 0.377], color=LINE, linewidth=0.95, zorder=1)
    ax.plot([0.225, 0.826], [0.377, 0.377], color=LINE, linewidth=0.95, zorder=1)
    method_x = (0.225, 0.565, 0.826)
    for (key, _, _, _), x, title in zip(
        METHODS, method_x, ("VarNet", "ESPIRiT + TV", "Zero-filled RSS"), strict=True,
    ):
        counts = flow["methods"][key]
        if counts["attempted_volumes"] != eligible:
            raise ValueError("Method attempt count differs from input-eligible count.")
        detail = (
            f'{counts["successful_volumes"]} volumes, descriptive' if key == "zero_fill"
            else f'{counts["successful_volumes"]} successful, {counts["failed_volumes"]} failed'
        )
        arrow((x, 0.377), (x, 0.329))
        box((x, 0.263), 0.239, 0.123, title, detail, muted=key == "zero_fill")
    for x in method_x[:2]:
        ax.plot([x, x], [0.196, 0.164], color=LINE, linewidth=0.95, zorder=1)
    ax.plot(method_x[:2], [0.164, 0.164], color=LINE, linewidth=0.95, zorder=1)
    arrow((main_x, 0.164), (main_x, 0.131))
    box((main_x, 0.075), 0.49, 0.105, "Complete paired analysis",
        f'{complete} volumes, {flow["complete_pair_slices"]} slices', highlight=True)
    return fig


def nge_figure(rows, primary):
    values = np.sort([float(row["nge_difference"]) for row in rows])
    lower, upper = primary["t_ci95"]
    mean = primary["mean_difference"]
    if (len(values) != primary["n"] or not np.isfinite(values).all()
            or not np.isclose(values.mean(), mean, rtol=0, atol=1e-12)):
        raise ValueError("Individual NGE differences do not reproduce the primary mean.")
    fig = Figure(figsize=(6.3, 4.85))
    layout = fig.add_gridspec(
        2, 1, height_ratios=[5.8, 1], hspace=0.07,
        left=0.19, right=0.976, bottom=0.137, top=0.935,
    )
    individual = fig.add_subplot(layout[0])
    overall = fig.add_subplot(layout[1], sharex=individual)
    ranks = np.arange(1, len(values) + 1)
    for ax in (individual, overall):
        ax.axvline(0, linestyle=(0, (3.2, 2.2)), color=GRAY, lw=0.9, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    individual.hlines(ranks, np.minimum(values, 0), np.maximum(values, 0), color="#ccdce8", lw=0.8)
    individual.scatter(values, ranks, s=24, color=BLUE, edgecolors="white", linewidths=0.4, zorder=3)
    individual.set_ylim(len(values) + 0.8, 0.2)
    individual.set_yticks([])
    individual.set_ylabel("Wrist volumes\n(ordered by difference)", labelpad=11)
    individual.spines[["left", "bottom"]].set_visible(False)
    individual.tick_params(axis="x", labelbottom=False, bottom=False)
    individual.text(
        0.01, 1.021, "Lower NGE with VarNet",
        transform=individual.transAxes, color=GRAY, fontsize=8.5,
    )
    overall.errorbar(
        mean, 0.5, xerr=[[mean - lower], [upper - mean]], fmt="D", color=INK,
        markersize=4.3, capsize=3.2, elinewidth=1.35, zorder=3,
    )
    overall.set_ylim(0, 1)
    overall.set_yticks([0.5], ["Paired mean\n(95% t CI)"])
    overall.tick_params(axis="y", length=0, pad=9)
    overall.spines["left"].set_visible(False)
    min_x, max_x = min(values.min(), lower, 0), max(values.max(), upper, 0)
    x_margin = max(0.025, 0.065 * (max_x - min_x))
    overall.set_xlim(min_x - x_margin, max_x + x_margin)
    overall.xaxis.set_major_locator(MaxNLocator(nbins=7))
    overall.set_xlabel("Normalized gradient error difference (VarNet − ESPIRiT)", labelpad=9)
    return fig


def metric_groups(volume_rows, descriptive_rows, expected_counts):
    metrics = ("psnr", "ssim", "nmse")
    summaries = {
        (row["method"], row["metric"]): row
        for row in descriptive_rows if row["scope"] == "all_candidates"
    }
    groups = {}
    for name, _, _, _ in METHODS:
        rows = [row for row in volume_rows if row["method"] == name and row["status"] == "ok"]
        if (len({row["volume_id"] for row in rows}) != len(rows)
                or len(rows) != expected_counts[name]["successful_volumes"]):
            raise ValueError(f"Volume and flow reports disagree for {name}.")
        for metric in metrics:
            values = np.sort([float(row[metric]) for row in rows])
            finite = values[np.isfinite(values)]
            summary = summaries[name, metric]
            n_infinite = int(np.isposinf(values).sum())
            mean, sd = (
                float(summary[key]) if summary[key] else None for key in ("finite_mean", "finite_sd")
            )
            if (len(values) != len(finite) + n_infinite
                    or (metric != "psnr" and n_infinite)
                    or len(values) != int(summary["n_defined"]) or len(finite) != int(summary["n_finite"])
                    or n_infinite != int(summary["n_positive_infinity"])
                    or (len(finite) and not np.isclose(finite.mean(), mean))
                    or (len(finite) > 1 and not np.isclose(finite.std(ddof=1), sd))):
                raise ValueError(f"Summary and individual values disagree for {name}/{metric}.")
            groups[name, metric] = (finite, mean, sd, n_infinite)
    return groups


def secondary_figure(groups):
    fig = Figure(figsize=(7.2, 3.42))
    panels = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.157, right=0.976, bottom=0.265, top=0.858, wspace=0.23)
    metrics = (("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("nmse", "NMSE"))
    rng = np.random.Generator(np.random.PCG64(20261031))
    for ax, (metric, title), letter in zip(panels, metrics, "ABC", strict=True):
        ax.set_title(title, loc="center", fontsize=10, weight="bold", pad=9)
        ax.text(0, 1.062, letter, transform=ax.transAxes, fontsize=10, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        ax.set_ylim(2.60, -0.60)
        ax.set_yticks(list(range(len(METHODS))), [row[1] for row in METHODS])
        for row, (name, _, color, marker) in enumerate(METHODS):
            points, mean, sd, n_infinite = groups[name, metric]
            offsets = rng.permutation(np.linspace(-0.105, 0.105, len(points)))
            ax.scatter(
                points, row + 0.13 + offsets, marker=marker, s=19,
                color=color, alpha=0.78, linewidths=0.3, edgecolors="white", zorder=3,
            )
            if mean is not None:
                ax.errorbar(
                    mean, row - 0.16, xerr=sd, fmt="D", markersize=4.3,
                    color=INK, elinewidth=1.15, capsize=2.8, zorder=4,
                )
            if n_infinite:
                ax.text(0.99, row + 0.32, f"+∞ × {n_infinite}",
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
        ax.margins(x=0.07)
    handles = [
        Line2D([], [], linestyle="none", marker="o", color=GRAY, markersize=4.5),
        Line2D([], [], linestyle="-", marker="D", color=INK, markersize=4, linewidth=1.1),
    ]
    fig.legend(
        handles, ["Individual volume", "Mean ± SD"], ncols=2,
        loc="lower center", bbox_to_anchor=(0.57, 0.055), frameon=False, fontsize=8.5,
    )
    return fig


def save(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=350)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=FIGURES)
    args = parser.parse_args()
    flow = read_json(args.results / "flow.json")
    primary = read_json(args.results / "summary.json")["primary"]
    paired = read_csv(args.results / "paired_differences.csv")
    volumes = read_csv(args.results / "volume_metrics.csv")
    methods = read_csv(args.results / "method_descriptives.csv")
    if (len({row["volume_id"] for row in paired}) != len(paired)
            or len(paired) != flow["complete_pair_volumes"]):
        raise ValueError("Paired volume count differs from the flow report.")
    groups = metric_groups(volumes, methods, flow["methods"])
    args.output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        save(flow_figure(flow), args.output / "figure_1_flow")
        save(nge_figure(paired, primary), args.output / "figure_2_paired_nge")
        save(secondary_figure(groups), args.output / "figure_3_secondary_metrics")


if __name__ == "__main__":
    main()
