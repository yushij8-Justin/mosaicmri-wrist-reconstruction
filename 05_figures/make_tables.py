"""Build the manuscript tables from independently verified S4 outputs."""

import csv
import json
from collections import Counter
from pathlib import Path


FIGURES = Path(__file__).resolve().parent
RESULTS = FIGURES.parent / "04_analysis" / "results"
METRICS = (
    ("nge", "NGE", 3, False),
    ("psnr", "PSNR (dB)", 2, True),
    ("ssim", "SSIM", 3, True),
    ("nmse", "NMSE", 3, False),
)
METHODS = ("varnet", "espirit", "zero_fill")
ORIENTATIONS = {"AXIAL": "Axial", "CORONAL": "Coronal", "SAGITTAL": "Sagittal"}
CONTRASTS = {
    "PD_FS": "Fat-suppressed proton density weighted",
    "T1": "T1 weighted",
    "T2_FS": "Fat-suppressed T2 weighted",
}


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def load_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def markdown_table(header, rows):
    return "\n".join(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in (header, tuple(":---" if i == 0 else "---:" for i in range(len(header))), *rows)
    )


def formatted(value, digits, signed=False):
    sign = "+" if signed else ""
    return f"{float(value):{sign}.{digits}f}".replace("-", "−")


def averaged(value, sd, digits):
    return f"{formatted(value, digits)} ± {formatted(sd, digits)}"


def interval(lower, upper, digits):
    return f"{formatted(lower, digits)} to {formatted(upper, digits)}"


def write(name, value):
    (FIGURES / name).write_text(value.strip() + "\n", encoding="utf-8")


def main():
    summary, flow, verification = [load_json(name) for name in ("summary.json", "flow.json", "verification.json")]
    paired = load_csv("paired_differences.csv")
    volumes = {(row["volume_id"], row["method"]): row for row in load_csv("volume_metrics.csv")}
    n = flow["complete_pair_volumes"]
    if verification["status"] != "verified" or verification["complete_pair_volumes"] != n or len(paired) != n:
        raise ValueError("S4 verification and complete pair counts must match.")
    primary = summary["primary"]
    secondary = {item["metric"]: item for item in summary["secondary"]}
    means = {
        (item["method"], item["metric"]): item for item in summary["method_descriptives"]
        if item["scope"] == "complete_pairs"
    }

    cohort_rows = [
        ("Wrist acquisition volumes", n),
        ("Slices", flow["complete_pair_slices"]),
    ]
    for field, title, labels in (
        ("orientation", "Imaging plane", ORIENTATIONS), ("contrast", "Image contrast", CONTRASTS),
    ):
        counts = Counter(row[field] for row in paired)
        cohort_rows.append((f"**{title}**", ""))
        cohort_rows.extend((label, counts[name]) for name, label in labels.items())
    write("table_1_cohort.md", "Table 1. Characteristics of the wrist MRI test set\n\n"
          + markdown_table(("Characteristic", "Count"), cohort_rows)
          + "\n\nOrientation and contrast counts refer to acquisition volumes.")

    comparison = []
    for metric, label, digits, _ in METRICS:
        stats = [
            averaged(means[(method, metric)]["finite_mean"], means[(method, metric)]["finite_sd"], digits)
            for method in METHODS
        ]
        if metric == "nge":
            effect, bounds = primary["mean_difference"], primary["t_ci95"]
        else:
            entry = secondary[metric]
            effect = entry["mean_difference"]
            bounds = entry["t_ci95_lower"], entry["t_ci95_upper"]
        comparison.append((label, *stats, formatted(effect, digits, signed=True), interval(*bounds, digits)))
    write("table_2_reconstruction.md", "Table 2. Volume-level reconstruction fidelity after 8× retrospective undersampling\n\n"
          + markdown_table(("Metric", "VarNet", "ESPIRiT", "Zero fill", "Paired mean difference", "95% CI"), comparison)
          + f"\n\nMethod values are mean ± SD across {n} matched volumes. Paired differences are VarNet minus ESPIRiT."
          + " The NGE interval corresponds to the primary analysis. PSNR, SSIM and NMSE intervals are descriptive."
          + " Zero fill is a descriptive comparator. Lower NGE and NMSE and higher PSNR and SSIM indicate closer agreement with the reference.")

    subgroups = []
    effects = ("nge_varnet", "nge_espirit", "nge_difference")
    source = {(row["stratum"], row["level"], row["effect"]): row for row in load_csv("subgroups.csv")}
    for field, title, labels in (("orientation", "Imaging plane", ORIENTATIONS), ("contrast", "Image contrast", CONTRASTS)):
        subgroups.append((f"**{title}**", "", "", "", ""))
        for level, label in labels.items():
            rows = [source[(field, level, effect)] for effect in effects]
            subgroups.append((label, rows[0]["n_defined"], *(
                averaged(row["finite_mean"], row["finite_sd"], 3) for row in rows
            )))
    write("table_s1_strata.md", "Table S1. Descriptive NGE summaries by imaging plane and contrast\n\n"
          + markdown_table(("Stratum", "Volumes", "VarNet", "ESPIRiT", "Paired difference"), subgroups)
          + "\n\nValues are mean ± SD. Paired differences are VarNet minus ESPIRiT. The strata are descriptive.")

    # Keep the rounded article values traceable to exact statistics and coded directions.
    source_values = {}
    for metric, _, digits, higher in METRICS:
        direction = Counter()
        for row in paired:
            vid = row["volume_id"]
            left, right = [float(volumes[(vid, method)][metric]) for method in ("zero_fill", "espirit")]
            favored = "tie" if left == right else "zero_fill" if (left > right) == higher else "espirit"
            direction[favored] += 1
        source_values[metric] = {
            "mean_sd": {method: [formatted(means[(method, metric)][field], digits)
                                 for field in ("finite_mean", "finite_sd")] for method in METHODS},
            "zero_fill_vs_espirit_volume_counts": {k: direction[k] for k in ("zero_fill", "espirit", "tie")},
        }
    source_values["primary"] = {
        "n": n,
        "mean_difference": formatted(primary["mean_difference"], 3),
        "t_ci95": [formatted(x, 3) for x in primary["t_ci95"]],
        "bootstrap_ci95": [formatted(x, 3) for x in primary["bootstrap_ci95"]],
        "median_difference": formatted(primary["median_difference"], 3),
        "iqr": [formatted(primary[field], 3) for field in ("q1", "q3")],
        "p_exact": primary["p_two_sided"],
        "p_display": f"{0.001:.3f}" if primary["p_two_sided"] < 0.001 else f"{primary['p_two_sided']:.3f}",
        "n_lower_varnet": sum(float(row["nge_difference"]) < 0 for row in paired),
    }
    source_values["secondary"] = {
        metric: {"mean_difference": formatted(values["mean_difference"], digits),
                 "t_ci95": [formatted(values[field], digits) for field in ("t_ci95_lower", "t_ci95_upper")],
                 "n_finite": values["n_finite_pairs"], "n_agree_with_nge": values["agree"]}
        for metric, _, digits, _ in METRICS[1:] for values in (secondary[metric],)
    }
    (RESULTS / "manuscript_display_values.json").write_text(
        json.dumps(source_values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
