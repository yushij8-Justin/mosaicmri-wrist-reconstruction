"""Write private report tables from coded, volume-level reconstruction results."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from paired_metrics import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, paired_summary


METHODS = ("varnet", "espirit", "zero_fill")
METRICS = ("nge", "psnr", "ssim", "nmse")
SECONDARY_METRICS = METRICS[1:]
VOLUME_COLUMNS = (
    "volume_id", "slices", "orientation", "contrast", "input_status",
    "input_error_code", "method", "status", "error_code", "failed_slice_index", *METRICS,
)
PAIR_COLUMNS = (
    "volume_id", "slices", "orientation", "contrast",
    *(
        f"{metric}_{value}"
        for metric in METRICS
        for value in ("varnet", "espirit", "difference")
    ),
    *(f"{metric}_direction_vs_nge" for metric in SECONDARY_METRICS),
)
DESCRIPTIVE_COLUMNS = (
    "n_defined", "n_finite", "n_positive_infinity", "finite_mean", "finite_sd",
    "finite_median", "finite_q1", "finite_q3",
)
SECONDARY_COLUMNS = (
    "metric", "n_complete_pairs", "n_defined_pairs", "n_finite_pairs",
    "n_pairs_with_positive_infinity", "mean_difference", "t_ci95_lower",
    "t_ci95_upper", "interval_status", "agree", "opposite", "tie",
    "nge_ties", "secondary_ties", "both_tied",
)


def _validate_records(records):
    by_id = {}
    for record in records:
        volume_id = record["volume_id"]
        if (not isinstance(volume_id, str) or not volume_id
                or not all(c.isascii() and (c.isalnum() or c in "_-") for c in volume_id)):
            raise ValueError("Expected a coded volume identifier.")
        if volume_id in by_id:
            raise ValueError(f"Duplicate coded volume: {volume_id}.")
        slices = record["slices"]
        if not isinstance(slices, (int, np.integer)) or isinstance(slices, bool) or slices < 0:
            raise ValueError(f"{volume_id}: expected a nonnegative slice count.")
        methods = record["methods"]
        if set(methods) != set(METHODS):
            raise ValueError(f"{volume_id}: expected exactly the three prespecified methods.")
        statuses = {method["status"] for method in methods.values()}
        input_status = record.get(
            "input_status", "excluded" if statuses == {"not_run"} else "eligible"
        )
        if input_status == "eligible":
            if slices < 1 or not statuses <= {"ok", "failed"}:
                raise ValueError(f"{volume_id}: eligible volume lacks slices or method results.")
        elif input_status != "excluded" or statuses != {"not_run"}:
            raise ValueError(f"{volume_id}: excluded volumes must have three not_run statuses.")
        clean_methods = {}
        for name, method in methods.items():
            metrics = method.get("metrics")
            status = method["status"]
            if status == "ok":
                if metrics is None or metrics["slices"] != slices:
                    raise ValueError(f"{volume_id}/{name}: metrics lack the full slice count.")
                metrics = {metric: float(metrics[metric]) for metric in METRICS}
                for metric, value in metrics.items():
                    if not math.isfinite(value) and (metric != "psnr" or value != math.inf):
                        raise ValueError(f"{volume_id}/{name}: invalid {metric} value.")
            elif metrics is not None:
                raise ValueError(f"{volume_id}/{name}: metrics present for {status} method.")
            clean_methods[name] = {
                "status": status, "metrics": metrics, "error_code": method.get("error_code"),
                "failed_slice_index": method.get("failed_slice_index"),
            }
        by_id[volume_id] = {
            "volume_id": volume_id, "slices": int(slices),
            "orientation": record.get("orientation") or "unrecorded",
            "contrast": record.get("contrast") or "unrecorded",
            "input_status": input_status, "input_error_code": record.get("input_error_code"),
            "methods": clean_methods,
        }
    return [by_id[volume_id] for volume_id in sorted(by_id)]


def _describe(values):
    finite = np.array([value for value in values if math.isfinite(value)], dtype=np.float64)
    q1, median, q3 = (
        np.quantile(finite, [0.25, 0.5, 0.75], method="linear").tolist()
        if finite.size else (None, None, None)
    )
    return {
        "n_defined": len(values),
        "n_finite": int(finite.size),
        "n_positive_infinity": values.count(math.inf),
        "finite_mean": float(finite.mean()) if finite.size else None,
        "finite_sd": float(finite.std(ddof=1)) if finite.size > 1 else None,
        "finite_median": median, "finite_q1": q1, "finite_q3": q3,
    }


def _pair_rows(complete):
    rows = []
    for record in complete:
        row = {key: record[key] for key in ("volume_id", "slices", "orientation", "contrast")}
        varnet = record["methods"]["varnet"]["metrics"]
        espirit = record["methods"]["espirit"]["metrics"]
        for metric in METRICS:
            left, right = varnet[metric], espirit[metric]
            row[f"{metric}_varnet"] = left
            row[f"{metric}_espirit"] = right
            row[f"{metric}_difference"] = (
                left - right if math.isfinite(left) and math.isfinite(right) else None
            )
        nge_direction = _favored_method("nge", varnet["nge"], espirit["nge"])
        for metric in SECONDARY_METRICS:
            direction = _favored_method(metric, varnet[metric], espirit[metric])
            row[f"{metric}_direction_vs_nge"] = (
                "tie" if "tie" in (direction, nge_direction)
                else "agree" if direction == nge_direction else "opposite"
            )
        rows.append(row)
    return rows


def _favored_method(metric, varnet, espirit):
    if varnet == espirit:
        return "tie"
    varnet_better = varnet < espirit if metric in ("nge", "nmse") else varnet > espirit
    return "varnet" if varnet_better else "espirit"


def _secondary_summaries(pairs):
    results = []
    for metric in SECONDARY_METRICS:
        # +Inf is orderable for directional agreement. A t interval needs finite differences.
        finite = [row for row in pairs if row[f"{metric}_difference"] is not None]
        difference = paired_summary(
            [row[f"{metric}_varnet"] for row in finite],
            [row[f"{metric}_espirit"] for row in finite],
        )
        agreement = Counter(row[f"{metric}_direction_vs_nge"] for row in pairs)
        ci_lower, ci_upper = difference["t_ci95"] or (None, None)
        nge_ties = [row for row in pairs if row["nge_difference"] == 0.0]
        secondary_ties = sum(
            row[f"{metric}_varnet"] == row[f"{metric}_espirit"] for row in pairs
        )
        results.append({
            "metric": metric, "n_complete_pairs": len(pairs), "n_defined_pairs": len(pairs),
            "n_finite_pairs": len(finite), "n_pairs_with_positive_infinity": len(pairs) - len(finite),
            "mean_difference": difference["mean_difference"], "t_ci95_lower": ci_lower,
            "t_ci95_upper": ci_upper, "interval_status": difference["inference_status"],
            "agree": agreement["agree"], "opposite": agreement["opposite"],
            "tie": agreement["tie"], "nge_ties": len(nge_ties),
            "secondary_ties": secondary_ties,
            "both_tied": sum(
                row[f"{metric}_varnet"] == row[f"{metric}_espirit"] for row in nge_ties
            ),
        })
    return results


def _method_descriptives(records, complete):
    rows = []
    for scope, sample in (("complete_pairs", complete), ("all_candidates", records)):
        for method in METHODS:
            valid = [
                record["methods"][method]["metrics"] for record in sample
                if record["methods"][method]["status"] == "ok"
            ]
            for metric in METRICS:
                rows.append({
                    "scope": scope, "method": method, "metric": metric,
                    "n_scope": len(sample), **_describe([row[metric] for row in valid]),
                })
    return rows


def _subgroups(pairs):
    rows = []
    for stratum in ("orientation", "contrast"):
        levels = sorted({row[stratum] for row in pairs})
        for level in levels:
            cell = [row for row in pairs if row[stratum] == level]
            for effect in ("nge_varnet", "nge_espirit", "nge_difference"):
                rows.append({
                    "stratum": stratum, "level": level, "effect": effect,
                    **_describe([row[effect] for row in cell]),
                })
    return rows


def _flow(records, complete, input_flow):
    excluded = [row for row in records if row["input_status"] == "excluded"]
    eligible = [row for row in records if row["input_status"] == "eligible"]
    methods = {}
    for name in METHODS:
        counts = Counter(row["methods"][name]["status"] for row in records)
        failures = [
            row for row in records if row["methods"][name]["status"] == "failed"
        ]
        methods[name] = {
            "attempted_volumes": counts["ok"] + counts["failed"],
            "successful_volumes": counts["ok"],
            "failed_volumes": counts["failed"],
            "not_run_volumes": counts["not_run"],
            "failure_reasons": dict(Counter(
                row["methods"][name]["error_code"] or "unspecified" for row in failures
            )),
        }
    status_pairs = Counter(
        (row["methods"]["varnet"]["status"], row["methods"]["espirit"]["status"])
        for row in eligible
    )
    return {
        "input_flow": input_flow,
        "wrist_candidate_volumes": len(records),
        "wrist_candidate_slices": sum(row["slices"] for row in records),
        "input_excluded_volumes": len(excluded),
        "input_excluded_slices": sum(row["slices"] for row in excluded),
        "input_excluded_volumes_with_unknown_slice_count": sum(row["slices"] == 0 for row in excluded),
        "input_exclusion_reasons": dict(Counter(
            reason
            for row in excluded
            for reason in (row["input_error_code"] or "unspecified").split("|")
        )),
        "input_eligible_volumes": len(eligible),
        "input_eligible_slices": sum(row["slices"] for row in eligible),
        "methods": methods,
        "both_methods_failed_volumes": status_pairs["failed", "failed"],
        "varnet_only_failed_volumes": status_pairs["failed", "ok"],
        "espirit_only_failed_volumes": status_pairs["ok", "failed"],
        "complete_pair_volumes": len(complete),
        "complete_pair_slices": sum(row["slices"] for row in complete),
    }


def _interval_decision(interval):
    if interval is None:
        return "unavailable"
    if interval[1] < 0:
        return "lower_nge_varnet"
    if interval[0] > 0:
        return "lower_nge_espirit"
    return "includes_zero"


def _volume_rows(records):
    for record in records:
        for name in METHODS:
            method = record["methods"][name]
            yield {
                **{key: record[key] for key in VOLUME_COLUMNS[:6]},
                **(method["metrics"] or {}),
                "method": name, "status": method["status"], "error_code": method["error_code"],
                "failed_slice_index": method["failed_slice_index"],
            }


def _write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "+Inf" if value == math.inf else value for key, value in row.items()})


def _write_difference_plot(path, pairs):
    with mpl.rc_context({"svg.hashsalt": "mosaicmri-wrist-nge", "svg.fonttype": "none"}):
        fig = Figure(figsize=(7.2, max(2.6, 1.25 + 0.29 * len(pairs))), layout="constrained")
        ax = fig.subplots()
        ax.axvline(0, color="#727b85", linewidth=1, linestyle="--")
        if pairs:
            positions = list(range(len(pairs)))
            ax.scatter(
                [row["nge_difference"] for row in pairs], positions,
                s=25, color="#1c6088", zorder=3,
            )
            ax.set_yticks(positions, [row["volume_id"] for row in pairs])
            ax.invert_yaxis()
        else:
            ax.set_yticks([])
            ax.text(0.5, 0.5, "No complete pairs", ha="center", transform=ax.transAxes)
        ax.set_xlabel("Paired normalized gradient error difference (VarNet − ESPIRiT)")
        ax.set_ylabel("Coded wrist volumes")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, format="svg", metadata={"Date": None})


def write_results(records, output_dir, *, input_flow=None):
    """Summarize coded candidates and replace report files after staging them.

    Each record includes volume_id, slices, orientation, contrast, and a methods
    mapping with varnet, espirit, and zero_fill keys. Each method has a status
    (ok, failed, or not_run), volume metrics for successful outputs, and an
    optional coded error. The optional input_status and pipe-delimited
    input_error_code identify exclusions. For excluded records, slices=0
    represents an unknown count. input_flow carries audited archive-level counts.
    """
    records = _validate_records(records)
    complete = [
        row for row in records
        if all(row["methods"][name]["status"] == "ok" for name in ("varnet", "espirit"))
    ]
    pairs = _pair_rows(complete)
    primary = paired_summary(
        [row["nge_varnet"] for row in pairs], [row["nge_espirit"] for row in pairs],
    )
    primary.pop("differences")
    t_decision = _interval_decision(primary["t_ci95"])
    bootstrap_decision = _interval_decision(primary["bootstrap_ci95"])
    primary.update({
        "endpoint": "nge", "difference": "varnet_minus_espirit",
        "t_ci95_decision": t_decision, "bootstrap_ci95_decision": bootstrap_decision,
        "ci95_decision_agreement": (
            None if "unavailable" in (t_decision, bootstrap_decision)
            else t_decision == bootstrap_decision
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "interval_assumption": (
            "Volumes are treated as independent. Unknown repeat patients may narrow intervals."
        ),
    })
    secondary = _secondary_summaries(pairs)
    descriptives = _method_descriptives(records, complete)
    flow = _flow(records, complete, input_flow)
    summary = {
        "primary": primary, "secondary": secondary, "method_descriptives": descriptives,
        "secondary_direction_rule": (
            "A tie in either metric is counted as a tie. PSNR +Inf ranks above finite "
            "PSNR and ties with +Inf. PSNR differences and intervals require finite pairs."
        ),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".summary-", dir=output_dir) as temp_dir:
        staging = Path(temp_dir)
        _write_csv(staging / "volume_metrics.csv", VOLUME_COLUMNS, _volume_rows(records))
        _write_csv(staging / "paired_differences.csv", PAIR_COLUMNS, pairs)
        _write_csv(staging / "secondary_metrics.csv", SECONDARY_COLUMNS, secondary)
        _write_csv(
            staging / "method_descriptives.csv",
            ("scope", "method", "metric", "n_scope", *DESCRIPTIVE_COLUMNS), descriptives,
        )
        _write_csv(
            staging / "subgroups.csv", ("stratum", "level", "effect", *DESCRIPTIVE_COLUMNS),
            _subgroups(pairs),
        )
        _write_difference_plot(staging / "paired_nge.svg", pairs)
        for name, value in (("flow.json", flow), ("summary.json", summary)):
            (staging / name).write_text(
                json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        for staged in sorted(staging.iterdir(), key=lambda p: (p.name == "summary.json", p.name)):
            staged.chmod(0o600)
            staged.replace(output_dir / staged.name)
    return summary
