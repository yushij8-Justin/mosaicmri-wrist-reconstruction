#!/usr/bin/env python3
"""Independently audit completed local S4 results using coded records only."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats


METHODS = ("varnet", "espirit", "zero_fill")
METRICS = ("nge", "psnr", "ssim", "nmse")
BOOTSTRAP_SEED = 20261031
BOOTSTRAP_REPLICATES = 10_000


class VerificationError(Exception):
    """Messages describe an aggregate check and never include row identifiers."""


def require(condition, check):
    if not condition:
        raise VerificationError(check)


def same(actual, expected, check):
    if isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), check)
        for a, b in zip(actual, expected, strict=True):
            same(a, b, check)
    elif expected is None:
        require(actual is None or actual == "", check)
    elif isinstance(expected, bool):
        require(actual is expected, check)
    elif isinstance(expected, int):
        require(actual == expected or actual == str(expected), check)
    elif isinstance(expected, (float, np.floating)):
        require(math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-12), check)
    else:
        require(actual == expected, check)


def compare(actual, expected, check):
    for key, value in expected.items():
        same(actual[key], value, f"{check}: {key}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index_rows(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    require(len(result) == len(rows), "Duplicate CSV keys")
    return result


def verify_mask(row, report):
    width = row["kspace_shape"][-1]
    lines = (width + 4) // 8
    acs = (4 * width + 50) // 100
    start = (width - acs + 1) // 2
    center = np.arange(start, start + acs)
    outside = np.flatnonzero(~np.isin(np.arange(width), center))
    seed = int.from_bytes(hashlib.sha256(row["basename"].encode("utf-8")).digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    mask = np.zeros(width, dtype=np.uint8)
    mask[np.r_[center, rng.choice(outside, lines - acs, replace=False)]] = 1
    compare(report, {"acs_lines": acs, "sampled_lines": lines,
                     "effective_acceleration": width / lines,
                     "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}, "Mask log")


def verify_method(volume, slices, shape):
    states = [row["status"] for row in slices]
    status = volume["status"]
    if status == "ok":
        require(states == ["ok"] * len(slices), "Successful method lacks all slices")
        require(not volume["error_code"] and not volume["failed_slice_index"], "Successful method has a failure code")
    else:
        require(status == "failed" and states.count("failed") == 1, "Invalid method failure record")
        failed = int(volume["failed_slice_index"])
        require(0 <= failed < len(slices), "Method failure index outside the volume")
        require(states == ["ok"] * failed + ["failed"] + ["not_run"] * (len(slices) - failed - 1),
                "Invalid propagation of slice failure to the volume")
        require(volume["error_code"] and volume["error_code"] == slices[failed]["error_code"],
                "Slice and volume failure reasons disagree")
        require(all(not volume[metric] for metric in METRICS), "Failed method has volume metrics")
    successful = []
    for row in slices:
        retries = row["retries"] or ""
        require(retries in ("", "bart_resource_signal", "memory", "torch_memory")
                and (row["status"] != "not_run" or not retries), "Invalid slice retry")
        if row["status"] != "ok":
            require((row["status"] == "failed") == bool(row["error_code"]), "Invalid slice error code")
            require(all(not row.get(key) for key in ("nge", "ssim", "error_energy", "reference_energy", "voxels")),
                    "Failed or skipped slice has metrics")
            continue
        require(not row["error_code"], "Successful slice has a failure code")
        values = {key: float(row[key]) for key in ("nge", "ssim", "error_energy", "reference_energy")}
        require(all(math.isfinite(value) for value in values.values()), "Nonfinite slice statistic")
        require(values["nge"] >= 0 and values["error_energy"] >= 0 and values["reference_energy"] > 0
                and int(row["voxels"]) == math.prod(shape[-2:]), "Invalid slice sufficient statistics")
        successful.append(values)
    if status != "ok":
        return None
    error = math.fsum(row["error_energy"] for row in successful)
    energy = math.fsum(row["reference_energy"] for row in successful)
    compare(volume, {"nge": float(np.mean([row["nge"] for row in successful])),
                     "ssim": float(np.mean([row["ssim"] for row in successful])),
                     "nmse": error / energy}, "Volume metric versus slice aggregation")
    psnr = float(volume["psnr"])
    require(math.isfinite(psnr) if error else psnr == math.inf, "PSNR does not match exact-match status")
    # Each finite PSNR implies the same RSS peak. Check pairing without reading raw pixels.
    return psnr + 10 * math.log10(error / math.prod(shape)) if error else None


def paired_inference(left, right):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    n = len(delta)
    summary = {"n": n, "mean_difference": None, "median_difference": None, "q1": None, "q3": None,
               "sample_sd": None, "t_ci95": None, "p_two_sided": None, "bootstrap_ci95": None,
               "inference_status": "insufficient_pairs"}
    if n:
        q1, med, q3 = np.percentile(delta, (25, 50, 75), method="linear")
        summary.update(mean_difference=float(delta.mean()), median_difference=med, q1=q1, q3=q3)
    if n >= 2:
        rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
        draw = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
        summary["bootstrap_ci95"] = np.percentile(delta[draw].mean(axis=1), (2.5, 97.5), method="linear").tolist()
        summary["sample_sd"] = 0.0 if np.ptp(delta) == 0 else float(delta.std(ddof=1))
        if summary["sample_sd"]:
            test = stats.ttest_rel(left, right)
            summary.update(t_ci95=list(test.confidence_interval(0.95)), p_two_sided=test.pvalue, inference_status="ok")
        else:
            summary["inference_status"] = "zero_sample_variance"
    return summary


def decision(interval):
    if interval is None:
        return "unavailable"
    if all(x < 0 for x in interval):
        return "lower_nge_varnet"
    if all(x > 0 for x in interval):
        return "lower_nge_espirit"
    return "includes_zero"


def verify_secondary(pairs, report, summary):
    indexed = index_rows(report, ("metric",))
    json_rows = index_rows(summary, ("metric",))
    require(set(indexed) == set(json_rows) == {(key,) for key in METRICS[1:]}, "Secondary endpoints differ")
    nge_sign = np.sign([float(row["nge_difference"]) for row in pairs])
    for metric in METRICS[1:]:
        a = np.array([float(row[f"{metric}_varnet"]) for row in pairs])
        b = np.array([float(row[f"{metric}_espirit"]) for row in pairs])
        finite = np.isfinite(a) & np.isfinite(b)
        # Comparisons also handle +Inf versus finite without subtracting infinities.
        sign = (a > b).astype(int) - (a < b).astype(int)
        if metric != "nmse":
            sign *= -1
        tied = (sign == 0) | (nge_sign == 0)
        labels = np.where(tied, "tie", np.where(sign == nge_sign, "agree", "opposite"))
        require([row[f"{metric}_direction_vs_nge"] for row in pairs] == labels.tolist(),
                "Secondary direction differs on paired records")
        inference = paired_inference(a[finite], b[finite])
        lo, hi = inference["t_ci95"] or (None, None)
        expected = {
            "n_complete_pairs": len(pairs), "n_defined_pairs": len(pairs),
            "n_finite_pairs": int(finite.sum()), "n_pairs_with_positive_infinity": int((~finite).sum()),
            "mean_difference": inference["mean_difference"], "t_ci95_lower": lo, "t_ci95_upper": hi,
            "interval_status": inference["inference_status"], "agree": int((labels == "agree").sum()),
            "opposite": int((labels == "opposite").sum()), "tie": int(tied.sum()),
            "nge_ties": int((nge_sign == 0).sum()), "secondary_ties": int((sign == 0).sum()),
            "both_tied": int(((nge_sign == 0) & (sign == 0)).sum()),
        }
        compare(indexed[(metric,)], expected, "Secondary CSV summary")
        compare(json_rows[(metric,)], expected, "Secondary JSON summary")


def descriptions(values):
    finite = [v for v in values if math.isfinite(v)]
    q = np.percentile(finite, [25, 50, 75], method="linear") if finite else [None] * 3
    return {
        "n_defined": len(values), "n_finite": len(finite), "n_positive_infinity": values.count(math.inf),
        "finite_mean": float(np.mean(finite)) if finite else None,
        "finite_sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
        "finite_q1": q[0], "finite_median": q[1], "finite_q3": q[2],
    }


def verify_descriptions(results, summary, volumes, by_id, pairs):
    fields = ("scope", "method", "metric")
    report = index_rows(read_csv(results / "method_descriptives.csv"), fields)
    json_rows = index_rows(summary, fields)
    expected_keys = set()
    for scope, ids in (("all_candidates", by_id), ("complete_pairs", [row["volume_id"] for row in pairs])):
        for method in METHODS:
            for metric in METRICS:
                values = [float(volumes[(vid, method)][metric]) for vid in ids if volumes[(vid, method)]["status"] == "ok"]
                key = (scope, method, metric)
                expected_keys.add(key)
                expected = {"n_scope": len(ids), **descriptions(values)}
                compare(report[key], expected, "Method descriptives CSV")
                compare(json_rows[key], expected, "Method descriptives JSON")
    require(set(report) == set(json_rows) == expected_keys, "Unexpected method descriptives rows")
    subgroups = index_rows(read_csv(results / "subgroups.csv"), ("stratum", "level", "effect"))
    expected_keys = set()
    for stratum in ("orientation", "contrast"):
        for level in {row[stratum] for row in pairs}:
            for effect in ("nge_varnet", "nge_espirit", "nge_difference"):
                key = (stratum, level, effect)
                expected_keys.add(key)
                values = [float(row[effect]) for row in pairs if row[stratum] == level]
                compare(subgroups[key], descriptions(values), "Prespecified stratum summary")
    require(set(subgroups) == expected_keys, "Unexpected subgroup rows")


def verify(paper):
    data = paper / "03_data"
    analysis = paper / "04_analysis"
    results = analysis / "results"
    s3_path = data / "raw" / "wrist_s3_manifest.json"
    progress = read_json(data / "raw" / "wrist_s4" / "progress.json")
    require(progress.get("status") == "complete", "Analysis progress is incomplete")
    manifest = read_json(data / "manifest.json")
    require(digest(s3_path) == manifest["private_manifest_sha256"], "S3 manifest digest mismatch")
    require(digest(data / "flow.json") == manifest["flow_sha256"], "S3 flow digest mismatch")
    s3 = read_json(s3_path)
    input_flow = read_json(data / "flow.json")
    provenance = read_json(results / "provenance.json")
    require(digest(paper / "02_design" / "sap.md") == s3["sap_sha256"] == provenance["sap_sha256"],
            "Frozen SAP digest mismatch")
    require(provenance["private_s3_manifest_sha256"] == manifest["private_manifest_sha256"]
            and provenance["archive_sha256"] == manifest["archive_sha256"] == s3["archive_sha256"],
            "S4 source provenance mismatch")
    rows = s3["volumes"]
    by_id = {row["volume_id"]: row for row in rows}
    eligible = {key: row for key, row in by_id.items() if row["eligible"]}
    n_slices = sum(row["kspace_shape"][0] for row in eligible.values())
    require(len(by_id) == len(rows), "Duplicate S3 volume ID")
    compare(progress, {"candidates_processed": len(rows), "candidates_total": len(rows),
                       "slices_checkpointed": n_slices, "eligible_slices": n_slices}, "Completion counters")
    compare(input_flow, {"wrist_candidate_volumes": len(rows),
                         "wrist_input_excluded_volumes": len(rows) - len(eligible),
                         "wrist_input_eligible_volumes": len(eligible),
                         "wrist_input_eligible_slices": n_slices}, "S3 counts")
    volumes = index_rows(read_csv(results / "volume_metrics.csv"), ("volume_id", "method"))
    slices = index_rows(read_csv(results / "slice_metrics.csv"), ("volume_id", "method", "slice_index"))
    masks = index_rows(read_csv(results / "mask_log.csv"), ("volume_id",))
    require(set(volumes) == {(vid, method) for vid in by_id for method in METHODS}, "Volume method roster mismatch")
    require(set(masks) == {(vid,) for vid in eligible}, "Mask volume roster mismatch")
    require(set(slices) == {(vid, method, str(i)) for vid, row in eligible.items() for method in METHODS
                             for i in range(row["kspace_shape"][0])}, "Slice method roster mismatch")

    for vid, row in by_id.items():
        recorded_slices = (row.get("kspace_shape") or [0])[0]
        if row["eligible"]:
            verify_mask(row, masks[(vid,)])
        implied_peaks = []
        for method in METHODS:
            volume = volumes[(vid, method)]
            compare(volume, {"input_status": "eligible" if row["eligible"] else "excluded",
                             "input_error_code": "|".join(row["exclusion_reasons"]), "slices": recorded_slices,
                             "orientation": row["orientation"] or "unrecorded",
                             "contrast": row["contrast"] or "unrecorded"}, "Volume identity or input QC fields")
            if row["eligible"]:
                peak = verify_method(volume, [slices[(vid, method, str(i))] for i in range(recorded_slices)], row["rss_shape"])
                if peak is not None:
                    implied_peaks.append(peak)
            else:
                require(volume["status"] == "not_run" and all(not volume[key] for key in METRICS),
                        "Input exclusion was reconstructed or assigned metrics")
        require(not implied_peaks or np.allclose(implied_peaks, implied_peaks[0], rtol=1e-10, atol=1e-10),
                "Methods imply different reference peaks used for PSNR")

    pairs = read_csv(results / "paired_differences.csv")
    complete = sorted(vid for vid in eligible if all(volumes[(vid, method)]["status"] == "ok" for method in METHODS[:2]))
    require([row["volume_id"] for row in pairs] == complete, "Complete pairs or stable sort order mismatch")
    for row in pairs:
        vid = row["volume_id"]
        compare(row, {key: volumes[(vid, METHODS[0])][key] for key in ("slices", "orientation", "contrast")}, "Pair metadata")
        for metric in METRICS:
            a, b = (float(volumes[(vid, method)][metric]) for method in METHODS[:2])
            delta = a - b if math.isfinite(a) and math.isfinite(b) else None
            compare(row, {f"{metric}_varnet": a, f"{metric}_espirit": b, f"{metric}_difference": delta},
                    "Pair against matching volume metrics")
    flow = read_json(results / "flow.json")
    require(flow["input_flow"] == input_flow, "S4 embedded S3 flow differs")
    s3_status = Counter((volumes[(vid, "varnet")]["status"], volumes[(vid, "espirit")]["status"]) for vid in eligible)
    excluded = [row for row in rows if not row["eligible"]]
    excluded_slices = [(row.get("kspace_shape") or [0])[0] for row in excluded]
    compare(flow, {"wrist_candidate_volumes": len(rows), "wrist_candidate_slices": n_slices + sum(excluded_slices),
                   "input_excluded_volumes": len(excluded), "input_excluded_slices": sum(excluded_slices),
                   "input_excluded_volumes_with_unknown_slice_count": excluded_slices.count(0),
                   "input_exclusion_reasons": dict(Counter(reason for row in excluded for reason in row["exclusion_reasons"])),
                   "input_eligible_volumes": len(eligible), "input_eligible_slices": n_slices, "complete_pair_volumes": len(complete),
                   "complete_pair_slices": sum(by_id[vid]["kspace_shape"][0] for vid in complete),
                   "both_methods_failed_volumes": s3_status["failed", "failed"], "varnet_only_failed_volumes": s3_status["failed", "ok"],
                   "espirit_only_failed_volumes": s3_status["ok", "failed"]}, "S4 cohort flow")
    for method in METHODS:
        group = [volumes[(vid, method)] for vid in by_id]
        statuses = Counter(row["status"] for row in group)
        compare(flow["methods"][method], {"attempted_volumes": len(eligible), "successful_volumes": statuses["ok"],
                                         "failed_volumes": statuses["failed"], "not_run_volumes": statuses["not_run"],
                                         "failure_reasons": dict(Counter(row["error_code"] for row in group if row["status"] == "failed"))},
                "S4 flow by method")
    summary = read_json(results / "summary.json")
    left, right = ([float(row[f"nge_{method}"]) for row in pairs] for method in METHODS[:2])
    primary = paired_inference(left, right)
    t_decision = decision(primary["t_ci95"])
    boot_decision = decision(primary["bootstrap_ci95"])
    compare(summary["primary"], {
        **primary, "endpoint": "nge", "difference": "varnet_minus_espirit",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "t_ci95_decision": t_decision, "bootstrap_ci95_decision": boot_decision,
        "ci95_decision_agreement": None if "unavailable" in (t_decision, boot_decision) else t_decision == boot_decision,
    }, "Paired NGE inference")
    verify_secondary(pairs, read_csv(results / "secondary_metrics.csv"), summary["secondary"])
    verify_descriptions(results, summary["method_descriptives"], volumes, by_id, pairs)
    return {"status": "verified", "wrist_candidates": len(rows), "eligible_wrist_volumes": len(eligible),
            "eligible_slices": n_slices, "method_slice_records": len(slices), "verified_masks": len(masks),
            "complete_pair_volumes": len(complete), "primary": primary,
            "psnr_finite_pairs": next(row["n_finite_pairs"] for row in summary["secondary"] if row["metric"] == "psnr")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=Path(__file__).resolve().parents[1])
    try:
        report = verify(parser.parse_args().paper)
    except VerificationError as error:
        sys.exit(f"S4 verification failed: {error}.")
    except (KeyError, TypeError, ValueError, OSError) as error:
        sys.exit(f"S4 verification failed: missing or malformed input ({type(error).__name__}).")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
