"""Run frozen MosaicMRI paired analysis from an approved local S3 manifest."""

import argparse
import csv
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from paired_metrics import aggregate_components, slice_components
from reconstruction_preflight import (
    CHECKPOINT_SHA256, bart_reconstruct, cartesian_mask, crop, load_varnet,
    masked_input, varnet_reconstruct, zero_filled,
)


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RAW = PAPER / "03_data" / "raw"
STATE = RAW / "wrist_s4"
METHODS = ("varnet", "espirit", "zero_fill")
BART_SHA256 = "99e372a1c6706920506e497644d651504b135b7686a05d6905ab2e45ac91194f"


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    def emit(stream):
        json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")

    atomic_write(path, emit)


def locked_inputs(checkpoint, bart, bart_expected_sha256):
    sap = PAPER / "02_design" / "sap.md"
    if not any(line.startswith("Status: FROZEN") for line in sap.read_text().splitlines()):
        raise RuntimeError("S2 requires an author-approved frozen SAP.")
    public_manifest = load_json(PAPER / "03_data" / "manifest.json")
    private_path = RAW / "wrist_s3_manifest.json"
    flow = load_json(PAPER / "03_data" / "flow.json")
    if file_sha(private_path) != public_manifest["private_manifest_sha256"]:
        raise RuntimeError("Private S3 manifest no longer matches the S3 record.")
    private = load_json(private_path)
    sap_hash = file_sha(sap)
    if private["sap_sha256"] != sap_hash:
        raise RuntimeError("S3 input QC was recorded against a different SAP.")
    bart_sha256 = file_sha(bart)
    if file_sha(checkpoint) != CHECKPOINT_SHA256 or bart_sha256 != bart_expected_sha256:
        raise RuntimeError("Checkpoint or BART binary does not match the requested SHA-256.")
    bart_version = subprocess.run(
        [str(bart), "version"], capture_output=True, text=True, check=True, timeout=15,
    ).stdout.strip()
    if bart_sha256 != BART_SHA256 and bart_version != "v1.0.01":
        raise RuntimeError("A local rebuild must report BART v1.0.01.")
    sys_platform = platform.platform()
    packages = ("numpy", "scipy", "h5py", "scikit-image", "fastmri", "torch")
    proc = {
        "sap_sha256": sap_hash,
        "private_s3_manifest_sha256": public_manifest["private_manifest_sha256"],
        "archive_sha256": private["archive_sha256"],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "bart_sha256": bart_sha256,
        "bart_version": bart_version,
        "original_study_bart_binary": bart_sha256 == BART_SHA256,
        "machine": sys_platform,
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "torch_cpu_threads": 4,
        "torch_deterministic_algorithms": True,
        "thread_environment": {name: os.environ.get(name) for name in (
            "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        )},
        "code_sha256": {name: file_sha(HERE / name) for name in (
            "run.py", "paired_metrics.py", "reconstruction_preflight.py",
        )},
    }
    rows = sorted(private["volumes"], key=lambda row: row["volume_id"])
    ids = [row["volume_id"] for row in rows]
    names = [row["basename"] for row in rows]
    if (len(ids) != len(set(ids)) or len(names) != len(set(names))
            or any(not name or Path(name).name != name for name in names)
            or any(not code.isalnum() or not code.startswith("W") for code in ids)):
        raise RuntimeError("Invalid S3 volume mapping.")
    return rows, flow, proc


def run_method(name, operation, reference, peak, shape):
    retries = []
    for attempt in range(2):
        start = time.monotonic()
        try:
            output = operation()
            if output.shape != shape:
                return {"status": "failed", "error_code": "output_shape", "retries": retries}
            if not np.isfinite(output).all():
                return {"status": "failed", "error_code": "nonfinite_output", "retries": retries}
            stats = slice_components(reference, crop(output, reference.shape), peak)
            return {
                "status": "ok", "components": stats, "retries": retries,
                "seconds": round(time.monotonic() - start, 3),
            }
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error_code": "timeout", "retries": retries}
        except subprocess.CalledProcessError as error:
            if error.returncode in (-signal.SIGKILL, -signal.SIGTERM) and attempt == 0:
                retries.append("bart_resource_signal")
                gc.collect()
                continue
            tool = error.cmd[1] if isinstance(error.cmd, list) else "subprocess"
            return {"status": "failed", "error_code": f"{tool}_exit_{error.returncode}", "retries": retries}
        except MemoryError:
            if attempt == 0:
                retries.append("memory")
                gc.collect()
                continue
            return {"status": "failed", "error_code": "memory", "retries": retries}
        except RuntimeError as error:
            message = str(error).lower()
            if name == "varnet" and ("allocate memory" in message or "out of memory" in message) and attempt == 0:
                retries.append("torch_memory")
                gc.collect()
                continue
            return {"status": "failed", "error_code": "runtime_error", "retries": retries}
        except ValueError:
            return {"status": "failed", "error_code": "invalid_output", "retries": retries}
    raise AssertionError("Retry did not terminate.")


def process_volume(row, model, bart, scratch, progress, log=False):
    n_slices = (row.get("kspace_shape") or [0])[0]
    record = {
        "volume_id": row["volume_id"], "slices": n_slices,
        "orientation": row.get("orientation", "UNRECOGNIZED"),
        "contrast": row.get("contrast", "UNRECOGNIZED"),
        "input_status": "eligible" if row["eligible"] else "excluded",
        "input_error_code": "|".join(row["exclusion_reasons"]),
        "methods": {},
    }
    if not row["eligible"]:
        record["methods"] = {name: {"status": "not_run", "metrics": None} for name in METHODS}
        return record, []

    source = RAW / "wrist_test" / row["basename"]
    if not source.is_file() or source.stat().st_size != row["bytes"] or file_sha(source) != row["sha256"]:
        raise RuntimeError("An eligible local H5 differs from its S3 checksum.")
    n_slices, _, height, phase = row["kspace_shape"]
    mask, acs = cartesian_mask(phase, row["basename"])
    record["mask_sha256"] = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    record["acs_lines"] = acs
    record["sampled_lines"] = int(mask.sum())
    record["effective_acceleration"] = phase / int(mask.sum())
    failures = {}
    method_components = {name: [] for name in METHODS}
    slice_rows = []

    with h5py.File(source, "r") as data:
        reference = data["reconstruction_rss"][:]
        peak = float(reference.max())
        for index in range(n_slices):
            path = scratch / "slices" / row["volume_id"] / f"{index:03d}.json"
            if path.exists():
                results = load_json(path)
            else:
                kspace = masked_input(data["kspace"][index], mask)
                operations = {
                    "varnet": lambda: varnet_reconstruct(model, kspace, mask, acs),
                    "espirit": lambda: bart_reconstruct(bart, kspace, mask, acs, scratch=scratch / "bart_tmp"),
                    "zero_fill": lambda: zero_filled(kspace),
                }
                results = {}
                for name, operation in operations.items():
                    results[name] = {"status": "not_run"} if name in failures else run_method(
                        name, operation, reference[index], peak, (height, phase),
                    )
                write_json(path, results)

            for name, entry in results.items():
                status = entry["status"]
                if status == "ok":
                    method_components[name].append(entry["components"])
                elif status == "failed" and name not in failures:
                    failures[name] = {"error_code": entry["error_code"], "failed_slice_index": index}
                slice_rows.append({
                    "volume_id": row["volume_id"], "slice_index": index, "method": name,
                    "status": status, "error_code": entry.get("error_code"),
                    "retries": "|".join(entry.get("retries", [])), "seconds": entry.get("seconds"),
                    **entry.get("components", {}),
                })
            progress(index + 1)
            if log and (index + 1 == n_slices or (index + 1) % 5 == 0):
                print(f"{row['volume_id']}: {index + 1}/{n_slices} slices checkpointed", flush=True)

    for name in METHODS:
        if name in failures:
            record["methods"][name] = {"status": "failed", "metrics": None, **failures[name]}
        else:
            if len(method_components[name]) != n_slices:
                raise RuntimeError("A method checkpoint is incomplete.")
            metrics = aggregate_components(method_components[name], peak)
            record["methods"][name] = {"status": "ok", "metrics": metrics}
    return record, slice_rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))

    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, emit)


def run(options):
    rows, input_flow, provenance = locked_inputs(options.checkpoint, options.bart, options.bart_sha256)
    lock_record = STATE / "lock_record.json"
    if lock_record.exists() and load_json(lock_record) != provenance:
        raise RuntimeError("Checkpoint provenance differs. Preserve the state and check the inputs and code.")
    if not lock_record.exists():
        write_json(lock_record, provenance)
    (STATE / "bart_tmp").mkdir(mode=0o700, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = None if options.summarize_only else load_varnet(options.checkpoint)
    if options.summarize_only:
        for row in rows:
            if row["eligible"] and any(
                not (STATE / "slices" / row["volume_id"] / f"{index:03d}.json").is_file()
                for index in range(row["kspace_shape"][0])
            ):
                raise RuntimeError("Formal reconstruction checkpoints are incomplete.")
    records = []
    slices = []
    total_done = 0
    total = sum(row["kspace_shape"][0] for row in rows if row["eligible"])
    for i, row in enumerate(rows):
        def progress(count):
            write_json(STATE / "progress.json", {
                "status": "running", "candidates_processed": i, "candidates_total": len(rows),
                "slices_checkpointed": total_done + count, "eligible_slices": total,
            })

        record, slice_rows = process_volume(row, model, options.bart, STATE, progress, not options.summarize_only)
        if row["eligible"]:
            total_done += record["slices"]
        records.append(record)
        slices.extend(slice_rows)
    from summarize import write_results

    output = HERE / "results"
    write_csv(output / "slice_metrics.csv", slices)
    write_csv(output / "mask_log.csv", [{
        key: row[key] for key in ("volume_id", "mask_sha256", "acs_lines", "sampled_lines", "effective_acceleration")
    } for row in records if row["input_status"] == "eligible"])
    write_results(records, output, input_flow=input_flow)
    write_json(output / "provenance.json", {
        **provenance, "summary_code_sha256": file_sha(HERE / "summarize.py"),
    })
    write_json(STATE / "progress.json", {
        "status": "complete", "candidates_processed": len(rows), "candidates_total": len(rows),
        "slices_checkpointed": total_done, "eligible_slices": total,
    })
    print("Formal paired analysis reports written.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bart", type=Path, required=True)
    parser.add_argument("--bart-sha256", default=BART_SHA256,
                        help="Expected SHA-256 of a local BART v1.0.01 rebuild.")
    parser.add_argument("--summarize-only", action="store_true", help="Regenerate reports from complete locked checkpoints.")
    options = parser.parse_args()
    options.bart_sha256 = options.bart_sha256.lower()
    if len(options.bart_sha256) != 64 or any(c not in "0123456789abcdef" for c in options.bart_sha256):
        parser.error("--bart-sha256 must be a 64-digit hexadecimal SHA-256 digest.")
    options.checkpoint = options.checkpoint.resolve()
    options.bart = options.bart.resolve()
    os.umask(0o077)
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "analysis.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Formal analysis stopped: {type(exc).__name__} ({exc if isinstance(exc, RuntimeError) else 'see local QC'}).",
              file=sys.stderr)
        sys.exit(1)
