#!/usr/bin/env python3
"""Count public anatomy labels and HDF5 geometry without reading image arrays.

Run locally on a directory or a verified TAR archive. Outputs only aggregate counts; never print HDF5
headers, filenames, free text, source values outside the allowlist, or pixels.
This is a preliminary metadata audit, not an eligibility or integrity verdict.
"""
import argparse
import collections
import hashlib
import json
import shutil
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import h5py
import numpy as np

HDF5_SUFFIXES = {".h5", ".hdf5"}


def text_attribute(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return text_attribute(value.item())
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Directory of H5 files or the downloaded TAR archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-record", type=Path, help="Hugging Face size and SHA-256 record for a TAR")
    parser.add_argument("--extract-wrist", type=Path, help="New private directory for confirmed wrist H5 files")
    args = parser.parse_args()
    with ExitStack() as stack:
        provenance = None
        archive = None
        if args.source.is_dir():
            if args.source_record or args.extract_wrist:
                parser.error("TAR required for --source-record and --extract-wrist")
            items = sorted(p for p in args.source.rglob("*")
                           if p.suffix.lower() in HDF5_SUFFIXES and p.is_file())
        else:
            if not args.source_record:
                parser.error("--source-record is required for a TAR")
            provenance = json.loads(args.source_record.read_text())
            with args.source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if (args.source.stat().st_size != provenance["expected_bytes"]
                    or digest != provenance["expected_sha256"]):
                raise SystemExit("TAR size or SHA-256 differs from the source record.")
            archive = stack.enter_context(tarfile.open(args.source, "r:"))
            items = [m for m in archive.getmembers()
                     if PurePosixPath(m.name).suffix.lower() in HDF5_SUFFIXES]
            names = [PurePosixPath(m.name).name for m in items]
            if (len(set(names)) != len(names) or
                    any(not m.isfile() or m.offset_data + m.size > provenance["expected_bytes"]
                        for m in items)):
                raise SystemExit("TAR contains duplicate, nonregular, or incomplete H5 members.")
        report, wrists = audit(items, archive)
        if provenance:
            report["archive_verified"] = provenance
        if args.extract_wrist:
            args.extract_wrist.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if args.extract_wrist.exists():
                raise SystemExit("The wrist extraction destination already exists.")
            with tempfile.TemporaryDirectory(prefix=".wrist-staging-", dir=args.extract_wrist.parent) as tmp:
                staging = Path(tmp) / "wrist"
                staging.mkdir(mode=0o700)
                for m in wrists:
                    dest = staging / PurePosixPath(m.name).name
                    with archive.extractfile(m) as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                    if dest.stat().st_size != m.size:
                        raise SystemExit("Extracted H5 size mismatch.")
                staging.rename(args.extract_wrist)
            report["extracted_wrist_h5_files"] = len(wrists)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def audit(items, archive):
    if not items:
        raise SystemExit("No H5 files found: no count has been established.")
    labels = collections.Counter()
    shapes = collections.Counter()
    failures = collections.Counter()
    wrist_orientations = collections.Counter()
    wrist_slices = 0
    wrists = []
    for item in items:
        try:
            with ExitStack() as stack:
                src = stack.enter_context(archive.extractfile(item)) if archive else item
                f = stack.enter_context(h5py.File(src, "r"))
                if "finer_anatomy" not in f.attrs:
                    labels["missing"] += 1
                    continue
                raw = text_attribute(f.attrs["finer_anatomy"]).strip().casefold()
                label = raw if raw in {"wrist", "hand", "thumb", "finger", "fingers"} else "other_or_unrecognized"
                labels[label] += 1
                if label == "wrist":
                    wrists.append(item)
                    orient = text_attribute(f.attrs.get("orientation", "missing")).strip().casefold()
                    wrist_orientations[orient if orient in {"axial", "coronal", "sagittal", "missing"}
                                       else "other_or_unrecognized"] += 1
                    if any(not isinstance(f.get(key, getlink=True), h5py.HardLink)
                           for key in ("kspace", "reconstruction_rss")):
                        failures["missing_or_linked_required_dataset"] += 1
                        continue
                    k, ref = f["kspace"], f["reconstruction_rss"]
                    if (not isinstance(k, h5py.Dataset) or not isinstance(ref, h5py.Dataset)
                            or len(k.shape or ()) != 4 or len(ref.shape or ()) != 3):
                        failures["unexpected_array_rank"] += 1
                        continue
                    if k.shape[0] != ref.shape[0]:
                        failures["slice_count_mismatch"] += 1
                        continue
                    wrist_slices += k.shape[0]
                    shapes[f"kspace={list(k.shape)}; rss={list(ref.shape)}"] += 1
        except (OSError, ValueError, TypeError):
            failures["unreadable_or_invalid_h5"] += 1
    report = {"status": "preliminary_metadata_only", "h5_files": len(items),
              "finer_anatomy_counts_casefolded": dict(sorted(labels.items())),
              "wrist_orientation_counts": dict(sorted(wrist_orientations.items())),
              "wrist_slices_from_matching_array_shapes": wrist_slices,
              "wrist_shape_counts": dict(sorted(shapes.items())),
              "header_failures": dict(sorted(failures.items())),
              "note": "Image arrays were not read. Final analysis eligibility requires separate QC."}
    return report, wrists


if __name__ == "__main__":
    main()
