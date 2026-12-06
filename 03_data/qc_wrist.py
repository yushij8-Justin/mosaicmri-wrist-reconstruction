#!/usr/bin/env python3
"""Verify wrist acquisition provenance and apply the frozen S3 input checks locally."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.ndimage import sobel

from audit_wrist_headers import HDF5_SUFFIXES, text_attribute
from wrist_geometry import read_geometry


DATA = Path(__file__).resolve().parent
RAW = DATA / "raw"
WRIST = RAW / "wrist_test"
SAP = DATA.parent / "02_design" / "sap.md"
SOURCE = {
    "source_repo": "adminmosaic/MosaicMRI",
    "revision": "92d858422c8d2c56dc5e2b38089f3dadd5dda67f",
    "archive": "multicoil_test/multicoil_test_wrist_hand_thumb.tar.part-00000",
    "expected_bytes": 17_904_025_600,
    "expected_sha256": "93ddad20e61a55fc735210ba0652391d6fad324c3ce497456b6570f8bc047cb7",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def archive_inventory(path):
    """Select wrist members by archive header and match each against its local H5."""
    local_paths = {
        p.name: p for p in WRIST.iterdir()
        if p.suffix.lower() in HDF5_SUFFIXES and p.is_file() and not p.is_symlink()
    }
    wrist_rows = []
    anatomy = Counter()
    with tarfile.open(path, "r:") as archive:
        members = [m for m in archive if PurePosixPath(m.name).suffix.lower() in HDF5_SUFFIXES]
        names = [PurePosixPath(m.name).name for m in members]
        if len(names) != len(set(names)) or any(not m.isreg() for m in members):
            raise SystemExit("Archive contains duplicate basenames or nonregular HDF5 members.")
        for member, basename in zip(members, names, strict=True):
            with archive.extractfile(member) as stream, h5py.File(stream, "r") as source:
                label = text_attribute(source.attrs.get("finer_anatomy", "")).strip().casefold()
            if label not in {"wrist", "hand", "thumb"}:
                raise SystemExit("Archive anatomy does not match the audited header census.")
            anatomy[label] += 1
            if label != "wrist":
                continue
            local_path = local_paths.pop(basename, None)
            if local_path is None or local_path.stat().st_size != member.size:
                raise SystemExit("A wrist file is missing or differs in size from the archive.")
            # Tar ExtFile advertises readinto, but a bounded read also works
            # with tarfile implementations that expose only read.
            digest = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            file_sha = sha256(local_path)
            if file_sha != digest.hexdigest():
                raise SystemExit("A local wrist file differs from its verified archive member.")
            basename_digest = hashlib.sha256(basename.encode("utf-8")).hexdigest()
            wrist_rows.append({
                "volume_id": "W" + basename_digest[:16], "basename": basename,
                "basename_sha256": basename_digest, "sha256": file_sha, "bytes": member.size,
                "split": "multicoil_test", "anatomy": "wrist",
            })
    if local_paths or anatomy != {"wrist": 23, "hand": 1, "thumb": 2}:
        raise SystemExit("Local or archived HDF5 inventory differs from the audited census.")
    if len({row["volume_id"] for row in wrist_rows}) != len(wrist_rows):
        raise SystemExit("Stable volume IDs collided.")
    return sorted(wrist_rows, key=lambda row: row["volume_id"]), dict(anatomy)


def check_input(path, row):
    reasons = set()
    row.update(dict.fromkeys(("contrast", "orientation", "coils", "kspace_shape", "rss_shape",
                             "encoding_size", "recon_size", "phase_padding")))
    try:
        with h5py.File(path, "r") as source:
            for name in ("kspace", "reconstruction_rss"):
                link = source.get(name, getlink=True)
                if link is None:
                    reasons.add("missing_required_array")
                    continue
                if not isinstance(link, h5py.HardLink):
                    reasons.add("linked_required_array")
                    continue
                dataset = source[name]
                if not isinstance(dataset, h5py.Dataset):
                    reasons.add("malformed_required_array")
                elif dataset.is_virtual or dataset.external:
                    reasons.add("external_array_storage")
            if reasons:
                return sorted(reasons)
            try:
                row.update(read_geometry(path))
            except (KeyError, ValueError, TypeError, OverflowError):
                return ["invalid_geometry_or_array_format"]

            kspace, rss = source["kspace"], source["reconstruction_rss"]
            if not all(kspace.shape) or not all(rss.shape):
                return ["invalid_geometry_or_array_format"]
            for index in range(kspace.shape[0]):
                if not np.isfinite(kspace[index]).all():
                    reasons.add("nonfinite_kspace")
                ref = np.asarray(rss[index], dtype=np.float64)
                if not np.isfinite(ref).all():
                    reasons.add("nonfinite_reference")
                    continue
                if np.any(ref < 0):
                    reasons.add("negative_reference")
                    continue
                positive = ref[ref > 0]
                if not positive.size:
                    reasons.add("reference_slice_without_positive_pixels")
                    continue
                scale = np.percentile(positive, 99, method="linear")
                if not np.isfinite(scale) or scale <= 0:
                    scale = ref.max()
                ref /= scale
                # The same scaling and operators as the analysis endpoint.
                energy = 0.0
                for axis in (0, 1):
                    gradient = sobel(ref, axis=axis, mode="reflect")
                    energy += np.sum(gradient * gradient, dtype=np.float64)
                if energy == 0:
                    reasons.add("zero_reference_sobel_energy")
    except (OSError, RuntimeError, ValueError, TypeError):
        reasons.add("unreadable_or_corrupt_hdf5")
    return sorted(reasons)


def main():
    os.umask(0o077)
    if not re.search(r"^Status: FROZEN\b", SAP.read_text(), re.MULTILINE):
        raise SystemExit("S3 input-array QC requires a frozen SAP.")
    sap_digest = sha256(SAP)
    archive_path = RAW / SOURCE["archive"]
    if archive_path.stat().st_size != SOURCE["expected_bytes"] or sha256(archive_path) != SOURCE["expected_sha256"]:
        raise SystemExit("Archive byte count or SHA-256 differs from the pinned release.")
    print("Archive size and SHA-256 verified.", flush=True)
    rows, anatomy = archive_inventory(archive_path)
    print(f"Verified {len(rows)} local HDF5 files against their archive member digests.", flush=True)
    for row in rows:
        reasons = check_input(WRIST / row["basename"], row)
        row.update(exclusion_reasons=reasons, eligible=not reasons)

    eligible = [row for row in rows if row["eligible"]]
    counts = {
        "archive_hdf5_volumes": sum(anatomy.values()), "archive_anatomy_counts": anatomy,
        "wrist_candidate_volumes": len(rows), "wrist_input_excluded_volumes": len(rows) - len(eligible),
        "wrist_input_eligible_volumes": len(eligible),
        "wrist_input_eligible_slices": sum(row["rss_shape"][0] for row in eligible),
        "input_exclusion_reasons": dict(Counter(reason for row in rows for reason in row["exclusion_reasons"])),
    }
    flow = {"schema_version": 1, "status": "S3_verified", **counts,
            "varnet_failed_volumes": None, "espirit_failed_volumes": None, "complete_pairs": None}
    private = RAW / "wrist_s3_manifest.json"
    write_json(private, {
        "schema_version": 1, "archive_sha256": SOURCE["expected_sha256"], "sap_sha256": sap_digest,
        "volumes": rows,
    })
    write_json(DATA / "flow.json", flow)
    write_json(DATA / "manifest.json", {
        "schema_version": 1, "status": "S3_verified", "source_repo": SOURCE["source_repo"],
        "revision": SOURCE["revision"], "archive_bytes": SOURCE["expected_bytes"],
        "archive_sha256": SOURCE["expected_sha256"], "sap_sha256": sap_digest,
        "qc_script_sha256": sha256(Path(__file__)),
        "geometry_script_sha256": sha256(DATA / "wrist_geometry.py"),
        "private_manifest_sha256": sha256(private),
        "flow_sha256": sha256(DATA / "flow.json"),
        "matching_local_wrist_files": len(rows), **counts,
    })
    print(json.dumps(flow, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        raise SystemExit(f"S3 input audit failed ({type(error).__name__}).") from None
