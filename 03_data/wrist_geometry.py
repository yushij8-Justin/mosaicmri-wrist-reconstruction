"""Inventory local wrist HDF5 geometry without reading k-space or RSS values."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

from audit_wrist_headers import HDF5_SUFFIXES, text_attribute


def enum_attribute(attrs, name, allowed):
    value = text_attribute(attrs.get(name, "")).strip().upper()
    return value if value in allowed else "UNRECOGNIZED"


def read_geometry(path):
    with h5py.File(path, "r") as source:
        attrs = source.attrs
        if text_attribute(attrs.get("finer_anatomy", "")).strip().casefold() != "wrist":
            raise ValueError("Anatomy does not match the wrist-only extraction.")
        arrays = []
        for field in ("kspace", "reconstruction_rss"):
            if not isinstance(source.get(field, getlink=True), h5py.HardLink):
                raise ValueError("Required dataset is missing or linked.")
            array = source[field]
            if not isinstance(array, h5py.Dataset):
                raise ValueError("Required field is not a dataset.")
            arrays.append(array)
        kspace, rss = arrays
        if (len(kspace.shape or ()) != 4 or len(rss.shape or ()) != 3
                or kspace.dtype.kind != "c" or rss.dtype.kind != "f"):
            raise ValueError("Unexpected HDF5 array rank or dtype.")
        ns, coils, height, width = kspace.shape
        ref_ns, ref_height, ref_width = rss.shape
        encoding_size = tuple(map(int, attrs["encoding_size"]))
        recon_size = tuple(map(int, attrs["recon_size"]))
        left, right = (int(attrs[name]) for name in ("padding_left", "padding_right"))
        if (not ns == ref_ns == int(attrs["num_slices"])
                or encoding_size != (height, width, 1)
                or recon_size != (ref_height, ref_width, 1)
                or (left, right) != (0, width)
                or not (7 <= ref_height <= height and 7 <= ref_width <= width)):
            raise ValueError("HDF5 dimensions do not match the fixed geometry adapter.")
        return {
            "split": "multicoil_test", "anatomy": "wrist",
            "basename_sha256": hashlib.sha256(path.name.encode("utf-8")).hexdigest(),
            "contrast": enum_attribute(attrs, "contrast", {"PD_FS", "T1", "T2_FS"}),
            "orientation": enum_attribute(attrs, "orientation", {"AXIAL", "CORONAL", "SAGITTAL"}),
            "coils": coils, "kspace_shape": kspace.shape, "rss_shape": rss.shape,
            "encoding_size": encoding_size, "recon_size": recon_size,
            "phase_padding": [left, right],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--private-out", required=True, type=Path)
    options = parser.parse_args()
    paths = sorted(p for p in options.source.iterdir() if p.is_file() and p.suffix.lower() in HDF5_SUFFIXES)
    if not paths:
        raise SystemExit("No local wrist HDF5 files found.")
    try:
        geometry = [read_geometry(path) for path in paths]
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"Wrist metadata inventory failed ({type(error).__name__}).") from None
    summary = {
        "scope": "metadata_only",
        "volumes": len(geometry),
        "slices_from_shapes": sum(row["kspace_shape"][0] for row in geometry),
        "coil_counts": dict(collections.Counter(row["coils"] for row in geometry)),
        "contrasts": dict(collections.Counter(row["contrast"] for row in geometry)),
        "orientations": dict(collections.Counter(row["orientation"] for row in geometry)),
        "phase_widths": sorted({row["kspace_shape"][-1] for row in geometry}),
    }
    options.private_out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(options.private_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as stream:
        json.dump({"summary": summary, "geometry": geometry}, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
