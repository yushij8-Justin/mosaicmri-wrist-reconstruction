"""Shared reconstruction adapters with a synthetic-only CLI for prefreeze checks."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from fastmri.models import VarNet

from paired_metrics import volume_metrics


CHECKPOINT_SHA256 = "1234628f9fbeb86568b4f21499c26e5da408127563c06945f49ee8170d561f55"


def cartesian_mask(phase, key):
    """Return the exact binary mask and central autocalibration width."""
    lines = (phase + 4) // 8
    acs = (4 * phase + 50) // 100
    start = (phase - acs + 1) // 2
    center = np.arange(start, start + acs)
    outer = np.r_[0:start, start + acs:phase]
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    mask = np.zeros(phase, dtype=bool)
    mask[center] = True
    mask[rng.choice(outer, lines - acs, replace=False)] = True
    return mask, acs


def masked_input(full_kspace, mask):
    return np.ascontiguousarray(np.where(mask[None, None, :], full_kspace, 0), dtype=np.complex64)


def crop(image, target):
    height, width = image.shape[-2:]
    crop_height, crop_width = target
    if not (0 < crop_height <= height and 0 < crop_width <= width):
        raise ValueError("invalid target geometry")
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return image[..., top:top + crop_height, left:left + crop_width]


def fft2c(data, inverse=False):
    transform = np.fft.ifft2 if inverse else np.fft.fft2
    axes = (-2, -1)
    return np.fft.fftshift(
        transform(np.fft.ifftshift(data, axes=axes), axes=axes, norm="ortho"), axes=axes
    )


def zero_filled(kspace):
    return np.sqrt(np.sum(np.abs(fft2c(kspace, inverse=True)) ** 2, axis=0))


def load_varnet(checkpoint):
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("unrecognized VarNet checkpoint SHA-256")
    model = VarNet(num_cascades=12, pools=4, chans=18, sens_pools=4, sens_chans=8)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def varnet_reconstruct(model, kspace, mask, acs):
    kspace_tensor = torch.view_as_real(torch.from_numpy(kspace))[None]
    mask_tensor = torch.from_numpy(mask)[None, None, None, :, None]
    with torch.inference_mode():
        return model(kspace_tensor, mask_tensor, num_low_frequencies=acs)[0].numpy()


def write_cfl(stem, array):
    dimensions = " ".join(map(str, array.shape))
    stem.with_suffix(".hdr").write_text(f"# Dimensions\n{dimensions}\n", encoding="ascii")
    np.asarray(array, dtype="<c8").ravel(order="F").tofile(stem.with_suffix(".cfl"))


def read_cfl(stem):
    with stem.with_suffix(".hdr").open("rb") as header:
        if header.readline().strip() != b"# Dimensions":
            raise ValueError("Missing BART CFL dimensions header.")
        shape = tuple(map(int, header.readline().split()))
    return np.fromfile(stem.with_suffix(".cfl"), dtype="<c8").reshape(shape, order="F")


def calibration_buffer(bart_kspace, acs):
    phase = bart_kspace.shape[2]
    fastmri_start = (phase - acs + 1) // 2
    bart_start = phase // 2 - acs // 2
    calibration = np.zeros_like(bart_kspace)
    calibration[:, :, bart_start:bart_start + acs, :] = (
        bart_kspace[:, :, fastmri_start:fastmri_start + acs, :]
    )
    return calibration


def bart_reconstruct(bart, kspace, mask, acs, *, scratch=None):
    # BART spatial dimensions are [singleton, readout, phase]; coils are dimension 3.
    bart_kspace = kspace.transpose(1, 2, 0)[None]
    with tempfile.TemporaryDirectory(prefix="mosaic-bart-", dir=scratch) as directory:
        root = Path(directory)
        data, calibration, pattern, maps, output = (
            root / name for name in ("data", "calibration", "pattern", "maps", "output")
        )
        write_cfl(data, bart_kspace)
        write_cfl(calibration, calibration_buffer(bart_kspace, acs))
        write_cfl(pattern, mask[None, None, :])
        subprocess.run(
            [bart, "ecalib", "-d0", "-C", "-m1", "-r", f"1:24:{acs}", calibration, maps],
            check=True, capture_output=True, timeout=120,
        )
        subprocess.run(
            [bart, "pics", "-d0", "-S", "-p", pattern, "-R", "T:7:0:0.01", "-i", "200", data, maps, output],
            check=True, capture_output=True, timeout=300,
        )
        image = read_cfl(output)
        if image.shape[:3] != (1, *kspace.shape[1:]) or any(n != 1 for n in image.shape[3:]):
            raise ValueError(f"Unexpected BART output dimensions: {image.shape}")
        return np.abs(image.reshape(kspace.shape[1:]))


def synthetic_kspace(readout, phase):
    """Construct an asymmetric phantom with 12 smooth, RSS-normalized coils."""
    y, x = np.ogrid[-1:1:complex(readout), -1:1:complex(phase)]
    phantom = (0.9 * (y**2 / 0.48**2 + x**2 / 0.65**2 < 1)
               + 0.6 * ((y - 0.22)**2 / 0.09**2 + (x + 0.29)**2 / 0.16**2 < 1)
               + 0.3 * ((y + 0.27)**2 / 0.12**2 + (x - 0.15)**2 / 0.08**2 < 1))
    angle = np.arange(12)[:, None, None] * (2 * np.pi / 12)
    axis = np.cos(angle) * x + np.sin(angle) * y
    sensitivity = np.exp((0.7 + 0.35j) * axis)
    sensitivity /= np.linalg.norm(sensitivity, axis=0)
    return np.ascontiguousarray(fft2c(phantom * sensitivity), dtype=np.complex64), phantom


def run_case(readout, phase, target, model, bart):
    full, phantom = synthetic_kspace(readout, phase)
    mask, acs = cartesian_mask(phase, f"synthetic-{readout}-{phase}")
    kspace = masked_input(full, mask)
    assert np.array_equal(kspace[:, :, mask], full[:, :, mask])
    assert np.count_nonzero(kspace[:, :, ~mask]) == 0
    altered = full.copy()
    altered[:, :, ~mask] = 17 - 11j
    assert np.array_equal(kspace, masked_input(altered, mask))
    assert np.allclose(zero_filled(full), phantom, atol=1e-6)
    reference = crop(phantom, target)
    evidence = {
        "kspace_shape": list(full.shape),
        "crop_shape": list(target),
        "acquired_lines": int(mask.sum()),
        "acs_lines": acs,
        "mask_sha256": hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
        "effective_acceleration": phase / mask.sum(),
    }
    methods = {"varnet": lambda: varnet_reconstruct(model, kspace, mask, acs)}
    if bart:
        methods["espirit"] = lambda: bart_reconstruct(bart, kspace, mask, acs)
    methods["zero_fill"] = lambda: zero_filled(kspace)
    for name, reconstruct in methods.items():
        started = time.monotonic()
        image = reconstruct()
        assert image.shape == (readout, phase)
        assert np.all(np.isfinite(image)) and np.min(image) >= 0 and np.max(image) > 0
        volume_metrics(reference[None], crop(image, target)[None])
        evidence[name] = {"finite_nonzero_crop": True, "seconds": round(time.monotonic() - started, 2)}
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bart", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = load_varnet(options.checkpoint)
    cases = [(640, 208, (320, 208)), (640, 528, (320, 320)), (768, 392, (384, 384))]
    evidence = {"synthetic_only": True, "strict_checkpoint_sha256": CHECKPOINT_SHA256, "cases": []}
    for height, width, target in cases:
        case = run_case(height, width, target, model, options.bart)
        evidence["cases"].append(case)
        print(json.dumps(case), flush=True)
    options.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
