"""Paired MRI fidelity metrics. Inputs must already share a magnitude image grid."""

import numpy as np
from scipy import ndimage, stats
from skimage.metrics import structural_similarity

NGE_EPSILON = 1e-12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261031


def _magnitude_arrays(reference, reconstruction, ndim):
    reference = np.asarray(reference)
    reconstruction = np.asarray(reconstruction)
    if (reference.ndim != ndim or reference.shape != reconstruction.shape
            or not all(reference.shape)):
        raise ValueError(f"Expected equally shaped, nonempty {ndim}-D images.")
    for image in (reference, reconstruction):
        if image.dtype.kind not in "fiu" or not np.isfinite(image).all() or np.any(image < 0):
            raise ValueError("Expected finite, real, nonnegative magnitude images.")
    return reference, reconstruction


def _nge(reference, reconstruction):
    positive = reference[reference > 0]
    if not positive.size:
        raise ValueError("Reference slice contains no positive pixels.")
    scale = np.percentile(positive, 99, method="linear")
    if not np.isfinite(scale) or scale <= 0:
        scale = reference.max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Reference intensity scale is invalid.")
    reference = reference / scale
    reconstruction = reconstruction / scale
    error_energy = 0.0
    reference_energy = 0.0
    for axis in (0, 1):
        gradient = ndimage.sobel(reference, axis=axis, mode="reflect")
        delta = ndimage.sobel(reconstruction, axis=axis, mode="reflect") - gradient
        error_energy += np.sum(delta * delta, dtype=np.float64)
        reference_energy += np.sum(gradient * gradient, dtype=np.float64)
    if reference_energy == 0:
        raise ValueError("Reference slice contains no Sobel gradient energy.")
    return float(error_energy / (reference_energy + NGE_EPSILON))


def normalized_gradient_error(reference, reconstruction):
    """Calculate NGE on one 2-D slice using the reference's positive-pixel p99."""
    inputs = _magnitude_arrays(reference, reconstruction, 2)
    return _nge(*(np.asarray(image, dtype=np.float64) for image in inputs))


def slice_components(reference, reconstruction, peak):
    """Return sufficient statistics for this slice on a common reference peak."""
    ref, rec = _magnitude_arrays(reference, reconstruction, 2)
    ref = np.asarray(ref, dtype=np.float64)
    rec = np.asarray(rec, dtype=np.float64)
    if min(ref.shape) < 7 or not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid SSIM grid or reference peak.")
    delta = ref - rec
    ssim = structural_similarity(
        ref, rec, data_range=peak, win_size=7, channel_axis=None,
        gaussian_weights=False, use_sample_covariance=True, K1=0.01, K2=0.03,
    )
    return {
        "nge": _nge(ref, rec),
        "ssim": float(ssim),
        "error_energy": float(np.sum(delta * delta, dtype=np.float64)),
        "reference_energy": float(np.sum(ref * ref, dtype=np.float64)),
        "voxels": int(ref.size),
    }


def aggregate_components(components, peak):
    """Aggregate slice sufficient statistics by the frozen volume definitions."""
    error_energy = sum(row["error_energy"] for row in components)
    reference_energy = sum(row["reference_energy"] for row in components)
    voxels = sum(row["voxels"] for row in components)
    psnr = float("inf") if error_energy == 0 else float(
        20 * np.log10(peak) - 10 * np.log10(error_energy / voxels)
    )
    return {
        "nge": float(np.mean([row["nge"] for row in components])),
        "psnr": psnr,
        "ssim": float(np.mean([row["ssim"] for row in components])),
        "nmse": float(error_energy / reference_energy),
        "slices": len(components),
    }


def volume_metrics(reference, reconstruction):
    """Calculate fidelity metrics for one volume with shape [slice, row, col].

    NGE is the arithmetic mean of the slice values. The fastMRI evaluator's
    volume conventions are used for the secondary metrics: PSNR from the
    pooled voxel MSE and the common reference volume maximum, NMSE from
    pooled sums of squares, and the mean of 2-D SSIM values calculated with
    that same volume maximum as data_range. Secondary metrics use the
    original magnitudes. No clipping or fit of reconstruction intensities.
    """
    reference, reconstruction = _magnitude_arrays(reference, reconstruction, 3)
    peak = float(reference.max())
    if peak <= 0:
        raise ValueError("Reference volume contains no positive pixels.")
    return aggregate_components(
        [slice_components(ref, rec, peak)
         for ref, rec in zip(reference, reconstruction, strict=True)], peak,
    )


def paired_summary(varnet, espirit):
    """Summarize paired, finite volume values as VarNet minus ESPIRiT.

    The caller supplies complete pairs in the same stable volume order. A
    missing or nonfinite value raises, so failures cannot disappear here.
    Student-t inference is undefined with fewer than two pairs or exactly
    zero sample variance. The point estimates remain when available.
    """
    varnet = np.asarray(varnet, dtype=np.float64)
    espirit = np.asarray(espirit, dtype=np.float64)
    if varnet.ndim != 1 or varnet.shape != espirit.shape:
        raise ValueError("Expected equally sized vectors of paired volume values.")
    delta = varnet - espirit
    if not np.isfinite(delta).all():
        raise ValueError("Paired inference requires finite differences.")
    n = delta.size
    result = {
        "n": n, "differences": delta.tolist(), "mean_difference": None,
        "median_difference": None, "q1": None, "q3": None,
        "sample_sd": None, "t_ci95": None, "p_two_sided": None,
        "bootstrap_ci95": None, "inference_status": "insufficient_pairs",
    }
    if n == 0:
        return result
    mean = float(delta.mean())
    q1, median, q3 = np.quantile(delta, [0.25, 0.5, 0.75], method="linear")
    result.update(mean_difference=mean, median_difference=float(median),
                  q1=float(q1), q3=float(q3))
    if n == 1:
        return result
    sd = 0.0 if np.all(delta == delta[0]) else float(delta.std(ddof=1))
    result["sample_sd"] = sd
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    indices = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    means = delta[indices].mean(axis=1)
    result["bootstrap_ci95"] = np.quantile(means, [0.025, 0.975], method="linear").tolist()
    if sd == 0:
        result["inference_status"] = "zero_sample_variance"
        return result
    se = sd / np.sqrt(n)
    half_width = float(stats.t.ppf(0.975, df=n - 1) * se)
    result.update(
        t_ci95=[mean - half_width, mean + half_width],
        p_two_sided=float(2 * stats.t.sf(abs(mean / se), df=n - 1)),
        inference_status="ok",
    )
    return result
