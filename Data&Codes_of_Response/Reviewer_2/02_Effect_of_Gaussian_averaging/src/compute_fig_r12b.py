"""Recalculate the three radial correlation curves used in Fig. R12B."""

import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist


def raw_correlation(positions, raw, edges):
    """Average within each center's occupied shell, then over all centers."""
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    n_sites = len(positions)
    n_bins = len(edges) - 1
    sums = np.zeros(n_bins)
    pairs = np.zeros(n_bins, dtype=np.int64)
    centers = np.zeros_like(pairs)
    for first in range(0, n_sites, 128):
        last = min(first + 128, n_sites)
        distances = cdist(positions[first:last], positions)
        bins = np.searchsorted(edges, distances, side="left") - 1
        i, j = np.nonzero((distances > 0) & (bins >= 0) & (bins < n_bins))
        shell = i * n_bins + bins[i, j]
        shape = (last - first, n_bins)
        count = np.bincount(shell, minlength=np.prod(shape)).reshape(shape)
        dot = (unit[first:last] @ unit.T)[i, j]
        values = np.bincount(shell, weights=dot, minlength=np.prod(shape)).reshape(shape)
        sums += (values / np.maximum(count, 1)).sum(axis=0)
        pairs += count.sum(axis=0)
        centers += (count > 0).sum(axis=0)
    return sums / n_sites, pairs, centers


def envelope(r, amplitude, xi, offset):
    return amplitude * np.exp(-r / xi) + offset


def main():
    root = Path(__file__).resolve().parent
    with np.load(root / "smoothing/input/pointwise.npz") as pointwise:
        positions = pointwise["positions_A"]
    with np.load(root / "before_after_averaging.npz") as fields:
        raw = fields["raw_displacement_pixel"]
    with np.load(root / "smoothing/series/F_series_exact.npz") as series:
        edges = series["edges"]
        fields_by_name = dict(zip(series["names"], series["F"]))
        ref_pairs, ref_centers = series["counts"], series["active"]

    unsmoothed, pairs, centers = raw_correlation(positions, raw, edges)
    np.testing.assert_array_equal(pairs, ref_pairs)
    np.testing.assert_array_equal(centers, ref_centers)
    r = edges[:-1]
    rows = dict(r_left_A_fit=r, r_right_A_curve=edges[1:], ordered_pairs=pairs,
                active_centers=centers)
    for key, values in (
        ("unsmoothed", unsmoothed),
        ("d1p200nm", fields_by_name["original_reference"]),
        ("d2p663nm", fields_by_name["k08"]),
    ):
        peaks = find_peaks(values[9:599])[0] + 9
        if key == "unsmoothed":
            # The submitted fit starts at the first local maximum at or above 4 Å.
            peaks = peaks[r[peaks] >= 4.0]
        parameters, _ = curve_fit(
            envelope, r[peaks], values[peaks], p0=[1, 30, 0],
            bounds=([0, 1e-8, -1], [np.inf, np.inf, np.inf]), maxfev=50000,
        )
        fitted = np.full(r.shape, np.nan)
        span = slice(peaks[0], peaks[-1] + 1)
        fitted[span] = envelope(r[span], *parameters)
        mask = np.zeros(len(r), dtype=np.int64)
        mask[peaks] = 1
        rows["F_" + key] = values
        rows["is_fit_peak_" + key] = mask
        rows["fit_envelope_" + key] = fitted
        print(f"{key}: xi={parameters[1]:.8f} Å ({len(peaks)} fitted peaks)", flush=True)
    pd.DataFrame(rows).to_csv(root / "Fig_R12B_Fr_reproduced.csv", index=False)


if __name__ == "__main__":
    main()
