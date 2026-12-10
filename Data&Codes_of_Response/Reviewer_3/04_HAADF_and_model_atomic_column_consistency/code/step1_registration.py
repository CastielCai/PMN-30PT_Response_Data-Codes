"""Step 1 - register the reference lattice image onto each experimental image.

The reference image is a multislice simulation of the same projection of the
refined structural model.  The transform between the two images is obtained
from image intensities only (masked normalised cross-correlation); no atom
coordinates enter the objective.  The A/B template positions are transformed
afterwards and are used as fitting windows in step 2.

Run:  python code/step1_registration.py
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (binary_closing, binary_erosion, binary_fill_holes,
                           gaussian_filter, label, map_coordinates)
from scipy.optimize import minimize
from scipy.signal import fftconvolve

import common


# --------------------------------------------------------------- helpers
def rotation_matrix(degrees: float) -> np.ndarray:
    """Row-vector rotation matrix; positive angles turn +x towards +y."""
    angle = np.deg2rad(degrees)
    return np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])


def initial_shift(experimental: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Coarse translation (x, y) by band-pass filtered cross-correlation."""
    e = np.maximum(gaussian_filter(experimental, 0.7) - gaussian_filter(experimental, 4), 0)
    m = np.maximum(gaussian_filter(reference, 0.7) - gaussian_filter(reference, 4), 0)
    corr = fftconvolve(e, m[::-1, ::-1], mode="full")
    center = np.array(reference.shape) - 1
    half = 20
    roi = corr[center[0] - half:center[0] + half + 1, center[1] - half:center[1] + half + 1]
    peak = np.array(np.unravel_index(np.argmax(roi), roi.shape)) + center - half
    shift = peak.astype(float) - center
    for axis in range(2):  # sub-pixel refinement along each axis
        low, high = peak.copy(), peak.copy()
        low[axis] -= 1
        high[axis] += 1
        a, b, c = corr[tuple(low)], corr[tuple(peak)], corr[tuple(high)]
        if a - 2 * b + c:
            shift[axis] += 0.5 * (a - c) / (a - 2 * b + c)
    return shift[::-1]


def specimen_mask(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Interior mask of the specimen, derived from the experimental image only."""
    smooth = gaussian_filter(image, 2)
    vacuum = np.median(smooth[:70])
    threshold = vacuum + 0.08 * (np.percentile(smooth, 99) - vacuum)
    mask = binary_fill_holes(binary_closing(smooth > threshold, iterations=4))
    labels, _ = label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == np.argmax(sizes)
    mask = binary_erosion(mask, iterations=8)
    mask[:25] = False
    mask[-25:] = False
    mask[:, :25] = False
    mask[:, -25:] = False
    return mask, float(threshold)


def transform_points(points: np.ndarray, shape: tuple[int, int], params: np.ndarray) -> np.ndarray:
    """Apply the registration transform to reference-frame point coordinates."""
    center = (np.array(shape[::-1]) + 1) / 2
    return (np.asarray(points, dtype=float) - center) @ rotation_matrix(params[0]) + center + params[1:3]


def inverse_sample(image: np.ndarray, xy: np.ndarray, params: np.ndarray, order: int = 1) -> np.ndarray:
    center = (np.array(image.shape[::-1]) + 1) / 2
    source = (xy - center - np.asarray(params[1:3])) @ rotation_matrix(params[0]).T + center
    return map_coordinates(image, [source[:, 1] - 1, source[:, 0] - 1], order=order, mode="constant", cval=np.nan)


def warp_image(image: np.ndarray, params: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(image.shape)
    return inverse_sample(image, np.c_[xx.ravel() + 1, yy.ravel() + 1], params).reshape(image.shape)


def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid] - a[valid].mean()
    b = b[valid] - b[valid].mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


# ----------------------------------------------------------- registration
def register(reference: np.ndarray, experimental: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rigid registration ``reference -> experimental``; returns (params, mask, detail)."""
    reference_filtered = gaussian_filter(reference, 0.7) - gaussian_filter(reference, 6)
    experimental_filtered = gaussian_filter(experimental, 0.7) - gaussian_filter(experimental, 6)
    mask, threshold = specimen_mask(experimental)
    ys, xs = np.where(mask)
    shift = initial_shift(experimental, reference)
    bounds = [(-2.0, 2.0), (shift[0] - 6, shift[0] + 6), (shift[1] - 6, shift[1] + 6)]

    def objective(stride: int):
        chosen = (ys % stride == 0) & (xs % stride == 0)
        xy = np.c_[xs[chosen] + 1, ys[chosen] + 1]
        reference_values = experimental_filtered[ys[chosen], xs[chosen]]

        def cost(params):
            sampled = inverse_sample(reference_filtered, xy, params)
            if not np.all(np.isfinite(sampled)):
                return 2.0
            return 1.0 - normalized_correlation(reference_values, sampled)

        return cost

    coarse = objective(4)
    multistart = []
    for angle in (-1.0, 0.0, 1.0):
        result = minimize(
            coarse, [angle, *shift], method="Powell", bounds=bounds,
            options=dict(xtol=1e-6, ftol=1e-9, maxiter=100),
        )
        multistart.append(dict(start_angle_deg=angle, params=result.x.tolist(), ncc=1.0 - float(result.fun)))
    best = max(multistart, key=lambda item: item["ncc"])
    params = np.array(best["params"])

    refinement = []
    for stride in (2, 1):
        result = minimize(
            objective(stride), params, method="Powell", bounds=bounds,
            options=dict(xtol=1e-7, ftol=1e-11, maxiter=100),
        )
        params = result.x
        refinement.append(dict(stride=stride, params=params.tolist(), ncc=1.0 - float(result.fun)))

    center = (np.array(reference.shape[::-1]) + 1) / 2
    rotation = rotation_matrix(params[0])
    translation = center + params[1:] - center @ rotation
    detail = dict(
        method="Maximise the masked normalised cross-correlation of the image intensities; "
               "rigid rotation plus translation only",
        parameters_angle_dx_dy=params.tolist(),
        rotation_matrix_row=rotation.tolist(),
        translation_xy=translation.tolist(),
        rotation_center_xy=center.tolist(),
        mapping="p_exp = (p_ref - center) @ R + center + d = p_ref @ R + t; coordinates are 1-based (x, y)",
        coarse_shift_xy=shift.tolist(),
        bounds_angle_dx_dy=[list(b) for b in bounds],
        multistart=multistart,
        refinement=refinement,
        ncc_before=1.0 - objective(1)([0.0, 0.0, 0.0]),
        ncc_after=1.0 - objective(1)(params),
        specimen_mask=dict(
            source="experimental image only; no atom coordinates enter the objective",
            threshold=threshold,
            n_pixels=int(mask.sum()),
            erosion_iterations=8,
            image_edge_margin_pixel=25,
        ),
    )
    return params, mask, detail


def main() -> None:
    index = common.read_json(common.IMAGE_DIR / "image_index.json")
    for projection in common.PROJECTIONS:
        experimental = common.load_image(projection, "experimental")
        reference = common.load_image(projection, "reference")
        expected = index["projections"][projection]
        if common.sha256_array(reference) != expected["reference_sha256_float32"]:
            raise RuntimeError(f"reference image of projection {projection} failed its integrity check")
        if common.sha256_array(experimental) != expected["experimental_sha256_float32"]:
            raise RuntimeError(f"experimental image of projection {projection} failed its integrity check")

        sites = common.load_template(projection)
        xy = np.array([[site["x"], site["y"]] for site in sites], dtype=float)
        params, _, detail = register(reference, experimental)
        mapped = transform_points(xy, reference.shape, params)

        detail.update(
            projection=projection,
            n_template_sites=len(sites),
            n_template_A=sum(site["species"] == "A" for site in sites),
            n_template_B=sum(site["species"] == "B" for site in sites),
            pixel_size_pm=common.PIXEL_SIZE_PM,
        )
        common.write_json(common.OUTPUT_DIR / f"registration_projection_{projection}.json", detail)
        common.write_rows(
            common.OUTPUT_DIR / f"template_registered_projection_{projection}.csv",
            [
                {
                    "site_id": site["site_id"],
                    "species": site["species"],
                    "reference_x": repr(site["x"]),
                    "reference_y": repr(site["y"]),
                    "experimental_x": repr(float(q[0])),
                    "experimental_y": repr(float(q[1])),
                }
                for site, q in zip(sites, mapped)
            ],
        )
        print(
            f"projection {projection}: registered "
            f"{len(sites)} template sites (NCC {detail['ncc_before']:.4f} -> {detail['ncc_after']:.4f}, "
            f"rotation {params[0]:+.3f} deg)",
            flush=True,
        )


if __name__ == "__main__":
    main()
