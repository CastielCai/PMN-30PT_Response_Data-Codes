"""Step 2 - trace atom-column positions in the experimental HAADF images.

Each A-site (Pb) column is fitted with a 2-D Gaussian in a 9 x 9 pixel window.
The fitted A peaks are subtracted from the image (11 x 11 footprint) and each
B-site column is then fitted with a 5 x 5 pixel window centred on the mean of
its four traced A neighbours.  A fit is accepted only if the parameters stay
away from their bounds, the residual contrast is sufficient and the fit quality
is acceptable.

Run:  python code/step2_tracing.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

import common

CONFIG = {
    "A": dict(fit_halfwidth=4, center_limit=2.5, sigma_max=4.5, min_r2=0.70),
    "B": dict(fit_halfwidth=2, center_limit=2.0, sigma_max=3.0, min_r2=0.50),
}
MAX_NFEV = 400
MIN_AMPLITUDE_TO_RESIDUAL = 3.0
MAX_AXIS_RATIO = 4.0


# ------------------------------------------------------------- peak model
def round_pixel(x) -> np.ndarray:
    """Round to the nearest pixel centre (one-based convention)."""
    return np.floor(np.asarray(x, dtype=float) + 0.5).astype(int)


def gaussian(params: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Rotated 2-D Gaussian with constant background and its analytic Jacobian.

    ``params = (b, a, cx, cy, log(w1), log(w2), theta)`` where the Gaussian is
    ``b + a * exp(-(q1 u^2 + q2 v^2) / 2)`` with ``q = exp(-2 log(w))`` and
    ``(u, v)`` the rotated offsets.
    """
    b, a, cx, cy, l1, l2, theta = params
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx, dy = x - cx, y - cy
    u, v = cos_t * dx - sin_t * dy, sin_t * dx + cos_t * dy
    q1, q2 = np.exp(-2 * l1), np.exp(-2 * l2)
    expo = np.exp(-0.5 * (q1 * u * u + q2 * v * v))
    model = a * expo
    jacobian = np.column_stack([
        np.ones(x.size),
        expo,
        model * (q1 * u * cos_t + q2 * v * sin_t),
        model * (-q1 * u * sin_t + q2 * v * cos_t),
        model * q1 * u * u,
        model * q2 * v * v,
        model * u * v * (q1 - q2),
    ])
    return b + model, jacobian


def fit_peak(image: np.ndarray, start, species: str, config: dict = CONFIG) -> dict:
    """Fit one atomic column; returns a record with fit state and acceptance."""
    half = config[species]["fit_halfwidth"]
    centre = round_pixel(start)
    col, row = int(centre[0]) - 1, int(centre[1]) - 1
    record = dict(
        start_x=int(centre[0]), start_y=int(centre[1]), fit_halfwidth=half,
        accepted=0, reason="image_edge",
        x=np.nan, y=np.nan, amplitude=np.nan, background=np.nan,
        sigma_1=np.nan, sigma_2=np.nan, theta_rad=np.nan, fit_r2=np.nan,
        residual_rms=np.nan, amplitude_residual_ratio=np.nan, center_shift=np.nan, nfev=0,
    )
    if row - half < 0 or col - half < 0 or row + half >= image.shape[0] or col + half >= image.shape[1]:
        return record

    patch = image[row - half:row + half + 1, col - half:col + half + 1]
    base = float(patch.min())
    scale = float(np.ptp(patch))
    if not np.isfinite(scale) or scale <= 0:
        record["reason"] = "constant_or_nonfinite_patch"
        return record

    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    x, y = xx.ravel(), yy.ravel()
    z = ((patch - base) / scale).ravel()

    limit = config[species]["center_limit"]
    sigma_max = config[species]["sigma_max"]
    lower = [-2.0, 0.0, -limit, -limit, np.log(0.45), np.log(0.45), -np.inf]
    upper = [2.0, 5.0, limit, limit, np.log(sigma_max), np.log(sigma_max), np.inf]
    initial = [0.03, 0.97, 0.0, 0.0,
               np.log(1.5 if species == "A" else 1.0),
               np.log(1.8 if species == "A" else 1.2), 0.0]

    solution = least_squares(
        lambda p: gaussian(p, x, y)[0] - z,
        initial,
        jac=lambda p: gaussian(p, x, y)[1],
        bounds=(lower, upper), max_nfev=MAX_NFEV, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )
    params = solution.x
    residual = gaussian(params, x, y)[0] - z
    rms = float(np.sqrt(np.mean(residual ** 2)))
    total = float(np.sum((z - z.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual ** 2)) / max(total, 1e-15)
    sigmas = np.exp(params[4:6])
    ratio = float(params[1] / max(rms, 1e-15))
    fitted_centre = centre + params[2:4]

    record.update(
        x=float(fitted_centre[0]), y=float(fitted_centre[1]),
        amplitude=float(params[1] * scale), background=float(base + params[0] * scale),
        sigma_1=float(sigmas[0]), sigma_2=float(sigmas[1]), theta_rad=float(params[6]),
        fit_r2=r2, residual_rms=float(rms * scale), amplitude_residual_ratio=ratio,
        center_shift=float(np.linalg.norm(params[2:4])), nfev=int(solution.nfev),
    )

    reasons = []
    if not solution.success:
        reasons.append("optimizer_failure")
    if np.any(np.abs(params[2:4]) >= limit - 0.025):
        reasons.append("center_bound")
    if sigmas.min() <= 0.455:
        reasons.append("width_lower_bound")
    if sigmas.max() >= sigma_max * 0.995:
        reasons.append("width_upper_bound")
    if params[0] <= -1.99 or params[1] >= 4.99:
        reasons.append("amplitude_or_background_bound")
    if r2 < config[species]["min_r2"]:
        reasons.append("poor_fit")
    if ratio < MIN_AMPLITUDE_TO_RESIDUAL:
        reasons.append("low_contrast")
    if sigmas.max() / sigmas.min() > MAX_AXIS_RATIO:
        reasons.append("elongated")
    record["accepted"] = int(not reasons)
    record["reason"] = ";".join(reasons) or "accepted"
    return record


def peak_signal(record: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fitted atomic peak alone (the fitted constant background is excluded)."""
    params = [0.0, record["amplitude"], record["x"], record["y"],
              np.log(record["sigma_1"]), np.log(record["sigma_2"]), record["theta_rad"]]
    return gaussian(params, np.asarray(x).ravel(), np.asarray(y).ravel())[0].reshape(np.shape(x))


def subtract_A(image: np.ndarray, records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the accepted A peaks from the image over an 11 x 11 footprint."""
    model = np.zeros(image.shape, float)
    for record in records:
        if not record["accepted"]:
            continue
        half = record["fit_halfwidth"] + 1
        col, row = record["start_x"] - 1, record["start_y"] - 1
        x0, x1 = max(0, col - half), min(image.shape[1], col + half + 1)
        y0, y1 = max(0, row - half), min(image.shape[0], row + half + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        model[y0:y1, x0:x1] += peak_signal(record, xx + 1, yy + 1)
    return image - model, model


def build_topology(sites: list[dict], basis: np.ndarray, origin: np.ndarray) -> dict[str, dict]:
    """Associate every B site with the four A sites of its lattice cell."""
    a_sites = [s for s in sites if s["species"] == "A"]
    b_sites = [s for s in sites if s["species"] == "B"]
    inverse = np.linalg.inv(basis)
    indices = round_pixel((np.array([[s["x"], s["y"]] for s in a_sites]) - origin) @ inverse)
    if len({tuple(i) for i in indices}) != len(indices):
        raise RuntimeError("two template A sites map to the same lattice cell")
    lookup = {tuple(index): site for index, site in zip(indices, a_sites)}

    topology = {}
    for site in b_sites:
        u, v = np.floor((np.array([site["x"], site["y"]]) - origin) @ inverse).astype(int)
        keys = [(u, v), (u + 1, v), (u + 1, v + 1), (u, v + 1)]
        neighbours = [lookup[key] for key in keys if key in lookup]
        enclosed = False
        if len(neighbours) == 4:
            polygon = np.array([[s["x"], s["y"]] for s in neighbours])
            point = np.array([site["x"], site["y"]])
            edges = np.roll(polygon, -1, axis=0) - polygon
            offsets = point - polygon
            cross = edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]
            enclosed = bool(np.all(cross >= 0) or np.all(cross <= 0))
        topology[site["site_id"]] = dict(
            lattice_u=int(u), lattice_v=int(v),
            A_ids=[s["site_id"] for s in neighbours],
            n_manual_A=len(neighbours), enclosed_by_four_A=enclosed,
        )
    return topology


def trace_columns(image: np.ndarray, sites: list[dict], topology: dict[str, dict]) -> list[dict]:
    """Trace A columns, subtract them and trace the B columns of complete cells."""
    records: list[dict] = []
    a_records: dict[str, dict] = {}
    for site in sites:
        if site["species"] != "A":
            continue
        record = dict(site_id=site["site_id"], species="A", template_x=site["x"], template_y=site["y"])
        record.update(fit_peak(image, (site["x"], site["y"]), "A"))
        records.append(record)
        a_records[site["site_id"]] = record

    residual, _ = subtract_A(image, records)

    for site in sites:
        if site["species"] != "B":
            continue
        cell = topology[site["site_id"]]
        neighbours = [a_records[i] for i in cell["A_ids"]]
        record = dict(
            site_id=site["site_id"], species="B", template_x=site["x"], template_y=site["y"],
            A_neighbor_ids="|".join(cell["A_ids"]), n_A_success=sum(a["accepted"] for a in neighbours),
        )
        if cell["n_manual_A"] != 4 or not cell["enclosed_by_four_A"]:
            record.update(accepted=0, reason="not_enclosed_by_four_manual_A",
                          x=np.nan, y=np.nan, fit_r2=np.nan)
            records.append(record)
            continue
        if record["n_A_success"] != 4:
            record.update(accepted=0, reason="four_A_not_all_traced",
                          x=np.nan, y=np.nan, fit_r2=np.nan)
            records.append(record)
            continue
        centre = np.mean([[a["x"], a["y"]] for a in neighbours], axis=0)
        record.update(four_A_mean_x=float(centre[0]), four_A_mean_y=float(centre[1]))
        record.update(fit_peak(residual, centre, "B"))
        records.append(record)
    return records


def main() -> None:
    for projection in common.PROJECTIONS:
        image = common.load_image(projection, "experimental")
        registered = common.read_rows(common.OUTPUT_DIR / f"template_registered_projection_{projection}.csv")
        sites = [
            {"site_id": r["site_id"], "species": r["species"],
             "x": float(r["experimental_x"]), "y": float(r["experimental_y"])}
            for r in registered
        ]
        lattice = common.load_lattice(projection)
        topology = build_topology(sites, lattice["basis_rows_xy"], lattice["origin_xy"])
        records = trace_columns(image, sites, topology)

        fields = ["site_id", "species", "accepted", "reason", "x", "y", "start_x", "start_y",
                  "fit_r2", "amplitude", "sigma_1", "sigma_2", "theta_rad", "center_shift",
                  "nfev", "n_A_success", "four_A_mean_x", "four_A_mean_y", "A_neighbor_ids"]
        rows = []
        for record in records:
            rows.append({name: (repr(record[name]) if isinstance(record.get(name), float) else record.get(name, ""))
                         for name in fields})
        common.write_rows(common.OUTPUT_DIR / f"traced_sites_projection_{projection}.csv", rows, fields)

        for species in common.SPECIES:
            subset = [r for r in records if r["species"] == species]
            accepted = sum(int(r["accepted"]) for r in subset)
            print(f"projection {projection}: {species}-site columns {accepted}/{len(subset)} accepted", flush=True)


if __name__ == "__main__":
    main()
