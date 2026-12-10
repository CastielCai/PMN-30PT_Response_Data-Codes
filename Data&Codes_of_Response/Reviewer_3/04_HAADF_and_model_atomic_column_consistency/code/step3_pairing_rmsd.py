"""Step 3 - pair traced columns with model columns and compute 2-D deviations.

Pairing uses fixed crystallographic identities: the projected columns of the
reconstructed model carry integer lattice indices, the template sites are
indexed in the same lattice, and the integer offset between the two index
frames is determined once per projection by a majority vote.  No distance
threshold on the experimental positions is applied.

For every projection a single proper rigid transform (rotation + translation,
no scaling, no reflection) is fitted to all accepted A+B pairs together; the
per-column deviations are then computed in this common frame.

Run:  python code/step3_pairing_rmsd.py
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

import common

# Relative scattering weights used only to build a coarse synthetic image for
# the initial translation; they never enter any reported coordinate or RMSD.
COARSE_WEIGHT_A = 82 ** 1.7
COARSE_WEIGHT_B = 30 ** 1.7
INITIAL_MATCH_RADIUS_PIXEL = 4.0
IDENTITY_MATCH_RADIUS_PIXEL = 4.0
BIN_WIDTH_PM = 5.0
MAX_DEVIATION_PM = 130.0


def initial_alignment(columns: list[dict], reference: np.ndarray, sites: list[dict]):
    """Coarse model -> template transform used only to seed the identity vote."""
    xy = np.array([[c["model_x"], c["model_y"]] for c in columns], dtype=float)
    species = np.array([c["species"] for c in columns])
    counts = np.array([c["n_atoms"] for c in columns], dtype=float)
    center = (np.array(reference.shape[::-1]) + 1) / 2
    shift0 = center - np.average(xy, axis=0, weights=counts)

    pixels = np.rint(xy + shift0).astype(int) - 1
    synthetic = np.zeros(reference.shape, float)
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < reference.shape[1])
              & (pixels[:, 1] >= 0) & (pixels[:, 1] < reference.shape[0]))
    weights = counts * np.where(species == "A", COARSE_WEIGHT_A, COARSE_WEIGHT_B)
    np.add.at(synthetic, (pixels[inside, 1], pixels[inside, 0]), weights[inside])
    synthetic = gaussian_filter(synthetic, 1.3)

    target = reference.astype(float) - np.percentile(reference, 1)
    correlation = fftconvolve(target, synthetic[::-1, ::-1], mode="full")
    dy, dx = np.array(np.unravel_index(correlation.argmax(), correlation.shape)) - np.array(synthetic.shape) + 1

    rotation = np.eye(2)
    translation = shift0 + np.array([dx, dy])
    template_xy = np.array([[s["x"], s["y"]] for s in sites], dtype=float)
    template_species = np.array([s["species"] for s in sites])

    history = []
    for iteration in range(20):
        model_index, template_index = [], []
        for name in common.SPECIES:
            mine = np.flatnonzero(species == name)
            theirs = np.flatnonzero(template_species == name)
            moved = xy[mine] @ rotation + translation
            distance, nearest = cKDTree(template_xy[theirs]).query(moved)
            back = cKDTree(moved).query(template_xy[theirs])[1]
            mutual = (distance < INITIAL_MATCH_RADIUS_PIXEL) & (back[nearest] == np.arange(len(mine)))
            model_index.extend(mine[mutual])
            template_index.extend(theirs[nearest[mutual]])
        if len(model_index) < 3:
            raise RuntimeError("fewer than three column matches during the initial alignment")
        new_rotation, new_translation = common.rigid(xy[model_index], template_xy[template_index])
        change = float(np.max(np.abs(xy @ new_rotation + new_translation - xy @ rotation - translation)))
        rotation, translation = new_rotation, new_translation
        history.append(dict(iteration=iteration + 1, n_pairs=len(model_index), max_update_pixel=change))
        if change < 1e-9:
            break
    return rotation, translation, dict(coarse_translation_xy=[int(dx), int(dy)],
                                       initial_centering_xy=shift0.tolist(), iterations=history)


def build_identity(columns: list[dict], sites: list[dict], lattice: dict, rotation: np.ndarray,
                   translation: np.ndarray, projection: str):
    """Map every projected model column to its template site (fixed lattice identity)."""
    basis = lattice["basis_rows_xy"]
    origin = lattice["origin_xy"]
    inverse = np.linalg.inv(basis)
    mappings: dict[str, str] = {}
    info: dict[str, dict] = {}

    for name in common.SPECIES:
        model_columns = [c for c in columns if c["species"] == name]
        template_sites = [s for s in sites if s["species"] == name]
        template_xy = np.array([[s["x"], s["y"]] for s in template_sites], dtype=float)
        offset = np.zeros(2) if name == "A" else np.array([0.5, 0.5])
        uv = np.floor((template_xy - origin) @ inverse - offset + 0.5).astype(int)
        lookup = {tuple(index): site for index, site in zip(uv, template_sites)}
        if len(lookup) != len(template_sites):
            raise RuntimeError("duplicate template lattice identity")

        keys = np.array([[-c["key_2"], c["key_1"]] for c in model_columns], dtype=int)
        moved = np.array([[c["model_x"], c["model_y"]] for c in model_columns]) @ rotation + translation
        distance, nearest = cKDTree(template_xy).query(moved)
        votes = Counter(map(tuple, (uv[nearest] - keys)[distance < IDENTITY_MATCH_RADIUS_PIXEL]))
        if not votes:
            raise RuntimeError(f"no lattice identity votes for {name}-site columns")
        best, count = votes.most_common(1)[0]
        if count / sum(votes.values()) <= 0.99:
            raise RuntimeError(f"ambiguous lattice identity offset for {name}-site columns")

        mapped = 0
        for key, column in zip(keys, model_columns):
            site = lookup.get(tuple(key + best))
            if site is not None:
                mappings[column["column_id"]] = site["site_id"]
                mapped += 1
        info[name] = dict(
            lattice_offset_uv=[int(v) for v in best],
            offset_votes=int(count), all_votes=int(sum(votes.values())),
            n_model_columns=len(model_columns), n_template_sites=len(template_sites), n_mapped=mapped,
        )
    if len(set(mappings.values())) != len(mappings):
        raise RuntimeError("two model columns were mapped onto one template site")
    return mappings, info


def pair_columns(columns: list[dict], traced: dict[str, dict], identities: dict[str, str]):
    pairs = []
    for column in columns:
        record = traced.get(identities.get(column["column_id"]))
        if record is not None and record["accepted"]:
            if record["species"] != column["species"]:
                raise RuntimeError("pairing mixed A- and B-site columns")
            pairs.append((column, record))
    return pairs


def main() -> None:
    pooled: dict[str, list[float]] = {name: [] for name in common.SPECIES}
    deviation_rows: list[dict] = []
    summary: dict[str, dict] = {"pixel_size_pm": common.PIXEL_SIZE_PM, "projections": {}}
    table_rows: list[dict] = []

    for projection in common.PROJECTIONS:
        columns = common.load_model_columns(projection)
        sites = [
            {"site_id": r["site_id"], "species": r["species"], "x": float(r["experimental_x"]),
             "y": float(r["experimental_y"])}
            for r in common.read_rows(common.OUTPUT_DIR / f"template_registered_projection_{projection}.csv")
        ]
        traced = {
            r["site_id"]: {"site_id": r["site_id"], "species": r["species"], "accepted": int(r["accepted"]),
                           "x": float(r["x"]), "y": float(r["y"])}
            for r in common.read_rows(common.OUTPUT_DIR / f"traced_sites_projection_{projection}.csv")
        }
        reference = common.load_image(projection, "reference")
        lattice = common.load_lattice(projection)

        coarse_rotation, coarse_translation, coarse = initial_alignment(columns, reference, sites)
        identities, identity_info = build_identity(
            columns, sites, lattice, coarse_rotation, coarse_translation, projection
        )
        pairs = pair_columns(columns, traced, identities)
        if len(pairs) < 10:
            raise RuntimeError(f"too few pairs for projection {projection}")

        model_xy = np.array([[c["model_x"], c["model_y"]] for c, _ in pairs])
        experimental_xy = np.array([[r["x"], r["y"]] for _, r in pairs])
        species = np.array([c["species"] for c, _ in pairs])
        rotation, translation = common.rigid(model_xy, experimental_xy)
        delta = experimental_xy - model_xy @ rotation - translation
        aligned = model_xy @ rotation + translation

        statistics = {}
        for name in common.SPECIES:
            selected = species == name
            statistics[name] = common.deviation_metrics(delta[selected])
            pooled[name].extend((np.linalg.norm(delta[selected], axis=1) * common.PIXEL_SIZE_PM).tolist())
            deviation_rows.extend(
                {
                    "projection": projection,
                    "species": name,
                    "site_id": pairs[i][1]["site_id"],
                    "column_id": pairs[i][0]["column_id"],
                    "model_x_pixel": repr(float(model_xy[i, 0])),
                    "model_y_pixel": repr(float(model_xy[i, 1])),
                    "aligned_model_x_pixel": repr(float(aligned[i, 0])),
                    "aligned_model_y_pixel": repr(float(aligned[i, 1])),
                    "experimental_x_pixel": repr(float(experimental_xy[i, 0])),
                    "experimental_y_pixel": repr(float(experimental_xy[i, 1])),
                    "dx_pm": repr(float(delta[i, 0] * common.PIXEL_SIZE_PM)),
                    "dy_pm": repr(float(delta[i, 1] * common.PIXEL_SIZE_PM)),
                    "distance_pm": repr(float(np.linalg.norm(delta[i]) * common.PIXEL_SIZE_PM)),
                }
                for i in np.flatnonzero(selected)
            )
            table_rows.append({
                "projection": projection, "species": name,
                "n_pairs": statistics[name]["n_pairs"],
                "rmsd_pm": repr(statistics[name]["rmsd_pm"]),
                "mean_distance_pm": repr(statistics[name]["mean_distance_pm"]),
                "median_distance_pm": repr(statistics[name]["median_distance_pm"]),
                "mean_dx_pm": repr(statistics[name]["mean_dx_pm"]),
                "mean_dy_pm": repr(statistics[name]["mean_dy_pm"]),
                "sd_x_pm": repr(statistics[name]["sd_x_pm"]),
                "sd_y_pm": repr(statistics[name]["sd_y_pm"]),
            })

        summary["projections"][projection] = dict(
            rigid_R=rotation.tolist(),
            rigid_t_pixel=translation.tolist(),
            rigid_rotation_deg=float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0]))),
            determinant=float(np.linalg.det(rotation)),
            n_pairs_total=len(pairs),
            statistics=statistics,
            identity=identity_info,
            initial_alignment=coarse,
            fit_alignment="single common A+B proper rigid fit, equal weights, no residual rejection",
        )
        print(
            f"projection {projection}: {len(pairs)} pairs, A rmsd "
            f"{statistics['A']['rmsd_pm']:.2f} pm (n={statistics['A']['n_pairs']}), B rmsd "
            f"{statistics['B']['rmsd_pm']:.2f} pm (n={statistics['B']['n_pairs']})",
            flush=True,
        )

    # pooled statistics over both projections
    for name in common.SPECIES:
        values = np.array(pooled[name], dtype=float)
        summary.setdefault("pooled", {})[name] = {
            "n_pairs": int(values.size),
            "rmsd_pm": float(np.sqrt(np.mean(values ** 2))),
            "mean_distance_pm": float(values.mean()),
            "median_distance_pm": float(np.median(values)),
        }
        table_rows.append({
            "projection": "+".join(common.PROJECTIONS), "species": name,
            "n_pairs": int(values.size),
            "rmsd_pm": repr(summary["pooled"][name]["rmsd_pm"]),
            "mean_distance_pm": repr(summary["pooled"][name]["mean_distance_pm"]),
            "median_distance_pm": repr(summary["pooled"][name]["median_distance_pm"]),
            "mean_dx_pm": "", "mean_dy_pm": "", "sd_x_pm": "", "sd_y_pm": "",
        })

    edges = np.arange(0.0, MAX_DEVIATION_PM + BIN_WIDTH_PM, BIN_WIDTH_PM)
    histogram_rows = []
    for name in common.SPECIES:
        counts, _ = np.histogram(np.array(pooled[name]), bins=edges)
        for lower, upper, count in zip(edges[:-1], edges[1:], counts):
            histogram_rows.append({"species": name, "lower_pm": repr(float(lower)),
                                   "upper_pm": repr(float(upper)), "count": int(count)})

    common.write_rows(common.OUTPUT_DIR / "paired_deviations.csv", deviation_rows)
    common.write_rows(common.OUTPUT_DIR / "rmsd_summary.csv", table_rows)
    common.write_rows(common.OUTPUT_DIR / "histogram_counts.csv", histogram_rows)
    common.write_json(common.OUTPUT_DIR / "pairing_summary.json", summary)

    print(
        f"pooled 01+05: A rmsd {summary['pooled']['A']['rmsd_pm']:.2f} pm "
        f"(n={summary['pooled']['A']['n_pairs']}), B rmsd {summary['pooled']['B']['rmsd_pm']:.2f} pm "
        f"(n={summary['pooled']['B']['n_pairs']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
