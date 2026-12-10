"""Shared constants and helpers for the 2-D atom-column tracing / RMSD package.

Conventions used throughout the package (identical to the published analysis):

* image coordinates are one-based pixel centres, ``x`` = column, ``y`` = row;
* point arrays are row vectors, so an aligned copy of ``p`` is ``p @ R + t``;
* lateral lengths are converted with the calibrated sampling of 30.79 pm/pixel.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PACKAGE_ROOT / "input"
OUTPUT_DIR = PACKAGE_ROOT / "output"
IMAGE_DIR = INPUT_DIR / "images"
TEMPLATE_DIR = INPUT_DIR / "templates"
MODEL_DIR = INPUT_DIR / "model"

PIXEL_SIZE_PM = 30.79
PROJECTIONS = ("01", "05")
SPECIES = ("A", "B")


# --------------------------------------------------------------------------- I/O
def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty table: {path}")
    fields = fieldnames or list(rows[0])
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------- input access
def load_image(projection: str, kind: str = "experimental") -> np.ndarray:
    with np.load(IMAGE_DIR / f"{kind}_projection_{projection}.npz") as data:
        return data["image"].astype(float)


def load_template(projection: str) -> list[dict]:
    """Template (reference-lattice) A/B site positions in image coordinates."""
    rows = read_rows(TEMPLATE_DIR / f"template_projection_{projection}.csv")
    return [
        {"site_id": r["site_id"], "species": r["species"], "x": float(r["x"]), "y": float(r["y"])}
        for r in rows
    ]


def load_model_columns(projection: str) -> list[dict]:
    """Column-averaged projections of the reconstructed 3-D atomic model."""
    rows = read_rows(MODEL_DIR / f"projected_columns_{projection}.csv")
    return [
        {
            "column_id": r["column_id"],
            "species": r["species"],
            "key_1": int(r["key_1"]),
            "key_2": int(r["key_2"]),
            "n_atoms": int(r["n_atoms"]),
            "model_x": float(r["model_x_pixel"]),
            "model_y": float(r["model_y_pixel"]),
        }
        for r in rows
    ]


def load_lattice(projection: str) -> dict:
    lattice = read_json(TEMPLATE_DIR / "lattice.json")[projection]
    return {
        "basis_rows_xy": np.array(lattice["basis_rows_xy"], dtype=float),
        "origin_xy": np.array(lattice["origin_xy"], dtype=float),
    }


# -------------------------------------------------------------------- geometry
def rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares proper rigid transform with ``target ~ source @ R + t``.

    Equal weights, no scaling and no reflection (a reflection would flip the
    handedness of the two coordinate frames).
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    correction = np.eye(2)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    return rotation, target_mean - source_mean @ rotation


def deviation_metrics(delta_pixel: np.ndarray) -> dict:
    """Statistics of 2-D deviation vectors given in pixel units."""
    delta_pm = np.asarray(delta_pixel, dtype=float) * PIXEL_SIZE_PM
    distance_pm = np.linalg.norm(delta_pm, axis=1)
    return {
        "n_pairs": int(len(delta_pm)),
        "rmsd_pm": float(np.sqrt(np.mean(np.sum(delta_pm**2, axis=1)))),
        "rmsd_pixel": float(np.sqrt(np.mean(np.sum(delta_pixel**2, axis=1)))),
        "mean_distance_pm": float(distance_pm.mean()),
        "median_distance_pm": float(np.median(distance_pm)),
        "max_distance_pm": float(distance_pm.max()),
        "mean_dx_pm": float(delta_pm[:, 0].mean()),
        "mean_dy_pm": float(delta_pm[:, 1].mean()),
        "sd_x_pm": float(delta_pm[:, 0].std(ddof=1)),
        "sd_y_pm": float(delta_pm[:, 1].std(ddof=1)),
    }
