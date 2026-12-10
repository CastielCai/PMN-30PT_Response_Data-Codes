"""Reconstruct the two polar fields on the experimental B-site lattice."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import convolve
from tifffile import imread


INPUT = Path(__file__).resolve().parents[2] / "input"


def gaussian_average(lattice, vectors, denominator):
    """Reproduce the original weights on the occupied shells of the 3³ cube."""
    grid = lattice - lattice.min(axis=0)
    lookup = np.full(tuple(grid.max(axis=0) + 3), -1, dtype=int)
    lookup[tuple((grid + 1).T)] = np.arange(len(grid))
    offsets = np.array(list(product(range(-1, 2), repeat=3)))
    squared_distance = (offsets ** 2).sum(axis=1)
    rows = lookup[tuple((grid[:, None, :] + 1 + offsets).transpose(2, 0, 1))]
    valid = rows >= 0
    occupied_shells = np.column_stack([
        valid[:, squared_distance == shell].any(axis=1) for shell in range(4)
    ])
    ranks = np.cumsum(occupied_shells, axis=1) - 1
    weights = np.exp(-ranks[:, squared_distance] / denominator) * valid
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("ij,ijk->ik", weights, vectors[np.maximum(rows, 0)])


def local_mean(lattice, vectors):
    """Equal-weight mean over occupied sites within sqrt(6) lattice steps."""
    grid = lattice - lattice.min(axis=0)
    location = tuple(grid.T)
    shape = tuple(grid.max(axis=0) + 1)
    occupancy = np.zeros(shape)
    occupancy[location] = 1
    offsets = np.indices((5, 5, 5)) - 2
    kernel = (np.sum(offsets ** 2, axis=0) <= 6).astype(float)
    count = convolve(occupancy, kernel, mode="constant")[location]
    local = np.empty_like(vectors)
    for component in range(3):
        field = np.zeros(shape)
        field[location] = vectors[:, component]
        local[:, component] = convolve(field, kernel, mode="constant")[location] / count
    return local


def domain_labels(members, n_sites):
    labels = np.zeros(n_sites, dtype=int)
    for label, sites in enumerate(members, 1):
        labels[np.atleast_1d(sites).astype(int) - 1] = label
    return labels


def load_fields(samples=("MD", "EXP")):
    model = loadmat(INPUT.parents[1] / "06_final_coordinates" / "Model_output_02_Final_model.mat",
                    variable_names=["Blat_final", "B_tr_rep", "A_trace", "polar_set_f"])
    lattice = model["Blat_final"].astype(int)
    positions = (model["B_tr_rep"] + 2) / 3 * .3079
    fields = {}
    if "MD" in samples:
        mapping = loadmat(INPUT / "idx_zyx_matches.mat", variable_names=["model_source_idx"])
        rows = mapping["model_source_idx"].ravel().astype(int) - 1
        averages = imread(INPUT / "pmnpt_polar.tiff")
        if averages.shape != (100000, 3) or rows.shape != (len(lattice),):
            raise ValueError("Unexpected MD polarization field or B-site row map shape")
        md = gaussian_average(lattice, averages[rows], .455 * 3.1)
        membership = loadmat(INPUT / "PMN30PT_Domains.mat", simplify_cells=True)["cell_Domain"]
        seeds = loadmat(INPUT / "growth_seeds.mat", simplify_cells=True)["seed"]
        fields["MD"] = dict(P=md, parents=membership, seeds=seeds)
    if "EXP" in samples:
        cages = model["polar_set_f"][:, 1:9].astype(int) - 1
        displacement = (model["B_tr_rep"] - model["A_trace"][cages].mean(axis=1)) / 3
        exp = gaussian_average(lattice, displacement, 25 / 18)
        reviewed = loadmat(INPUT / "Exp_structrual_data.mat", simplify_cells=True,
                           variable_names=["cutoff_Dcell_original", "original_core"])
        fields["EXP"] = dict(P=exp, parents=reviewed["cutoff_Dcell_original"],
                             seeds=reviewed["original_core"])
    return lattice, positions, fields
