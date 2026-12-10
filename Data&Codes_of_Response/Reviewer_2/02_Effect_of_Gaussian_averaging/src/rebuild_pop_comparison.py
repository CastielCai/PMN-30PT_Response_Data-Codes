"""Recompute the R2C5 smoothing sweep and POP residuals from numeric data.

Run with Python + NumPy + SciPy + Matplotlib. All paths are script-relative.
Original MATLAB and input files are never modified.
"""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from scipy.io import loadmat, savemat
from scipy.ndimage import convolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent / '08_polar&domain&POP'
A_NM = 0.4
SLICE = 11  # MATLAB L = 12, same section as the supplied figures
DD = np.arange(1, 17)
source = ROOT / 'input/Model_output_02_Final_model.mat'
ref_file = ROOT / 'output/smoothed_polar_vector.mat'
saved_map_file = ROOT / 'output/Correlation_map.mat'
a = loadmat(source)
lat = a['Blat_final'].astype(int)
lat -= lat.min(axis=0)
idx = tuple(lat.T)
shape = tuple(lat.max(axis=0) + 1)
assert len(np.unique(lat, axis=0)) == len(lat)
assert not np.any(a['B_prop'][:, 0] == 0), 'Empty sites require the original filling procedure.'
raw = (a['B_tr_rep'] + 2) / 3 - ((a['A_trace'] + 2) / 3)[a['polar_set_f'][:, 1:9].astype(int)-1].mean(axis=1)
ref_vectors = loadmat(ref_file)['field_out']
assert ref_vectors.shape == raw.shape
occupied = np.zeros(shape)
occupied[idx] = 1
raw_grid = np.zeros(shape + (3,))
raw_grid[idx] = raw


def sphere(k):
    r = int(np.floor(np.sqrt(k + .1)))
    d2 = np.sum((np.indices((2*r+1,)*3)-r)**2, axis=0)
    return (d2 <= k+.1).astype(float)


# Original surface exclusion: all 19 sites within sqrt(2.1) must exist.
valid = (occupied > 0) & (convolve(occupied, sphere(2), mode='constant') >= 18.5)
pop_kernel = sphere(6)
pop_denom = convolve(occupied, pop_kernel, mode='constant')


def calc_pop(vectors):
    grid = np.zeros(shape + (3,))
    grid[idx] = vectors
    # MATLAB norm(mean(c_vset),1): L1 norm, NOT Euclidean magnitude.
    local_mean = np.stack([convolve(grid[..., j], pop_kernel, mode='constant') /
                           np.maximum(pop_denom, 1) for j in range(3)], axis=-1)
    return np.where(valid, np.abs(local_mean).sum(axis=-1), 0)


ref_pop = calc_pop(ref_vectors)
saved = loadmat(saved_map_file)['c_Dmap']
saved_full = np.zeros(shape)
saved_full[tuple(slice(0, n) for n in saved.shape)] = saved
assert np.array_equal(valid, saved_full != 0), 'Reference and calculated masks differ.'
reference_error = float(np.max(np.abs(ref_pop-saved_full)))
assert reference_error < 1e-12

# Shell sums implement fieldsmooth_2405 exactly, including its local shell-rank
# coefficient assignment at boundary sites where a distance shell is absent.
shell_n, shell_v, shell_d2 = [], [], []
q = np.indices((9, 9, 9))-4
dist2 = np.sum(q*q, axis=0)
for d in np.unique(dist2[dist2 <= 16.1]):
    shell = (dist2 == d).astype(float)
    shell_d2.append(d)
    shell_n.append(convolve(occupied, shell, mode='constant')[idx])
    shell_v.append(np.stack([convolve(raw_grid[..., j], shell, mode='constant')[idx]
                            for j in range(3)], axis=1))
shell_d2 = np.array(shell_d2)
shell_n, shell_v = np.array(shell_n), np.array(shell_v)
diameters = (2*np.sqrt(DD)+1)*A_NM  # labels in the supplied screenshot
sigma_arg = np.sqrt(DD+.1)
sigma_eff_nm = np.sqrt(.455/2)*sigma_arg*A_NM
rows, pops, vectors = [], [], []
for k, diameter, sigma_arg_i, sigma_eff in zip(DD, diameters, sigma_arg, sigma_eff_nm):
    take = shell_d2 <= k+.1
    counts, sums = shell_n[take], shell_v[take]
    rank = np.cumsum(counts > 0, axis=0)-1
    s = .455*(k+.1)
    weights = np.exp(-shell_d2[take][rank]/s)
    smoothed = np.sum(weights[..., None]*sums, axis=0) / np.sum(weights*counts, axis=0)[:, None]
    current = calc_pop(smoothed)
    diff = current-ref_pop
    n = int(sphere(k).sum()-1)
    residual = float(100*np.sum(np.abs(diff[valid]))/np.sum(np.abs(ref_pop[valid])))
    slice_mask = valid[:, SLICE, :]
    residual_slice = float(100*np.sum(np.abs(diff[:, SLICE, :][slice_mask])) /
                           np.sum(np.abs(ref_pop[:, SLICE, :][slice_mask])))
    rows.append(dict(DD=int(k), diameter_nm=float(diameter), neighbors_excluding_center=n,
                     sigma_argument_lattice_units=float(sigma_arg_i), sigma_effective_nm=float(sigma_eff),
                     total_residual_3D_percent=residual, residual_slice12_percent=residual_slice,
                     normalized_RMSE_3D_percent=float(100*np.sqrt(np.sum(diff[valid]**2)/np.sum(ref_pop[valid]**2))),
                     signed_bias_3D_percent=float(100*np.sum(diff[valid])/np.sum(ref_pop[valid])),
                     sum_abs_difference=float(np.sum(np.abs(diff[valid]))),
                     reference_sum=float(np.sum(np.abs(ref_pop[valid]))), valid_voxels=int(valid.sum())))
    pops.append(current)
    vectors.append(smoothed)
    print(f'DD={k:2d}, d={diameter:.3f} nm, N={n:3d}, R3D={residual:.5f}%', flush=True)
pops = np.array(pops)
# Independent pointwise validation against the MATLAB neighborhood equations.
rng = np.random.default_rng(260928)
check_ids = np.unique(np.r_[rng.choice(len(lat), 64, replace=False),
                             np.flatnonzero(~valid[idx])[:16]])
pointwise_smooth_max_error = 0.0
pointwise_pop_max_error = 0.0
for j in check_ids:
    distance2 = np.sum((lat-lat[j])**2, axis=1)
    for i, k in enumerate(DD):
        selected = distance2 <= k+.1
        _, rank_local = np.unique(distance2[selected], return_inverse=True)
        allowed = shell_d2[shell_d2 <= k+.1]
        w = np.exp(-allowed[rank_local]/(.455*(k+.1)))
        direct = (raw[selected]*w[:, None]).sum(axis=0)/w.sum()
        pointwise_smooth_max_error = max(pointwise_smooth_max_error,
                                        float(np.max(np.abs(direct-vectors[i][j]))))
        if valid[idx][j]:
            direct_pop = np.abs(vectors[i][distance2 <= 6.1].mean(axis=0)).sum()
            pointwise_pop_max_error = max(pointwise_pop_max_error,
                                         float(abs(direct_pop-pops[(i,)+tuple(lat[j])])))
assert pointwise_smooth_max_error < 1e-12
assert pointwise_pop_max_error < 1e-12
with (OUT/'POP_residuals_3D.csv').open('w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
savemat(OUT/'POP_comparison_data.mat', dict(
    lattice_indices_1based=lat+1, valid_mask=valid, reference_vectors=ref_vectors,
    reference_POP=ref_pop, smoothed_vectors=np.moveaxis(np.array(vectors), 0, -1),
    POP_by_smooth=np.moveaxis(pops, 0, -1), DD=DD, diameter_nm=diameters,
    sigma_effective_nm=sigma_eff_nm, slice_index_MATLAB=12,
    residual_3D_percent=[r['total_residual_3D_percent'] for r in rows]), do_compression=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.titlesize': 11, 'axes.labelsize': 11, 'svg.fonttype': 'none',
                     'axes.spines.top': False, 'axes.spines.right': False})
cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('#f2f3f5')
diffmap = plt.get_cmap('RdBu_r').copy(); diffmap.set_bad('#f2f3f5')
mask2 = valid[:, SLICE, :]
all_sections = np.concatenate([ref_pop[:, SLICE, :][None], pops[:, :, SLICE, :]])
vmax = np.ceil(all_sections[:, mask2].max()*2)/2
norm = Normalize(0, vmax)
delta = pops-ref_pop
delta_limit = np.ceil(np.max(np.abs(delta[:, :, SLICE, :][:, mask2]))*10)/10
dnorm = Normalize(-delta_limit, delta_limit)
extent = [-.5*A_NM, (shape[2]-.5)*A_NM, (shape[0]-.5)*A_NM, -.5*A_NM]


def map_ax(ax, volume, difference=False):
    im = ax.imshow(np.ma.array(volume[:, SLICE, :], mask=~mask2),
                   cmap=diffmap if difference else cmap, norm=dnorm if difference else norm,
                   extent=extent, interpolation='nearest')
    if difference:
        # Keep the particle visible even for the almost-zero reference difference.
        ax.contour(np.arange(shape[2])*A_NM, np.arange(shape[0])*A_NM,
                   mask2.astype(float), levels=[.5], colors=['#a5abb3'], linewidths=.45)
    ax.set_xticks([0, 5, 10, 15]); ax.set_yticks([0, 5, 10, 15])
    ax.tick_params(labelsize=8, length=2, color='#727780')
    for s in ax.spines.values(): s.set_visible(False)
    return im


def save_figure(fig, name, dpi=300):
    fig.savefig(OUT/f'{name}.png', dpi=dpi, facecolor='white', bbox_inches='tight')
    fig.savefig(OUT/f'{name}.svg', facecolor='white', bbox_inches='tight')
    plt.close(fig)


for difference, name in [(False, 'sigma_change_with_diameter_beautified'), (True, 'POP_difference_maps')]:
    fig, axs = plt.subplots(4, 4, figsize=(13.3, 14.7), layout='constrained')
    for i, ax in enumerate(axs.flat):
        r = rows[i]
        im = map_ax(ax, delta[i] if difference else pops[i], difference)
        ax.set_title(f"{chr(97+i)}   d = {r['diameter_nm']:.2f} nm  |  N = {r['neighbors_excluding_center']}",
                     loc='left', pad=8, fontweight='medium')
        ax.text(.025, .025, f"$R_{{3D}}$ = {r['total_residual_3D_percent']:.2f}%", transform=ax.transAxes,
                fontsize=11, weight='bold', va='bottom', color='#15202b',
                bbox=dict(boxstyle='round,pad=.28', fc='white', ec='none', alpha=.94))
        if i//4 == 3: ax.set_xlabel('z (nm)')
        if i%4 == 0: ax.set_ylabel('x (nm)')
    label = r'POP difference, $P_d-P_{ref}$ (a.u.)' if difference else 'POP (a.u.)'
    fig.colorbar(im, ax=axs, shrink=.78, fraction=.025, pad=.025, label=label)
    title = 'POP differences relative to the original smoothing' if difference else 'POP sensitivity to Gaussian smoothing diameter'
    fig.suptitle(title+'\n'+r'Section $y=12$ (lattice index)  |  Common 3D mask  |  $R_{3D}=100\,\sum|P_d-P_{ref}|/\sum|P_{ref}|$',
                 fontsize=15, linespacing=1.65)
    save_figure(fig, name)

residuals = np.array([r['total_residual_3D_percent'] for r in rows])
fig = plt.figure(figsize=(14.3, 4.9), layout='constrained')
axs = fig.subplots(1, 3, width_ratios=[1, 1.2, 1.35])
im = map_ax(axs[0], ref_pop)
axs[0].set_title('a   Original smooth: reference', loc='left', weight='bold')
axs[0].set_xlabel('z (nm)'); axs[0].set_ylabel('x (nm)')
fig.colorbar(im, ax=axs[0], shrink=.7, label='POP (a.u.)', fraction=.05)
axs[0].text(.025, .025, '$R_{3D}$ = 0.00%', transform=axs[0].transAxes,
            bbox=dict(fc='white', ec='none', alpha=.95), weight='bold')
axs[1].plot(diameters, sigma_eff_nm, '-o', color='#177c80', lw=1.8, ms=4)
axs[1].set(xlabel='Smoothing diameter d (nm)', ylabel=r'Effective Gaussian $\sigma$ (nm)')
axs[1].set_title(r'b   Gaussian width increases with d', loc='left', weight='bold')
axs[1].grid(alpha=.15)
axs[1].text(.04, .95, r'$w(r)\propto e^{-r^2/[0.455(k+0.1)]}$'+'\n'+r'$d=(2\sqrt{k}+1)\times0.4$ nm',
            transform=axs[1].transAxes, va='top', fontsize=10, linespacing=1.7)
axs[2].plot(diameters, residuals, '-o', color='#25589b', lw=1.8, ms=4)
for i in [0, int(residuals.argmin()), 15]:
    axs[2].annotate(f'{residuals[i]:.2f}%', (diameters[i], residuals[i]),
                    xytext=(0, 10), textcoords='offset points', ha='center', weight='bold', fontsize=10)
axs[2].set(xlabel='Smoothing diameter d (nm)', ylabel='Total 3D residual (%)', ylim=(0, residuals.max()*1.2))
axs[2].set_title('c   Quantitative 3D comparison', loc='left', weight='bold')
axs[2].grid(alpha=.15)
fig.suptitle('Original smooth as the reference for all 16 comparisons', fontsize=15)
save_figure(fig, 'POP_reference_and_residual_summary')

individual = OUT/'individual_POP'; individual.mkdir(exist_ok=True)
for i, r in enumerate(rows):
    fig, ax = plt.subplots(figsize=(5, 5), layout='constrained')
    im = map_ax(ax, pops[i]); ax.set_xlabel('z (nm)'); ax.set_ylabel('x (nm)')
    ax.set_title(f"d = {r['diameter_nm']:.3f} nm  |  N = {r['neighbors_excluding_center']}\n"
                 f"Total 3D residual = {r['total_residual_3D_percent']:.2f}%", linespacing=1.5)
    fig.colorbar(im, ax=ax, shrink=.8, label='POP (a.u.)')
    fig.savefig(individual/f'POP_{i+1:02d}_d_{r["diameter_nm"]:.3f}nm.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

metadata = dict(reference=str(ref_file), reference_saved_map_max_abs_error=reference_error,
                pointwise_smooth_max_error=pointwise_smooth_max_error,
                pointwise_POP_max_error=pointwise_pop_max_error,
                pointwise_validation_sites=len(check_ids),
                valid_voxels=int(valid.sum()), display_vmax=float(vmax), difference_display_limit=float(delta_limit),
                slice_index_MATLAB=12, pop_neighborhood_radius_lattice_units=float(np.sqrt(6.1)),
                expected_neighbor_counts=[6,18,26,32,56,80,80,92,122,146,170,178,202,250,250,256],
                hashes={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [source, ref_file, saved_map_file]})
assert [r['neighbors_excluding_center'] for r in rows] == metadata['expected_neighbor_counts']
(OUT/'validation.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(json.dumps(metadata, indent=2), flush=True)
