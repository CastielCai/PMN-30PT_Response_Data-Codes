"""Domain vector averages: count histogram and polarity-preserving stereograms."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Circle

UNIT = r'$\mu$C cm$^{-2}$'
CELL_MARKER_SCALE = 0.18  # matplotlib scatter size (pt^2) per unit cell


def domain_marker_sizes(cell_counts):
    counts=np.asarray(cell_counts,dtype=float).reshape(-1)
    if not np.all(np.isfinite(counts) & (counts > 0)):
        raise ValueError('Every domain must have a positive finite unit-cell count.')
    return CELL_MARKER_SCALE*counts


def project_directions(vectors):
    """Separate hemispheres, projecting each from the opposite pole to z=0.

    The signs of x and y are unchanged in either panel. Negative-z vectors
    are NOT negated, rotated or mapped to symmetry-equivalent directions.
    """
    magnitude = np.linalg.norm(vectors, axis=1)
    if np.any(magnitude <= 1e-12):
        raise ValueError('A zero net vector has no defined direction.')
    unit = vectors / magnitude[:, None]
    xy = unit[:, :2] / (1 + np.abs(unit[:, 2, None]))
    hemisphere = np.where(unit[:, 2] >= 0, 1, -1)
    return magnitude, unit, xy, hemisphere


def _save(fig, path):
    if any(path.with_suffix('.'+extension).exists() for extension in ('png','svg')):
        raise FileExistsError('Use a new figure version directory; existing images must not be overwritten.')
    for extension in ('png', 'svg'):
        fig.savefig(path.with_suffix('.' + extension), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def draw_histogram(magnitudes, global_magnitude, mean_local_magnitude, edges, out):
    fig, ax = plt.subplots(figsize=(7.8, 5.1), layout='constrained')
    counts, _, _ = ax.hist(magnitudes, bins=edges, color='#5B93AD', edgecolor='#284C60', linewidth=1.05)
    ax.axvline(global_magnitude, color='#B44F3B', ls=(0, (5, 3)), lw=2,
               label=f'Whole-volume net polarization: {global_magnitude:.2f} '+UNIT)
    ax.axvline(mean_local_magnitude, color='#39866B', ls=(0, (3, 2)), lw=2,
               label=f'Mean local polarization magnitude: {mean_local_magnitude:.2f} '+UNIT)
    for center, count in zip((edges[:-1]+edges[1:])/2, counts):
        if count:
            ax.text(center, count+.17, str(int(count)), ha='center', va='bottom', fontsize=10)
    ax.set(xlabel='Domain net polarization magnitude ('+UNIT+')', ylabel='Number of domains',
           xlim=(edges[0], edges[-1]), ylim=(0, counts.max()+3.1))
    ax.set_title('Distribution of domain net polarization', fontsize=15, pad=13)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none', framealpha=1, fontsize=10.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.16)
    ax.set_axisbelow(True)
    _save(fig, out/'domain_net_polarization_histogram')


def direction_label(hkl):
    return '$[' + ''.join(str(int(h)) if h >= 0 else r'\overline{'+str(int(-h))+'}' for h in hkl) + ']$'


def reference_directions(sign):
    """Eight interior low-index poles; the central pole is labeled separately."""
    hkl = np.array([(1,0,sign),(0,1,sign),(-1,0,sign),(0,-1,sign),
                    (1,1,sign),(-1,1,sign),(-1,-1,sign),(1,-1,sign)])
    _, _, positions, _ = project_directions(hkl)
    return hkl, positions


def _stereographic_grid(ax, upper):
    theta = np.linspace(0, 2*np.pi, 721)
    for angle in (45, 90):
        radius = np.tan(np.deg2rad(angle)/2)
        ax.plot(radius*np.cos(theta), radius*np.sin(theta),
                color='#53616B' if angle == 90 else '#CBD2D7', lw=1.2 if angle == 90 else .8, zorder=0)
    for phi in np.arange(0, 180, 45):
        direction = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
        ax.plot([-direction[0], direction[0]], [-direction[1], direction[1]], color='#DBE0E4', lw=.7, zorder=0)
    for angle in (45,):
        radius = np.tan(np.deg2rad(angle)/2)
        phi = np.deg2rad(-67.5)
        ax.text(radius*np.cos(phi), radius*np.sin(phi), f'{angle}°', fontsize=9,
                color='#78838C', ha='center', va='center', zorder=1,
                bbox=dict(facecolor='white', edgecolor='none', pad=.25, alpha=.8))
    for h, k in [(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]:
        u = np.array([h, k], dtype=float); u /= np.linalg.norm(u)
        ha = 'center' if h == 0 else ('left' if h > 0 else 'right')
        va = 'center' if k == 0 else ('bottom' if k > 0 else 'top')
        ax.text(*(u*1.045), direction_label((h,k,0)), ha=ha, va=va, fontsize=11)
    ax.plot(0, 0, '+', color='#707B83', ms=6, mew=.8, zorder=1)
    ax.text(0, -1.24, 'Center: '+('[001]' if upper else r'$[00\overline{1}]$'),
            fontsize=10.5, color='#39464F', ha='center', va='top')
    ax.set(xlim=(-1.34, 1.34), ylim=(-1.36, 1.23), aspect='equal')
    ax.set_axis_off()


def draw_stereogram(magnitudes, xy, hemisphere, out, global_vector=None, cell_counts=None):
    sizes=domain_marker_sizes(cell_counts)
    assert len(sizes)==len(magnitudes)
    fig = plt.figure(figsize=(12.4, 6.65), layout='constrained')
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, .046], height_ratios=[1,.13], wspace=.035)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    color_axis = fig.add_subplot(grid[0, 2])
    size_axis = fig.add_subplot(grid[1, :2]);size_axis.set_axis_off()
    norm = Normalize(0, np.ceil(magnitudes.max()/10)*10)
    net = None if global_vector is None else project_directions(np.asarray(global_vector).reshape(1,3))
    for ax, sign, title in zip(axes, (1, -1), ('Upper hemisphere', 'Lower hemisphere')):
        mask = hemisphere == sign
        _stereographic_grid(ax, sign == 1)
        order=np.flatnonzero(mask)[np.argsort(-sizes[mask],kind='stable')]
        points = ax.scatter(xy[order, 0], xy[order, 1], c=magnitudes[order], cmap='viridis', norm=norm,
                            s=sizes[order], edgecolors='#26343D', linewidths=.65, zorder=3)
        directions, positions = reference_directions(sign)
        ax.scatter(positions[:,0], positions[:,1], marker='+', s=35, c='#79838B', linewidths=.9, zorder=2)
        if net is not None and int(net[3][0]) == sign:
            position = net[2][0]
            ax.scatter(*position, c=[net[0][0]], cmap='viridis', norm=norm,
                       s=79, edgecolors='#26343D', linewidths=.8, zorder=6)
            ax.add_patch(Circle(position, radius=.067, fill=False, edgecolor='#C93637',
                                linewidth=1.8, linestyle=(0,(3,2)), zorder=7))
            ax.annotate('Net polarization\n'+f'{net[0][0]:.2f} '+UNIT,position,xytext=(.56,1.12),
                        textcoords='data',ha='center',va='center',color='#BC3035',fontsize=10.2,
                        arrowprops=dict(arrowstyle='-',color='#C93637',lw=.9,shrinkB=12),zorder=7)
        ax.set_title(title + (r' ($P_z\geq 0$)' if sign == 1 else r' ($P_z<0$)'), fontsize=13, pad=14)
    bar = fig.colorbar(points, cax=color_axis)
    bar.set_label('Net polarization magnitude ('+UNIT+')', labelpad=11)
    bar.set_ticks(np.arange(0, norm.vmax+1, 20))
    legend_counts=[100,500,1000]
    handles=[size_axis.scatter([],[],s=domain_marker_sizes([n])[0],c='#B9C2C9',
                              edgecolors='#26343D',linewidths=.65) for n in legend_counts]
    size_axis.legend(handles,[f'{n:,}' for n in legend_counts],loc='center',ncol=3,
                     title=r'Domain size (unit cells; marker area $\propto N$)',frameon=False,
                     columnspacing=3,handletextpad=1.3,labelspacing=1.1,fontsize=11,title_fontsize=11)
    fig.suptitle('Stereographic projection of domain net polarization', fontsize=15)
    fig.canvas.draw()
    # Place crystallographic labels in nearby empty space without moving data.
    for ax, sign in zip(axes, (1,-1)):
        obstacle_points = xy[hemisphere == sign]
        # Include variable marker outlines when placing reference labels.
        pixel_centers=ax.transData.transform(obstacle_points)
        radii=np.sqrt(sizes[hemisphere==sign])/2*fig.dpi/72
        angles=np.linspace(0,2*np.pi,13)
        outlines=pixel_centers[:,None,:]+radii[:,None,None]*np.column_stack((np.cos(angles),np.sin(angles)))[None,:,:]
        obstacle_points=np.vstack((obstacle_points,ax.transData.inverted().transform(outlines.reshape(-1,2))))
        if net is not None and int(net[3][0]) == sign:
            angles=np.linspace(0,2*np.pi,13)
            ring=net[2][0]+.067*np.column_stack((np.cos(angles),np.sin(angles)))
            obstacle_points=np.vstack((obstacle_points,net[2],ring))
        _label_reference_poles(ax, obstacle_points, sign)
    _save(fig, out/'domain_net_polarization_stereographic')


def _label_reference_poles(ax, points, sign):
    directions, positions = reference_directions(sign)
    dpi = ax.figure.dpi
    obstacles = ax.transData.transform(np.vstack((points, positions, [[0,0]])))
    label_boxes = []
    for hkl, pos in zip(directions, positions):
        label = direction_label(hkl)
        candidates = []
        for radius in (17,25,34,43):
            for angle in np.arange(0,360,30):
                delta = radius*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
                text = ax.annotate(label,pos,xytext=delta,textcoords='offset points',
                                   ha='center',va='center',fontsize=9.6,color='#58636C')
                box = text.get_window_extent(ax.figure.canvas.get_renderer()).expanded(1.12,1.25)
                margin = 5*dpi/72
                data_conflicts = sum((obstacles[:,0] >= box.x0-margin) & (obstacles[:,0] <= box.x1+margin)
                                     & (obstacles[:,1] >= box.y0-margin) & (obstacles[:,1] <= box.y1+margin))
                label_conflicts = sum(box.overlaps(b) for b in label_boxes)
                center_data = ax.transData.inverted().transform([(box.x0+box.x1)/2,(box.y0+box.y1)/2])
                penalty = 1000*(data_conflicts+label_conflicts) + radius + 2000*(np.linalg.norm(center_data)>.92)
                candidates.append((penalty,delta,box))
                text.remove()
        _, delta, box = min(candidates,key=lambda item:item[0])
        label_boxes.append(box)
        ax.annotate(label,pos,xytext=delta,textcoords='offset points',ha='center',va='center',
                    fontsize=9.6,color='#58636C',zorder=4,
                    arrowprops=dict(arrowstyle='-',color='#A9B1B7',lw=.65,shrinkA=2,shrinkB=4))


def build_domain_figures(vectors, global_magnitude, mean_local_magnitude, out, bin_width=5, global_vector=None, cell_counts=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 12, 'axes.labelsize': 12,
                         'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans'})
    magnitude, unit, xy, hemisphere = project_directions(vectors)
    high = np.ceil(max(magnitude.max(), global_magnitude, mean_local_magnitude)/bin_width)*bin_width
    edges = np.arange(0, high+bin_width/2, bin_width)
    draw_histogram(magnitude, global_magnitude, mean_local_magnitude, edges, out)
    draw_stereogram(magnitude, xy, hemisphere, out, global_vector=global_vector,cell_counts=cell_counts)
    return magnitude, unit, xy, hemisphere, edges
