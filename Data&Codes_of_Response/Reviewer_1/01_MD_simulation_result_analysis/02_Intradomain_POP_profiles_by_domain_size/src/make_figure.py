from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'output'
CSV = ROOT / 'default_POP_300_600_1000.csv'
df = pd.read_csv(CSV)
assert df['solid'].dtype == bool
assert not df.duplicated(['group', 'shell']).any()
df['displayed'] = df.solid & ~((df.group == 3) & (df.shell >= 16))
df['hidden_reason'] = np.where(df.displayed, '', np.where((df.group == 3) & (df.shell >= 16), 'G4: positive shell >= 16', 'Lower domain support: former dashed segment'))
df.to_csv(ROOT / 'display_mask.csv', index=False, encoding='utf-8-sig')
df[df.displayed].to_csv(ROOT / 'displayed_statistics.csv', index=False, encoding='utf-8-sig')

colors = ['#357B9A', '#EB8726', '#3E9A45', '#CB3038']
counts = [28, 28, 14, 4]
labels = [
    'G1: < 300 sites (n=28)',
    'G2: 300 ≤ N < 600 sites (n=28)',
    'G3: 600 ≤ N ≤ 1000 sites (n=14)',
    'G4: > 1000 sites (n=4)',
]
plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 11,
    'axes.labelsize': 13, 'axes.titlesize': 14,
    'axes.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 5, 'ytick.major.size': 5,
    'svg.fonttype': 'none', 'savefig.facecolor': 'white',
})
fig, ax = plt.subplots(figsize=(9.3, 5.8))
fig.subplots_adjust(left=.12, right=.97, bottom=.16, top=.89)
for group in range(4):
    rows = df[df.group == group].set_index('shell').reindex(range(int(df.shell.max()) + 1))
    shown = rows.displayed.eq(True).to_numpy(dtype=bool)
    x = rows.x.to_numpy(dtype=float)
    y = np.where(shown, rows['mean'], np.nan)
    sd = np.where(shown, rows.sd, np.nan)
    ax.fill_between(x, y - sd, y + sd, color=colors[group], alpha=.12, linewidth=0)
    ax.plot(x, y, color=colors[group], linewidth=2.3, marker='o', markersize=4.3,
            linestyle='-', label=labels[group], zorder=3)
ax.set(xlim=(0, 43), ylim=(0, 1),
       xlabel='Distance to own core surface (Å)',
       ylabel=r'POP$_{L1}$ (MD native units)',
       title='74-domain MD: core at zero; interface sites excluded')
ax.set_xticks(np.arange(0, 41, 10))
ax.set_yticks(np.arange(0, 1.01, .2))
ax.tick_params(top=True, right=True, width=1.2)
ax.legend(loc='upper right', frameon=False, fontsize=10.5, handlelength=2.7)
assert len(ax.lines) == 4 and all(line.get_linestyle() == '-' for line in ax.lines)
for suffix in ['png', 'svg']:
    fig.savefig(ROOT / ('MD74_POP_300_600_1000_clean.' + suffix), dpi=300)
plt.close(fig)
