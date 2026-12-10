"""Figure 1 b-e: report data plus descriptive statistics. No data refitting."""
from pathlib import Path
import os
os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1] / "output"
FIG = TAB = ROOT
COL = {"MD": "#333333", "EXP": "#AA3377"}
ACCENT = "#28769A"
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 11, "axes.labelsize": 12,
    "axes.titlesize": 12, "axes.linewidth": 1.05,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 4, "ytick.major.size": 4,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})
data = {metric: {} for metric in ("normalized_magnitude", "nn", "sizes")}
for sample in COL:
    with np.load(ROOT / f"analysis_{sample}.npz") as array:
        data["normalized_magnitude"][sample] = array["mag"] / array["rms"]
        data["nn"][sample] = array["nn"]
        data["sizes"][sample] = array["sizes"]
d = pd.read_csv(ROOT / "panel_d_connected_axis_correlation.csv")
stats = {}
for metric, arrays in data.items():
    s = {}
    for k, x in arrays.items():
        q = np.quantile(x, [.25, .5, .75])
        s[k] = dict(n=int(len(x)), q25=float(q[0]), median=float(q[1]), q75=float(q[2]))
    ks = ks_2samp(arrays["MD"], arrays["EXP"])
    x = float(ks.statistic_location)
    f = {k: float(np.searchsorted(np.sort(v), x, side="right") / len(v)) for k, v in arrays.items()}
    s.update(KS_distance=float(ks.statistic), KS_location=x, CDF_at_KS=f)
    stats[metric] = s
dm = d[d["sample"] == "MD"].sort_values("r_lattice_steps")
de = d[d["sample"] == "EXP"].sort_values("r_lattice_steps")
assert np.array_equal(dm["r_lattice_steps"], np.arange(1, 13))
assert np.array_equal(dm["r_lattice_steps"], de["r_lattice_steps"])
r = dm["r_lattice_steps"].to_numpy()
ym = dm["connected_direction_correlation"].to_numpy()
ye = de["connected_direction_correlation"].to_numpy()
rmse = float(np.sqrt(np.mean((ym - ye)**2)))
stats["correlation"] = dict(r=list(map(int, r)), RMSE=rmse,
    definition="(mean_pairs(u_i dot u_j)-|mean_sites(u)|^2)/(1-|mean_sites(u)|^2)",
    distinction="Occupied pairs along the three lattice axes; not radial F(r).")
pd.DataFrame([
    dict(metric=m, sample=k, **s[k], KS_distance=s["KS_distance"])
    for m,s in stats.items() if m != "correlation" for k in COL
]).to_csv(TAB / "quantiles_and_KS.csv", index=False)
pd.DataFrame(dict(r_lattice_steps=r, MD=ym, EXP=ye, MD_minus_EXP=ym-ye,
                  squared_difference=(ym-ye)**2)).to_csv(TAB / "correlation_difference.csv", index=False)

fig, axs = plt.subplots(2, 2, figsize=(11.6, 8.8))
fig.subplots_adjust(left=.085, right=.978, bottom=.10, top=.90, wspace=.26, hspace=.40)
fig.legend(handles=[Line2D([], [], color=COL[k], lw=2.6, label=label)
    for k,label in (("MD","MD, 0 kV cm$^{-1}$ (74 domains)"),("EXP","Experiment (60 domains)"))],
    loc="upper center", bbox_to_anchor=(.53,.978), ncol=2, columnspacing=3, fontsize=12)
letters = ["b", "c", "d", "e"]
titles = ["Normalized magnitude", "Face-neighbor angle", "Connected axis correlation", "Domain size"]
for ax, letter, title in zip(axs.flat, letters, titles):
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title(title, loc="left", pad=12)
    ax.text(-.13,1.06,letter,transform=ax.transAxes,fontweight="bold",fontsize=19,va="bottom")
    ax.tick_params(labelsize=10.5)

def ecdf(ax, metric):
    arrays = data[metric]
    for k,x in arrays.items():
        xs = np.sort(x)
        ax.step(np.r_[0,xs,10000], np.r_[0,np.arange(1,len(xs)+1)/len(xs),1],
                where="post", color=COL[k], lw=2.1, label=k, rasterized=False)
    s = stats[metric]
    xp = s["KS_location"]
    ff = list(s["CDF_at_KS"].values())
    ax.plot([xp,xp],ff,color=ACCENT,lw=2.2,zorder=5)
    ax.plot([xp,xp],ff,"_",color=ACCENT,ms=8,mew=1.7,zorder=6)
    ax.text(.97,.84,f"KS distance = {s['KS_distance']:.4f}",
            transform=ax.transAxes, ha="right", color=ACCENT, fontsize=11.5,
            bbox=dict(fc="white",ec="none",alpha=.93,pad=2))
    ax.set_ylim(0,1.04)
    ax.set_yticks([0,.25,.5,.75,1],["0","0.25","0.50","0.75","1.00"])
    ax.set_ylabel("Cumulative fraction")

def quantile_inset(ax, metric, xlim, ticks):
    # Dedicated white inset preserves full ECDF; point = median, line = IQR.
    bounds = [.58,.16,.39,.42] if metric == 'sizes' else [.40,.16,.56,.44]
    ia = ax.inset_axes(bounds)
    ia.set_facecolor("white")
    ia.set_xlim(*xlim);ia.set_ylim(-.40,1.83)
    ia.spines[["top","right","left"]].set_visible(False)
    ia.spines["bottom"].set_color("#AAAAAA");ia.spines["bottom"].set_linewidth(.7)
    ia.set_yticks([1,0],["MD","EXP"]);ia.tick_params(axis="y",length=0,labelsize=10,pad=8)
    ia.set_xticks(ticks);ia.tick_params(axis="x",labelsize=9,length=3,color="#AAAAAA")
    ia.set_title("Median [Q25, Q75]",fontsize=10.7,loc="left",pad=4)
    if metric == "normalized_magnitude":
        fmt = lambda v:f"{v:.3f}"
    elif metric == "nn":
        fmt = lambda v:f"{v:.2f}"+r"$^\circ$"
    else:
        fmt = lambda v:f"{v:g}"
    for k,y in (("MD",1),("EXP",0)):
        q = stats[metric][k]
        ia.hlines(y,q["q25"],q["q75"],color=COL[k],lw=3)
        ia.plot([q["q25"],q["q75"]],[y,y],"|",color=COL[k],ms=10,mew=1.3)
        ia.plot(q["median"],y,"o",color=COL[k],ms=6)
        ia.text(.98,(y+.40+.40)/2.23,
                f"{fmt(q['median'])}  [{fmt(q['q25'])}, {fmt(q['q75'])}]",
                color=COL[k],ha="right",transform=ia.transAxes,fontsize=10.2)
    if metric=="sizes":
        ia.set_xlabel("Sites per domain (linear scale)",fontsize=9,labelpad=3)

ax=axs[0,0]
ecdf(ax,"normalized_magnitude")
ax.set_xlim(0,3);ax.set_xticks([0,1,2,3])
ax.set_xlabel(r"Magnitude / RMS magnitude")
ax.text(.03,.96,"36,979 sites per sample",transform=ax.transAxes,va="top",fontsize=9.5,color="#666666")
quantile_inset(ax,"normalized_magnitude",(0,1.4),[0,.5,1])

ax=axs[0,1]
ecdf(ax,"nn")
ax.set_xlim(0,180);ax.set_xticks([0,45,90,135,180])
ax.set_xlabel("Face-neighbor angle (degree)")
ax.text(.03,.96,"106,559 bonds per sample",transform=ax.transAxes,va="top",fontsize=9.5,color="#666666")
quantile_inset(ax,"nn",(0,36),[0,10,20,30])

ax=axs[1,0]
ax.fill_between(r,ym,ye,color=ACCENT,alpha=.15,zorder=1)
for k,y,marker in (("MD",ym,"o"),("EXP",ye,"s")):
    ax.plot(r,y,color=COL[k],marker=marker,ms=4.8,lw=2.1,zorder=3)
ax.set_xlim(1,12);ax.set_ylim(0,1.00)
ax.set_xticks([1,3,6,9,12]);ax.set_yticks([0,.25,.5,.75,1],["0","0.25","0.50","0.75","1.00"])
ax.set_xlabel("Separation (lattice steps)")
ax.set_ylabel(r"Connected $C_u(r)$")
ax.text(.97,.91,f"RMSE = {rmse:.5f}",transform=ax.transAxes,ha="right",color=ACCENT,fontsize=13,fontweight="bold")
ax.text(.97,.81,r"$r = 1$-$12$; equal weight per step",transform=ax.transAxes,ha="right",fontsize=10)
ax.text(.97,.70,"Shading: difference between curves",transform=ax.transAxes,ha="right",fontsize=10,color="#555555")
ax.text(.97,.59,r"Axis $C_u(r)$, not radial $F(r)$",transform=ax.transAxes,ha="right",fontsize=10,color="#555555")

ax=axs[1,1]
ecdf(ax,"sizes")
ax.set_xscale("log");ax.set_xlim(40,6500)
ax.set_xticks([50,100,500,1000,5000]);ax.get_xaxis().set_major_formatter(ScalarFormatter());ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Sites per domain (log scale)")
ax.text(.03,.96,"74 MD / 60 experimental domains",transform=ax.transAxes,va="top",fontsize=9.5,color="#666666")
quantile_inset(ax,"sizes",(0,950),[0,400,800])

fig.text(.085,.030,"Point: median   |   Bar: Q25-Q75   |   Blue CDF segment: maximum gap (KS distance)",fontsize=10,color="#444444")
fig.text(.085,.010,"Descriptive comparisons only; no independent-sample p-values are assigned to spatially correlated sites or bonds.",fontsize=9.3,color="#555555")
for ext in ("png","svg"):
    fig.savefig(FIG/f"Figure1_b_c_d_e_with_statistics.{ext}",dpi=600)
plt.close(fig)
