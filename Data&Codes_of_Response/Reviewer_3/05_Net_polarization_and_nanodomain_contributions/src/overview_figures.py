"""Scientific figures for the finite-volume net-polarization analysis."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN = '#287BB5', '#E58A2B', '#39866B'
UNIT = r'$\mu$C cm$^{-2}$'


def save(fig, path):
    if any(path.with_suffix(ext).exists() for ext in ('.png','.svg')):
        raise FileExistsError('Save each update in a new version directory.')
    fig.savefig(path.with_suffix('.png'), dpi=300, bbox_inches='tight')
    fig.savefig(path.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)


def build_figures(out, summary, regions, domains, hierarchy):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'Arial', 'font.size':11, 'axes.titlesize':13,
                         'axes.labelsize':11, 'svg.fonttype':'none'})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), layout='constrained')
    ax = axes[0, 0]
    bars = ax.bar([0,1], [summary['mean_local_magnitude'], summary['P_net_magnitude']],
                  color=[BLUE, ORANGE], width=.55)
    ax.bar_label(bars, fmt='%.2f', padding=5)
    ax.set_xticks([0,1], [r'Mean local magnitude $\langle|P|\rangle$', r'Net magnitude $|\langle P\rangle|$'])
    ax.set_ylim(0, 68)
    ax.set_ylabel('Polarization ('+UNIT+')')
    ax.set_title('(A) Local strength and net polarization', loc='left', fontweight='bold')
    ax.text(.97, .91, f"Net / local = {100*summary['retention']:.1f}%", transform=ax.transAxes, ha='right')
    ax = axes[0,1]
    bars = ax.bar(['x','y','z'], summary['P_net_xyz'], color=[BLUE,GREEN,ORANGE], width=.52)
    ax.bar_label(bars, fmt='%.2f', padding=5)
    ax.axhline(0, color='#5b6570', lw=.8)
    ax.set_ylim(-15,21)
    ax.set_xlabel('Input Cartesian coordinate axis')
    ax.set_ylabel('Mean polarization component ('+UNIT+')')
    ax.set_title('(B) Net polarization vector', loc='left', fontweight='bold')
    ax = axes[1,0]
    values=[r['signed_net_contribution'] for r in regions]+[summary['P_net_magnitude']]
    bars=ax.bar(range(3), values, color=[BLUE,ORANGE,GREEN], width=.57)
    ax.bar_label(bars, fmt='%.2f', padding=5)
    ax.set_xticks(range(3), ['Nanodomains','Diffuse interfaces','Total'])
    ax.set_ylim(0,24)
    ax.set_ylabel('Contribution along net direction ('+UNIT+')')
    ax.set_title('(C) Volume-weighted regional contributions', loc='left', fontweight='bold')
    ax.text(.96,.94,f"{values[0]:.2f} + {values[1]:.2f} = {values[2]:.2f}",transform=ax.transAxes,ha='right',va='top',fontsize=11)
    ax = axes[1,1]
    values=[hierarchy['local_scalar_mean'],hierarchy['sum_domain_resultant_magnitudes_per_cell'],hierarchy['combined_domain_net_magnitude']]
    bars=ax.bar(range(3), values,color=[BLUE,GREEN,ORANGE],width=.57)
    ax.bar_label(bars,fmt='%.2f',padding=5)
    ax.set_xticks(range(3),['Sum of local\nmagnitudes','Sum of domain\nresultant magnitudes','Magnitude of the\ncombined resultant'])
    ax.set_ylim(0,69)
    ax.set_ylabel('Normalized magnitude ('+UNIT+')')
    ax.set_title('(D) Cancellation within and between domains',loc='left',fontweight='bold')
    ax.text(.97,.93,'Nanodomain subset only',transform=ax.transAxes,ha='right',fontsize=10,color='#60666d')
    ax.text(.97,.84,f"Within: {hierarchy['within_retention']:.3f}; between: {hierarchy['between_retention']:.3f}",transform=ax.transAxes,ha='right',fontsize=10,color='#60666d')
    for ax in axes.ravel():
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.13)
        ax.set_axisbelow(True)
    save(fig,out/'net_polarization_overview')
    fig,ax=plt.subplots(figsize=(13,4.6),layout='constrained')
    ids=np.array([d['domain_id'] for d in domains]);vals=np.array([d['signed_net_contribution'] for d in domains])
    ax.bar(ids,vals,color=np.where(vals>=0,BLUE,ORANGE),width=.8)
    ax.axhline(0,color='#515c66',lw=.8)
    ax.set(xlabel='Nanodomain ID',ylabel='Contribution along net direction ('+UNIT+')',xlim=(0,len(domains)+1),xticks=[1,10,20,30,40,50,60])
    ax.set_ylim(min(vals)-.15,max(vals)*1.3)
    ax.set_title('Signed contributions of individual nanodomains',loc='left',fontweight='bold')
    ax.text(.98,.94,f"{hierarchy['negative_contribution_domains']} of {len(domains)} domains oppose the net direction",transform=ax.transAxes,ha='right',va='top')
    ax.spines[['top','right']].set_visible(False)
    save(fig,out/'individual_domain_contributions')
