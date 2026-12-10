"""Analyze all 71 shiftcell sequences; run beside the source MAT file."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from scipy.io import loadmat, savemat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / '0713C_Regied_shiftData.mat'
OUT = ROOT / 'output'
C1, C2 = '#D17A26', '#347DA7'

def analyze_group(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError(f'Invalid shift group: {p.shape}')
    t = np.arange(len(p), dtype=float)
    design = np.column_stack([np.ones(len(p)), t])
    coeff = np.linalg.lstsq(design, p, rcond=None)[0]
    fitted = design @ coeff
    residual = p - fitted
    centered = p - p.mean(axis=0)
    sst = np.sum(centered**2, axis=0)
    sse = np.sum(residual**2, axis=0)
    tol = np.finfo(float).eps * max(1., float(np.sum(p*p))) * 100
    r2axes = np.array([1-sse[k]/sst[k] if sst[k] > tol else np.nan for k in range(2)])
    r2 = 1-sse.sum()/sst.sum() if sst.sum() > tol else np.nan
    _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    geom = singular[0]**2 / np.sum(singular**2) if sst.sum() > tol else np.nan
    perpendicular = centered - np.outer(centered @ vh[0], vh[0])
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    net = float(np.linalg.norm(p[-1]-p[0]))
    m = dict(n_samples=len(p), r2_temporal_2d=r2,
             r2_component_1=r2axes[0], r2_component_2=r2axes[1],
             rmse_vector=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
             rmse_component_1=float(np.sqrt(np.mean(residual[:,0]**2))),
             rmse_component_2=float(np.sqrt(np.mean(residual[:,1]**2))),
             max_vector_residual=float(np.max(np.linalg.norm(residual, axis=1))),
             intercept_1=coeff[0,0], intercept_2=coeff[0,1],
             slope_1=coeff[1,0], slope_2=coeff[1,1],
             fitted_speed=float(np.linalg.norm(coeff[1])),
             geometric_pca_fraction=geom,
             perpendicular_rmse=float(np.sqrt(np.mean(np.sum(perpendicular**2, axis=1)))),
             net_displacement=net, path_length=float(steps.sum()),
             straightness=net/steps.sum() if steps.sum()>0 else np.nan)
    return m, fitted, residual, coeff, vh[0]

def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def style(ax):
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)

def main():
    (OUT/'groups').mkdir(parents=True, exist_ok=True)
    cells = loadmat(SOURCE)['shiftcell'].ravel(order='F')
    assert len(cells) == 71, len(cells)
    assert all(np.asarray(p).shape == (5,2) for p in cells)
    rows, details, results = [], [], []
    fitcell = np.empty((71,1), object); residualcell = np.empty((71,1), object)
    plt.rcParams.update({'font.size':10, 'axes.titlesize':11, 'savefig.dpi':160})
    with PdfPages(OUT/'all_71_groups.pdf') as pdf:
        for idx, p in enumerate(cells, 1):
            m, fitted, residual, coeff, principal = analyze_group(p)
            rows.append(dict(group=idx, **m)); results.append((p,m,fitted,residual))
            fitcell[idx-1,0] = fitted; residualcell[idx-1,0] = residual
            for k in range(len(p)):
                details.append(dict(group=idx, sample=k, shift_1=p[k,0], shift_2=p[k,1],
                                    fit_1=fitted[k,0], fit_2=fitted[k,1],
                                    residual_1=residual[k,0], residual_2=residual[k,1],
                                    residual_norm=np.linalg.norm(residual[k])))
            fig, axs = plt.subplots(2,2,figsize=(11,8), layout='constrained')
            t = np.arange(len(p)); tf = np.linspace(0,len(p)-1,100)
            for c, color in enumerate([C1,C2]):
                ax=axs[0,c]
                ax.plot(t,p[:,c],'o-',color=color,label='Measured',lw=1.1)
                ax.plot(tf,coeff[0,c]+tf*coeff[1,c],'--',color='#323840',label='Linear fit',lw=1.6)
                ax.set(xlabel='Sample index (equal spacing)', ylabel=f"Shift {'xy'[c]} (pixel)",
                       title=f'{chr(120+c)}: $R^2$ = {m[f"r2_component_{c+1}"]:.4f}')
                ax.set_xticks(t); ax.legend(fontsize=9); style(ax)
            ax=axs[1,0]
            ax.plot(p[:,0],p[:,1],'o-',color=C2,label='Measured trajectory')
            ax.plot(fitted[:,0],fitted[:,1],'s--',color=C1,label='Time-linear fit',ms=4)
            ctr=p.mean(axis=0); pr=(p-ctr)@principal
            line=ctr+np.outer([pr.min(),pr.max()],principal)
            ax.plot(line[:,0],line[:,1],':',color='#555555',label='Geometric line (PCA)')
            for k in range(len(p)):
                ax.annotate(str(k),p[k],xytext=(5,4),textcoords='offset points',fontsize=9)
                ax.plot([p[k,0],fitted[k,0]],[p[k,1],fitted[k,1]],color='#999999',alpha=.5,lw=.8)
            ax.set(xlabel='Shift x (pixel)',ylabel='Shift y (pixel)',
                   title=f'PCA fraction = {m["geometric_pca_fraction"]:.4f}')
            ax.set_aspect('equal',adjustable='datalim'); ax.legend(fontsize=8); style(ax)
            ax=axs[1,1]
            ax.axhline(0,color='#777777',lw=.8)
            ax.plot(t,residual[:,0],'o-',color=C1,label='x')
            ax.plot(t,residual[:,1],'o-',color=C2,label='y')
            ax.set(xlabel='Sample index',ylabel='Residual (pixel)',
                   title=f'Vector RMSE = {m["rmse_vector"]:.3f}; max = {m["max_vector_residual"]:.3f}')
            ax.set_xticks(t); ax.legend(fontsize=9); style(ax)
            fig.suptitle(f'Group {idx:02d} | Temporal 2D $R^2$ = {m["r2_temporal_2d"]:.4f}',fontsize=15)
            fig.savefig(OUT/'groups'/f'group_{idx:03d}.png'); pdf.savefig(fig); plt.close(fig)
    write_csv(OUT/'linearity_metrics.csv',rows)
    write_csv(OUT/'fitted_samples.csv',details)
    fields=list(rows[0]); values=np.array([[r[f] for f in fields] for r in rows],float)
    savemat(OUT/'linearity_results.mat',dict(metric_names=np.array(fields,dtype=object),
            metrics=values, fittedcell=fitcell, residualcell=residualcell,
            displacement_unit='pixel', component_labels=np.array(['x','y'],dtype=object),
            slope_unit='pixel/sample interval', sample_index=np.arange(5).reshape(-1,1), shiftcell=loadmat(SOURCE)['shiftcell']))
    r2=np.array([r['r2_temporal_2d'] for r in rows]); rmse=np.array([r['rmse_vector'] for r in rows])
    geom=np.array([r['geometric_pca_fraction'] for r in rows]); order=np.argsort(r2)
    fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    ax=axs[0,0]; ax.hist(r2,bins=np.linspace(0,1,21),color=C2,edgecolor='white')
    ax.axvline(np.median(r2),color=C1,label=f'Median = {np.median(r2):.4f}')
    ax.set(xlabel='Temporal 2D $R^2$',ylabel='Number of groups',xlim=(0,1),title='Linearity across 71 groups'); ax.legend()
    ax=axs[0,1]; ax.bar(np.arange(71),r2[order],color=C2,width=.8)
    ax.set_xticks(np.arange(71)); ax.set_xticklabels(order+1,rotation=90,fontsize=6)
    ax.set(xlabel='Group (sorted by temporal $R^2$)',ylabel='Temporal 2D $R^2$',ylim=(0,1.03),title='All groups ranked')
    ax=axs[1,0]; ax.bar(np.arange(1,72),rmse,color=C1)
    ax.set(xlabel='Group',ylabel='Vector RMSE (pixel)',title='Absolute deviation from constant-velocity drift')
    ax=axs[1,1]; ax.scatter(geom,r2,c=rmse,cmap='viridis',s=42,edgecolors='white',linewidths=.4)
    cb=fig.colorbar(ax.collections[0],ax=ax); cb.set_label('Vector RMSE (pixel)')
    for i in order[:5]: ax.annotate(str(i+1),(geom[i],r2[i]),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Geometric PCA fraction',ylabel='Temporal 2D $R^2$',title='Straight trajectory vs. constant-velocity drift')
    for ax in axs.ravel(): style(ax)
    fig.suptitle('71 shift sequences: linear drift assessment',fontsize=17)
    fig.savefig(OUT/'linearity_summary.png'); fig.savefig(OUT/'linearity_summary.pdf'); plt.close(fig)
    for page, start in enumerate(range(0,71,20),1):
        fig,axs=plt.subplots(5,4,figsize=(13,15),layout='constrained')
        for ax,i in zip(axs.ravel(),range(start,start+20)):
            if i>=71: ax.axis('off'); continue
            p,m,fitted,_=results[i]
            ax.plot(p[:,0],p[:,1],'o-',color=C2,ms=3,lw=1)
            ax.plot(fitted[:,0],fitted[:,1],'--',color=C1,lw=1)
            ax.scatter(*p[0],s=45,facecolors='none',edgecolors='black',zorder=4)
            ax.set_title(f'{i+1:02d} | R2={m["r2_temporal_2d"]:.3f}',fontsize=10)
            ax.set_aspect('equal',adjustable='datalim'); style(ax)
        fig.suptitle(f'Trajectories {start+1}–{min(start+20,71)} | blue: data, orange: time-linear fit',fontsize=14)
        fig.supxlabel('Shift x (pixel)'); fig.supylabel('Shift y (pixel)')
        fig.savefig(OUT/f'trajectory_overview_{page}.png'); plt.close(fig)
    summary=dict(displacement_unit='pixel', component_labels=['x','y'], slope_unit='pixel/sample interval', n_groups=71,n_samples_per_group=5,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        temporal_r2_median=float(np.median(r2)),temporal_r2_mean=float(np.mean(r2)),
        temporal_r2_min=float(r2.min()),temporal_r2_max=float(r2.max()),
        n_r2_ge_095=int(sum(r2>=.95)),n_r2_ge_099=int(sum(r2>=.99)),
        vector_rmse_median=float(np.median(rmse)),vector_rmse_max=float(max(rmse)),
        geometric_pca_median=float(np.median(geom)),lowest_r2_groups=[rows[i] for i in order[:10]],
        highest_rmse_groups=[rows[i] for i in np.argsort(rmse)[-10:][::-1]])
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    cards=''.join(f'<a href="groups/group_{r["group"]:03d}.png"><img loading="lazy" src="groups/group_{r["group"]:03d}.png"><b>组 {r["group"]:02d}</b> · R²={r["r2_temporal_2d"]:.4f} · RMSE={r["rmse_vector"]:.3f}</a>' for r in rows)
    html=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>71组漂移线性程度分析</title>
<style>body{{font-family:system-ui;max-width:1500px;margin:32px auto;padding:0 24px;background:#f6f8fa;color:#263342}}img{{width:100%}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}a{{color:inherit;text-decoration:none;background:white;padding:12px;border-radius:8px}}p{{line-height:1.8}}</style>
<h1>71组 shiftdata：线性程度分析</h1><p>每组5个二维位移；以0–4表示等间隔采样序号，线性拟合保留截距。位移单位为 pixel，列1为 x，列2为 y。两个分量分别拟合；二维R²衡量恒速漂移，PCA比例衡量轨迹直线性。</p>
<p>二维R²中位数：{np.median(r2):.4f}；R²≥0.95：{sum(r2>=.95)}/71；R²≥0.99：{sum(r2>=.99)}/71。阈值仅用于描述，不代表已验证的校正合格标准。</p>
<img src="linearity_summary.png"><p><a href="all_71_groups.pdf">全部逐组图（PDF）</a> · <a href="linearity_metrics.csv">指标表</a> · <a href="../README.md">方法说明</a></p><h2>逐组检查（点击放大）</h2><div class="grid">{cards}</div></html>'''
    (OUT/'index.html').write_text(html,encoding='utf-8')
    report=f'''# 71组 shiftdata 线性程度分析

输入：`0713C_Regied_shiftData.mat`，`shiftcell` 为71×1 cell，每组5×2，全部为有限数值。输入文件不修改。

## 结果

- 二维时间线性 R²：中位数 {np.median(r2):.6f}，平均 {np.mean(r2):.6f}，范围 {min(r2):.6f}–{max(r2):.6f}。
- R²≥0.95：{sum(r2>=.95)}/71；R²≥0.99：{sum(r2>=.99)}/71。这些是描述性计数，未据此将数据判定为合格或不合格。
- 向量残差 RMSE 中位数 {np.median(rmse):.6f}，最大 {max(rmse):.6f}（pixel）。
- 二维时间 R² 最低的5组：{', '.join(str(i+1) for i in order[:5])}。

## 方法与解释

1. 没有采样时间元数据，按等间隔采样 t=0,1,2,3,4；用户已确认列1为 x、列2为 y，位移单位为 pixel。没有时间间隔标定，因此不换算为 pixel/s。结果表中 component_1 或后缀 _1 对应 x，component_2 或后缀 _2 对应 y；位移、截距和残差单位为 pixel，斜率及拟合速度单位为 pixel/采样间隔，R²、PCA比例和straightness无量纲。
2. 分别最小二乘拟合 p(t)=a+b*t，保留截距，不强制过原点，不对第一帧归零。每方向每组5点拟合2参数。
3. 主指标二维 R²=1−sum(||p−p_fit||²)/sum(||p−mean(p)||²)，相当于两个分量R²按各自总变差加权。接近1表示在这些采样时刻更符合恒定方向、恒定速度的漂移。
4. 同时输出各分量R²及RMSE。近乎不变的分量R²不稳定，因此近零总变差设为NaN；二维R²可能被变化较大的方向主导，需结合分量图与绝对残差判断。
5. 向量RMSE=sqrt(mean(||p−p_fit||²))，不是残差自由度校正后的噪声估计；最大向量残差衡量最偏离拟合的采样点。斜率单位为pixel/采样间隔。
6. 用中心化轨迹的PCA/TLS最佳直线作几何对照：主成分方差占比=lambda1/(lambda1+lambda2)，越接近1越直；垂线RMSE描述横向偏离。该比例在二维介于0.5和1，不能直接当作时间线性R²。直线轨迹也可能存在加速、减速或往返。
7. straightness=起终点距离/相邻点路径总长；可能因往返变小。所有原始点保留，不删异常点。
8. 每组只有5点；结果检验采样点是否支持线性近似，不能证明帧内漂移恒速，也不使用任意R²阈值替代实际可接受的校正误差。

## 文件与复现

- `output/index.html`：总览和71组图入口；`output/linearity_summary.png/.pdf`：汇总图。
- `output/groups/group_XXX.png`：每组四面板图，含两个分量时间拟合、二维轨迹与残差。
- `output/all_71_groups.pdf`：71页逐组图；`trajectory_overview_1–4.png`：轨迹缩略总览（各图尺度独立）。
- `output/linearity_metrics.csv`：逐组指标；`fitted_samples.csv`：355个采样点的原值、拟合和残差。
- `output/linearity_results.mat`：保留输入cell，另存拟合cell、残差cell及带列名的指标矩阵。
- Python：运行 `analyze_shift_linearity.py` 重算指标与全部图，需要numpy、scipy、matplotlib。
- MATLAB：运行 `Main_shift_linearity.m`，共享子函数在 `src`；独立重算数值并与Python输出交叉核验。
'''
    (ROOT/'README.md').write_text(report,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
