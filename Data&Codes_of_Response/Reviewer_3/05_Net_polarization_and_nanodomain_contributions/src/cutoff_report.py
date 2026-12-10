"""Data-driven full report: no numerical annotations copied from the old labels."""
import html
import numpy as np
import matplotlib.pyplot as plt
from .overview_figures import save,UNIT,BLUE,ORANGE,GREEN


def plot_local_magnitude_distributions(p,labels,out):
    magnitude=np.linalg.norm(p,axis=1)
    edges=np.arange(0,np.ceil(magnitude.max()/5)*5+1,5)
    fig,axes=plt.subplots(2,1,figsize=(9,7.8),sharex=True,layout='constrained')
    stats={};tables=[]
    for ax,name,title,mask,color in zip(axes,['nanodomain','diffuse_interface'],['Nanodomain unit cells','Diffuse-interface unit cells'],[labels>0,labels==0],[BLUE,ORANGE]):
        values=magnitude[mask];counts,_=np.histogram(values,edges)
        ax.hist(values,bins=edges,color=color,alpha=.76,edgecolor='#354651',linewidth=.7)
        ax.axvline(values.mean(),color='#353D45',ls=(0,(5,3)),lw=1.8,
                   label=f'Mean: {values.mean():.2f} '+UNIT)
        ax.set_title(f'{title} (N = {len(values):,})',loc='left',fontweight='bold',fontsize=13)
        ax.set_ylabel('Number of unit cells');ax.legend(frameon=False,loc='upper right',fontsize=11)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
        ax.set_xlim(edges[0],edges[-1]);ax.set_ylim(0,counts.max()*1.15)
        stats[name]=dict(N=len(values),mean=float(values.mean()),median=float(np.median(values)),
                        min=float(values.min()),max=float(values.max()),counts=counts.tolist())
        assert counts.sum()==len(values)
    axes[1].set_xlabel('Local polarization magnitude ('+UNIT+')')
    save(fig,out/'nanodomain_interface_local_magnitude_histograms')
    for k in range(len(edges)-1):
        a=stats['nanodomain']['counts'][k];b=stats['diffuse_interface']['counts'][k]
        tables.append(dict(bin_low=float(edges[k]),bin_high=float(edges[k+1]),nanodomain_count=a,interface_count=b,
                          nanodomain_fraction=a/stats['nanodomain']['N'],interface_fraction=b/stats['diffuse_interface']['N']))
    stats.update(bin_width=5,bin_edges=edges.tolist(),statistic='Per-cell local vector magnitude; not domain mean-vector magnitude.',all_values_included=True)
    return stats,tables


def plot_surface_sensitivity(rows,out):
    fig,axes=plt.subplots(1,2,figsize=(11.7,4.4),layout='constrained')
    for region,label,color in [('all','Whole volume',GREEN),('nanodomain','Nanodomains',BLUE),('diffuse_interface','Diffuse interfaces',ORANGE)]:
        data=[r for r in rows if r['region']==region]
        axes[0].plot([r['eroded_layers'] for r in data],[r['P_net_magnitude'] for r in data],'-o',color=color,label=label,lw=1.8,ms=5)
        axes[1].plot([r['eroded_layers'] for r in data],[100*r['retention'] for r in data],'-o',color=color,label=label,lw=1.8,ms=5)
    for ax in axes:
        ax.set_xlabel('Removed material-surface layers');ax.set_xticks([0,1,2])
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)
    axes[0].set_ylabel('Net polarization magnitude ('+UNIT+')')
    axes[1].set_ylabel('Net / mean local magnitude (%)')
    axes[0].set_title('Surface sensitivity of net polarization',loc='left',fontweight='bold')
    axes[1].set_title('Surface sensitivity of retention',loc='left',fontweight='bold')
    axes[0].legend(frameon=False,fontsize=10)
    save(fig,out/'surface_sensitivity')


def write_report(out,s,domains,provenance):
    g=s['global_result'];h=s['domain_cancellation'];d,i=s['regions'];change=s['segmentation_changes'];plot=s['domain_plots']
    od,oi=s['baseline']['regions'];oh=s['baseline']['domain_cancellation']
    n=g['N'];nd=h['n_domains'];p=g['P_net_xyz'];surface=s['surface_membership']['diffuse_interface']
    region_rows=''.join(f'<tr><td>{name}</td><td>{r["N"]:,}</td><td>{100*r["fraction"]:.2f}%</td><td>{r["mean_local_magnitude"]:.2f}</td><td>{r["mean_vector_magnitude"]:.2f}</td><td>{r["signed_net_contribution"]:.2f}</td><td>{100*r["fraction_of_net"]:.2f}%</td></tr>' for name,r in [('Nanodomain',d),('Diffuse interface',i)])
    erows=''.join(f'<tr><td>{r["eroded_layers"]}</td><td>{r["region"]}</td><td>{r["N"]:,}</td><td>{r["P_net_magnitude"]:.2f}</td><td>{r["mean_local_magnitude"]:.2f}</td><td>{100*r["retention"]:.2f}%</td></tr>' for r in s['surface_sensitivity'])
    comparisons=[('畴内格点数',f'{od["N"]:,}',f'{d["N"]:,}'),('界面格点数',f'{oi["N"]:,}',f'{i["N"]:,}'),
        ('畴内体积分数',f'{100*od["fraction"]:.2f}%',f'{100*d["fraction"]:.2f}%'),
        ('畴内沿总方向贡献',f'{od["signed_net_contribution"]:.2f}',f'{d["signed_net_contribution"]:.2f}'),
        ('界面沿总方向贡献',f'{oi["signed_net_contribution"]:.2f}',f'{i["signed_net_contribution"]:.2f}'),
        ('畴内方向保留比',f'{100*oh["within_retention"]:.2f}%',f'{100*h["within_retention"]:.2f}%'),
        ('畴间方向保留比',f'{100*oh["between_retention"]:.2f}%',f'{100*h["between_retention"]:.2f}%'),
        ('沿总方向负贡献的畴数',str(oh['negative_contribution_domains']),str(h['negative_contribution_domains']))]
    comparison_rows=''.join(f'<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>' for a,b,c in comparisons)
    response=f'''We thank the reviewer for this important question. Net polarization is the volume-weighted vector average of the local polarizations. For the {n:,} reconstructed unit cells, the mean local polarization magnitude is {g['mean_local_magnitude']:.2f} μC cm⁻², whereas the magnitude of their vector average is {g['P_net_magnitude']:.2f} μC cm⁻². The net-to-local ratio is {g['retention']:.3f}, indicating substantial, but incomplete, orientational cancellation.

Using the supplied cutoff domain segmentation, {nd} nanodomains and the remaining diffuse-interface sites occupy {100*d['fraction']:.1f}% and {100*i['fraction']:.1f}% of the reconstructed volume, respectively. Their volume-weighted contributions projected onto the total net-polarization direction are {d['signed_net_contribution']:.2f} and {i['signed_net_contribution']:.2f} μC cm⁻². The diffuse interfaces retain a mean local polarization magnitude of {i['mean_local_magnitude']:.2f} μC cm⁻² and therefore also contribute to the net polarization. Both variation within individual domains and differences between domain orientations reduce the net vector sum.

These results describe a finite reconstructed volume of an unpoled specimen and do not establish the macroscopic remanent polarization of the entire crystal. Nanodomains support strong local polarization while partially compensating one another. Changes in their orientations and relative populations under an applied field could reduce this compensation. The present static reconstruction does not directly determine switching barriers or establish the causal contribution of diffuse interfaces to switching dynamics.
'''
    (out/'Response_EN.md').write_text(response,encoding='utf-8')
    captions={
      'overview':f'''Net polarization and cancellation using cutoff_Dcell. (A) Mean local magnitude and magnitude of the vector average over all {n:,} occupied sites. (B) Cartesian components of the global vector average. (C) Volume-weighted regional contributions along the global net-polarization direction; the two contributions add to the global net magnitude. (D) Within- and between-domain cancellation, restricted to {d['N']:,} sites assigned to {nd} domains. The bars represent algebraic summaries of the same static field, not successive field-driven states. Equal cell volumes are assumed.''',
      'domains':f'''Signed contributions of {nd} individual domains along the global net-polarization direction. Each domain resultant is divided by the number of occupied sites in the full volume. {h['negative_contribution_domains']} domains have negative contributions. The diffuse-interface contribution is not included in these individual-domain bars.''',
      'histogram':f'''Distribution of the magnitudes of individual domain vector averages. Each of {nd} domains contributes one count; bin width is 5 μC cm⁻². Red and green dashed lines indicate the whole-volume net magnitude ({g['P_net_magnitude']:.2f} μC cm⁻²) and mean local magnitude ({g['mean_local_magnitude']:.2f} μC cm⁻²), respectively.''',
      'stereogram':f'''Stereographic projections of domain net-polarization directions. x, y, z correspond to [100], [010], [001]. Upper and lower hemispheres retain polarization polarity. Marker colors encode net-polarization magnitudes; marker areas are proportional to domain unit-cell counts, so radii scale with their square roots. Both hemispheres share the same color and size scales. The fixed-size reference point inside the red dashed circle marks the full-volume net polarization ({g['P_net_magnitude']:.2f} μC cm⁻²); the circle is a visual highlight, not an uncertainty bound. Gray crosses and labels mark low-index crystallographic directions. The grid uses 45° azimuthal intervals and 45°/90° polar circles.''',
      'surface':'''Sensitivity to sequential removal of one or two material-surface layers. At each step, a retained site is classified as surface if it lacks any of its six face neighbors in the current material occupancy. Domain and interface labels remain fixed. These are spatial sensitivity checks, not independent measurements or confidence intervals. Each regional value is averaged over the retained sites in that region.'''}
    captions['local_histograms']=f'''Distributions of individual unit-cell polarization magnitudes in nanodomains (top, {d['N']:,} cells) and diffuse interfaces (bottom, {i['N']:,} cells), classified using cutoff_Dcell. Both panels use identical 5 μC cm⁻² bins and the same horizontal scale; all occupied cells are included. Vertical axes show the counts in each region with separate vertical scales. Dashed lines indicate the respective mean local magnitudes ({d['mean_local_magnitude']:.2f} and {i['mean_local_magnitude']:.2f} μC cm⁻²). These are per-cell magnitudes, not magnitudes of domain vector averages.'''
    (out/'Figure_captions_EN.txt').write_text('\n\n'.join(f'Fig. Rx ({k}). {v}' for k,v in captions.items()),encoding='utf-8')
    def figure(stem,caption):
        return f'<a href="figures/{stem}.png"><img src="figures/{stem}.png" alt="{stem}"></a><p class="caption">{html.escape(caption)}</p><p><a href="figures/{stem}.png">PNG</a> · <a href="figures/{stem}.svg">SVG</a></p>'
    def formula(math,explain):return f'<div class="formula">{math}</div><p class="formula-explanation"><strong>中文解释：</strong>{explain}</p>'
    f1=formula('Pᵢ = 0.3079 × 258 × field_outᵢ = 79.4382 field_outᵢ','field_out 是原始 pixel 尺度的三维位移。0.3079 Å/pixel 和手稿中的 κ=258 μC·cm⁻²·Å⁻¹ 将其换为极化；三个分量同乘这一系数，单位为 μC/cm²。不再除以 3。')
    f2=formula(f'P̄ = (1/N) ΣᵢPᵢ = ({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f}) μC/cm²',f'对全部 {n:,} 个已占据格点的三个极化分量分别求平均，包含畴内和界面格点。在等晶胞体积假设下，按格点平均就是按体积平均。相反方向会在矢量求和时抵消。')
    f3=formula(f'|P̄| = {g["P_net_magnitude"]:.5f} μC/cm²；　⟨|P|⟩ = (1/N) Σᵢ|Pᵢ| = {g["mean_local_magnitude"]:.5f} μC/cm²','前者先平均矢量再求模长，是全体净极化大小；后者先求每个格点的模长再平均，是平均局域极化大小，后者不包含方向抵消。')
    f4=formula(f'η = |P̄| / ⟨|P|⟩ = {g["retention"]:.5f}',f'η 为无量纲净极化保留比。本数据保留同样局域大小全部同向时代数上界的 {100*g["retention"]:.2f}%。这不是同向原子的比例，也不是测得的饱和极化损失。')
    f5=formula('P̄ = f<sub>D</sub>P̄<sub>D</sub> + f<sub>I</sub>P̄<sub>I</sub>','D、I 分别表示 nanodomain 和 diffuse interface；f 是各自格点数占全体格点数的比例。区域平均矢量乘体积分数后相加，可还原全体净极化。区域平均矢量的模长不能直接相加。')
    f6=formula(f'ê = P̄/|P̄|；　c<sub>r</sub> = f<sub>r</sub>P̄<sub>r</sub>·ê；　c<sub>D</sub>+c<sub>I</sub> = {d["signed_net_contribution"]:.5f}+{i["signed_net_contribution"]:.5f} = {g["P_net_magnitude"]:.5f}', 'ê 是总净极化的单位方向。c 是区域体积加权极化在同一方向上的有符号投影，单位为 μC/cm²；正值加强净极化，负值抵消净极化。投影使用同一轴，所以两个区域的贡献可以相加。')
    f7=formula('S<sub>d</sub> = Σ<sub>i∈d</sub>Pᵢ；　A = |Σ<sub>d</sub>S<sub>d</sub>| ≤ B = Σ<sub>d</sub>|S<sub>d</sub>| ≤ C = Σ<sub>i∈D</sub>|Pᵢ|','S 是一个畴内的矢量和，保留畴大小的权重。C 是局域模长之和；B 先在畴内合成再求各畴模长之和；A 是所有畴继续合成后的模长。C→B→A 依次计入畴内、畴间方向抵消，只是同一静态数据的代数分解。')
    f8=formula(f'r<sub>within</sub>=B/C={h["within_retention"]:.5f}；　r<sub>between</sub>=A/B={h["between_retention"]:.5f}；　r<sub>D</sub>=A/C={h["total_retention"]:.5f}', '第一个比值是畴内合成后保留的比例，第二个是继续进行畴间合成后的保留比例。两者相乘得到畴内格点最终的保留比，不能将两个损失百分比直接相加。此处不包含弥散界面，因此 rD 与全场 η 的统计范围不同。')
    f9=formula('P̄<sub>d</sub> = S<sub>d</sub>/N<sub>d</sub>；　M<sub>d</sub> = |P̄<sub>d</sub>|', '每个畴的净极化先按该畴的晶胞数平均，再求模长。直方图中每个畴计数一次；极射图用平均矢量的方向定位、模长着色，圆点面积与该畴晶胞数成正比。全材料红圈参考点不按 36,979 个晶胞缩放。')
    f10=formula('u = P̄<sub>d</sub>/M<sub>d</sub>；　X=u<sub>x</sub>/(1+|u<sub>z</sub>|)，　Y=u<sub>y</sub>/(1+|u<sub>z</sub>|)', '先求畴净极化的单位方向，再分别从相反极点投影上下半球；x、y 符号保持不变。正反极化不合并，也不做晶体对称折叠。[111] 等参考晶向按实际角度定位，不强制放到 45° 网格上。')
    response_html=''.join('<p>'+html.escape(part)+'</p>' for part in response.strip().split('\n\n'))
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>cutoff_Dcell 净极化完整分析 · {s['figure_version']}</title>
<style>body{{max-width:1220px;margin:28px auto;padding:0 25px;font:16px/1.75 Arial,"Microsoft YaHei",sans-serif;background:#f5f7fa;color:#243341}}section{{background:white;border:1px solid #dce3e9;border-radius:8px;padding:23px;margin:22px 0}}h1{{font-size:27px}}h2{{font-size:22px}}img{{width:100%;height:auto}}a{{color:#12678c}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #e1e7ed}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef3f7}}.formula{{background:#eef4f8;padding:15px;font:19px/1.9 'Cambria Math',Arial;overflow-wrap:anywhere}}.formula-explanation{{margin:8px 0 23px}}.notice{{border-left:4px solid #d69b47;padding:12px 18px;background:#fff8eb}}.caption{{font-size:14px;color:#52616d}}</style>
<h1>cutoff_Dcell 净极化完整分析 · {s['figure_version']}</h1>
<p>本报告使用新分畴标记，另存图片和代码；原 analysis_v1 及其图片版本保持不变。</p>
<section><p class="notice"><strong>主要结果：</strong>全材料净极化 {g['P_net_magnitude']:.2f} μC/cm²，平均局域大小 {g['mean_local_magnitude']:.2f} μC/cm²。cutoff 标记下，畴内和弥散界面分别占 {100*d['fraction']:.2f}%、{100*i['fraction']:.2f}%，沿总净极化方向贡献分别为 {d['signed_net_contribution']:.2f}、{i['signed_net_contribution']:.2f} μC/cm²。</p>{figure('net_polarization_overview',captions['overview'])}</section>
<section><h2>1. 输入及对应关系</h2><p><code>cutoff_Dcell</code> 是 1×{nd} 的 cell 数组，每个单元保存 MATLAB 从 1 开始的格点行序号。所有索引均有效，畴内和畴间均无重复。{d['N']:,} 个格点归为 nanodomain，剩余 {i['N']:,} 个已占据格点按原约定归为 diffuse interface；没有把材料外的空格点算作界面。</p>
<p>新文件与 code_0/09_Analysis/input 内的 cutoff 文件完全相同；原参考脚本直接使用其索引访问 use_polar 和 use_BLI。给定 field_out 与 structureData.use_polar 逐元素相同，基线整数坐标平移后与 use_BLI 完全一致。本分析保留用户确认的 x/[100]、y/[010]、z/[001]，不另加参考绘图脚本中的旋转或反号。</p>
<p>该文件不是旧分畴的简单子集：{change['retained_same_domain']:,} 个格点保持原畴编号，{change['changed_domain']} 个格点更换畴编号，{change['domain_to_interface']:,} 个旧畴内格点转为界面，{change['interface_to_domain']:,} 个旧界面格点进入畴，{change['interface_in_both']:,} 个格点在两版都为界面。这些是标签变化，不代表真实的电场驱动演化。</p>
<table><tr><th>指标</th><th>原 PMN30PT_Domains</th><th>cutoff_Dcell</th></tr>{comparison_rows}</table><p>贡献单位为 μC/cm²。改变标签不改变全体矢量和，因此两个版本的全场净极化及平均局域大小完全一致。</p></section>
<section><h2>2. 全体净极化</h2>{f1}{f2}{f3}{f4}<p>延续 v1 的全部平滑极化数据，不重新平滑或剔除原填补位置。若仅传播手稿 κ=258±9 的共同标定范围，净极化对应变化约 ±{g['P_net_magnitude']*9/258:.2f} μC/cm²；这不是总误差或统计置信区间。</p></section>
<section><h2>3. Nanodomain 与 diffuse interface 的贡献</h2>{f5}{f6}<table><tr><th>区域</th><th>晶胞数</th><th>体积分数</th><th>局域模长均值</th><th>区域净极化模长</th><th>沿总方向贡献</th><th>净极化份额</th></tr>{region_rows}</table>
<p>强度均为 μC/cm²。界面的平均局域极化为 {i['mean_local_magnitude']:.2f}，与畴内的 {d['mean_local_magnitude']:.2f} 接近，表明此分畴规则下的界面保持明显局域极化。沿总方向贡献的份额为代数分解，不是介电、压电响应或切换动力学的因果份额。</p></section>
<section><h2>4. 畴内与畴间方向抵消</h2>{f7}{f8}<p>三项按同一畴内晶胞数 {d['N']:,} 归一化后，C/N、B/N、A/N 依次为 {h['local_scalar_mean']:.2f}、{h['sum_domain_resultant_magnitudes_per_cell']:.2f}、{h['combined_domain_net_magnitude']:.2f} μC/cm²。</p>{figure('individual_domain_contributions',captions['domains'])}</section>
<section><h2>5. 逐畴净极化分布与方向</h2>{f9}{figure('domain_net_polarization_histogram',captions['histogram'])}<p>逐畴净极化大小范围 {plot['min_domain_magnitude']:.2f}–{plot['max_domain_magnitude']:.2f} μC/cm²，畴大小范围 {plot['min_domain_cells']}–{plot['max_domain_cells']} 个晶胞。</p>{f10}{figure('domain_net_polarization_stereographic',captions['stereogram'])}<p>上、下半球分别为 {plot['n_upper']}、{plot['n_lower']} 个畴；100、500、1,000 个晶胞的尺寸图例对两个半球共同适用。材料整体净极化位于下半球，由红色虚线圈标出。</p></section>
<section><h2>6. 畴内与界面各自的晶胞极化模长分布</h2>{figure('nanodomain_interface_local_magnitude_histograms',captions['local_histograms'])}<p>此图对每个晶胞直接计算三维极化模长，再按 cutoff 标签分别计数；没有先在畴内平均。上图包含 {d['N']:,} 个畴内晶胞，下图包含 {i['N']:,} 个界面晶胞。两图分箱宽度均为 5 μC/cm²，横轴范围相同，保留完整尾部；纵轴为各区域的晶胞数量，分别定标。由于两区总晶胞数不同，比较分布形状时不能直接把柱高之比解释为概率之比；导出的表中同时提供各区归一化频率。</p><p><a href="output/local_magnitude_histogram.csv">每个分箱的计数和区域内比例</a></p></section>
<section><h2>7. 材料外表面敏感性</h2>{figure('surface_sensitivity',captions['surface'])}<table><tr><th>剥除层数</th><th>区域</th><th>保留格点数</th><th>净极化模长</th><th>局域模长均值</th><th>保留比</th></tr>{erows}</table>
<p>剥层针对材料外表面，不针对每个畴的边界。每次检查当前占据集合的六个面邻居，缺少任意邻居即剥除；连续执行两次得到两层。cutoff 分类下的界面包含 {surface['surface']:,} 个材料外表面格点和 {surface['interior']:,} 个内部格点，因此界面统计并非纯粹内部畴壁的测量。</p></section>
<section><h2>8. 解释范围与英文回复</h2><p>有限重构区域的非零净极化不能直接等同于宏观整块样品的剩余极化。这里沿用同一静态场，不能由标签变动推断真实切换，也未测量切换势垒或 P–E 回线；未对空间相关的格点使用独立同分布 bootstrap。</p>{response_html}<p><a href="Response_EN.md">英文回复文本</a> · <a href="Figure_captions_EN.txt">全部英文图注</a></p></section>
<section><h2>9. 数据、脚本与核查</h2><p><a href="output/summary.json">完整数值汇总</a> · <a href="output/domain_summary.csv">逐畴数据</a> · <a href="output/region_summary.csv">区域数据</a> · <a href="output/membership_comparison.csv">逐畴标签变化</a> · <a href="output/changed_site_labels.csv">变更格点索引</a> · <a href="output/site_data.mat">极化、标签与坐标 MAT</a> · <a href="output/surface_sensitivity.csv">表面敏感性</a> · <a href="output/provenance.json">输入溯源</a> · <a href="output/validation.json">数值核查</a></p><p><a href="../../../Main_CutoffNetPolarization.py">Python 主脚本</a> · <a href="../../../Main_CutoffNetPolarization.m">MATLAB 独立核算脚本</a> · <a href="code/Main_CutoffNetPolarization.py">本版代码快照</a></p>
<p>方法与数值检查涵盖索引对应、标签唯一性、区域矢量闭合、方向抵消恒等式、极射投影反算、圆点尺寸映射，以及 MATLAB/Python 独立核算（状态见核查记录）。背景参考：<a href="https://doi.org/10.1002/adfm.201700310">Li et al., Adv. Funct. Mater. (2017)</a>；<a href="https://doi.org/10.1038/nature22068">Takenaka et al., Nature (2017)</a>；投影约定见 <a href="https://www.iucr.org/what-we-do/education/pamphlets/stereographic-projection">IUCr stereographic projection</a>。这些参考不替代当前数据的动力学验证。</p></section></html>'''
    # Report is versions/vNNN/index.html; main scripts are two levels above.
    body=body.replace('href="../../../Main_','href="../../Main_')
    (out/'index.html').write_text(body,encoding='utf-8')
