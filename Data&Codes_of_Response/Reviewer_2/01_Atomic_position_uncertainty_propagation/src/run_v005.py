"""Experimental A/B coordinates + user-specified Maxwell localization errors."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, json, hashlib, csv, shutil, time
import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import csr_matrix, load_npz
from scipy.spatial import cKDTree
from scipy.stats import maxwell, kstest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm

ap=argparse.ArgumentParser()
ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'result_1000')
ap.add_argument('--repeats',type=int,default=1000)
args=ap.parse_args(); root=args.project; out=args.output; out.mkdir(parents=True,exist_ok=True)
for n in ['data','figures','validation','code','inputs']: (out/n).mkdir(exist_ok=True)
t=time.time(); SEED=2026103005; REPS=args.repeats; SCALE=.3079/3*100
task=Path(__file__).resolve().parent/'input'
source=task/'model.mat'
cache=task/'baseline.npz'; smoothpath=task/'smoothing_operator.npz'
def dump(path,obj): (out/path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def status(step,**kw):
    x={'step':step,'elapsed_s':round(time.time()-t,1),**kw}; dump('status.json',x); print(json.dumps(x),flush=True)
status('input_audit')
d=loadmat(source); b=np.load(cache)
A=d['A_trace']*SCALE; B=d['B_tr_rep']*SCALE; adj=d['polar_set_f'][:,1:9].astype(int)-1
lat=d['Blat_final'].astype(int); nA=len(A); nB=len(B)
assert np.array_equal(d['A_trace'],b['A_tracing']) and np.array_equal(d['B_tr_rep'],b['B_tracing'])
assert np.array_equal(adj,b['adj_A_0based']) and np.array_equal(lat,b['Blat'])
raw=B-A[adj].mean(1)
assert np.max(np.abs(raw-b['raw_pm']))<1e-10
C=csr_matrix((np.full(nB*8,1/8),(np.repeat(np.arange(nB),8),adj.ravel())),shape=(nB,nA))
S=load_npz(smoothpath); tree=cKDTree(lat)
neighbors=tree.query_ball_point(lat,np.sqrt(6.1))
H=csr_matrix((np.concatenate([np.full(len(q),1/len(q)) for q in neighbors]),
             (np.repeat(np.arange(nB),[len(q) for q in neighbors]),np.concatenate(neighbors))),shape=(nB,nB))
valid=np.array([len(q)==19 for q in tree.query_ball_point(lat,np.sqrt(2.1))])
assert np.array_equal(valid,b['valid']); assert np.allclose(S.sum(1),1); assert np.allclose(H.sum(1),1)
smooth=S@raw
def calc(v):
    w=S@v; h=H@w
    return w,np.sum(w*h,1),np.abs(h).sum(1)
v0,pop0,l10=calc(raw)
assert np.max(np.abs(v0-b['smooth_pm']))<1e-9
assert np.max(np.abs(pop0-b['dot_POP_pm2']))<1e-8
assert np.max(np.abs(l10-b['L1_pm']))<1e-9
va=10.4**2; vb=.30*7.7**2+.70*18.1**2
SC=S@C
noise_variance=3*(vb*np.asarray(S.multiply(S).sum(1)).ravel()+va*np.asarray(SC.multiply(SC).sum(1)).ravel())
sigmaA=10.4; sigmaB=np.array([7.7,18.1]); weights=np.array([.30,.70])
params={'seed':SEED,'realizations':REPS,'A':{'distribution':'Maxwell radius / isotropic zero-mean Gaussian vector','sigma_pm':sigmaA,'theoretical_3D_RMS_pm':float(np.sqrt(3*va))},
 'B':{'distribution':'two-Maxwell radius mixture / isotropic Gaussian-vector mixture','weights':weights.tolist(),'sigma_pm':sigmaB.tolist(),'theoretical_3D_RMS_pm':float(np.sqrt(3*vb))},
 'parameter_source':'Rounded labels in user-supplied figure; original fit unrounded parameters were not located. B single-Maxwell dashed curve is not the selected model.',
 'normalization':'No per-realization rescaling or centering; finite-sample fluctuations retained.',
 'assumptions':'Independent atoms, independent A/B errors, isotropic directions, no spatial correlation in added errors. Shared A atoms drawn only once per realization.',
 'geometry':'Experimental positions, fixed original B-8A assignment, fixed lattice smoothing, POP neighborhoods and interior mask. No resegmentation or repeated coordinate repair.',
 'polarization':'Geometric polarization displacement delta=B-mean(8A) in pm; no new conversion to absolute charge polarization.',
 'POP':'Both dot POP = v_i dot mean_neighbors(v), pm^2, and archived L1 POP = L1norm(mean_neighbors(v)), pm.',
 'n_A':nA,'n_B':nB,'n_interior':int(valid.sum()),'pm_per_tracing_coordinate':SCALE,
 'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,cache,smoothpath]}}
dump('parameters.json',params)
np.savez_compressed(out/'data/baseline.npz',A_pm=A,B_pm=B,adj_A_0based=adj,lattice=lat,valid=valid,raw_pm=raw,smooth_pm=v0,dot_POP_pm2=pop0,L1_POP_pm=l10,analytic_added_smooth_RMS_pm=np.sqrt(noise_variance))

metric_names=['raw_mean_magnitude_pm','smooth_mean_magnitude_pm','smooth_RMS_pm','smooth_added_RMS_pm','smooth_vector_relative_L1_percent','smooth_flattened_Pearson','median_rotation_degree','p95_rotation_degree','dot_POP_mean_pm2','dot_POP_Pearson','dot_POP_relative_L1_percent','L1_POP_mean_pm','L1_POP_Pearson','L1_POP_relative_L1_percent','net_vector_magnitude_pm','A_error_RMS_pm','B_error_RMS_pm','B_small_component_fraction','raw_added_RMS_pm','dot_POP_Rfactor_all_occupied_percent','L1_POP_Rfactor_all_occupied_percent','polar_r_x','polar_r_y','polar_r_z','polar_delta_RMS_x_pm','polar_delta_RMS_y_pm','polar_delta_RMS_z_pm','raw_polar_r_x','raw_polar_r_y','raw_polar_r_z','raw_polar_delta_RMS_x_pm','raw_polar_delta_RMS_y_pm','raw_polar_delta_RMS_z_pm','polar_delta_magnitude_median_pm','polar_delta_magnitude_p95_pm']
stats=[]; error_checks=[]
nv=int(valid.sum()); V0=v0[valid]; D0=pop0[valid]; L0=l10[valid]; m0=np.linalg.norm(V0,axis=1)
samples={key:np.empty((REPS,nv),dtype=np.float32) for key in ['magnitude','angle','dot','L1']}
mean_v=np.zeros((nB,3)); m2_v=np.zeros((nB,3)); raw_mean=np.zeros(nB)
def rms(v): return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))
def pear(x,y): return float(np.corrcoef(np.ravel(x),np.ravel(y))[0,1])
for k in range(REPS):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,k]))
    ea=rng.normal(0,sigmaA,(nA,3)); component=rng.choice(2,size=nB,p=weights)
    eb=rng.normal(size=(nB,3))*sigmaB[component,None]
    Ap=A+ea; Bp=B+eb
    rp=Bp-Ap[adj].mean(1)
    noise=eb-C@ea
    assert np.max(np.abs((rp-raw)-noise))<1e-9
    v,pop,l1=calc(rp); V=v[valid]; D=pop[valid]; L=l1[valid]
    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(V0,V),axis=1),np.sum(V0*V,axis=1)))
    angle[(np.linalg.norm(V0,axis=1)*np.linalg.norm(V,axis=1))<=1e-15]=np.nan
    delta=V-V0
    row=[np.linalg.norm(rp[valid],axis=1).mean(),np.linalg.norm(V,axis=1).mean(),rms(V),rms(delta),100*np.linalg.norm(delta,axis=1).sum()/m0.sum(),pear(V0,V),np.nanmedian(angle),np.nanpercentile(angle,95),D.mean(),pear(D0,D),100*np.abs(D-D0).sum()/np.abs(D0).sum(),L.mean(),pear(L0,L),100*np.abs(L-L0).sum()/np.abs(L0).sum(),np.linalg.norm(v.mean(0)),rms(ea),rms(eb),np.mean(component==0),rms(noise[valid])]
    row += [100*np.abs(pop-pop0).sum()/np.abs(pop0).sum(),100*np.abs(l1-l10).sum()/np.abs(l10).sum()]
    row += [pear(V0[:,j],V[:,j]) for j in range(3)]
    row += list(np.sqrt(np.mean(delta**2,axis=0)))
    row += [pear(raw[valid,j],rp[valid,j]) for j in range(3)]
    row += list(np.sqrt(np.mean((rp[valid]-raw[valid])**2,axis=0)))
    row += list(np.quantile(np.linalg.norm(delta,axis=1),[.5,.95]))
    stats.append(row)
    for key,value in [('magnitude',np.linalg.norm(V,axis=1)),('angle',angle),('dot',D),('L1',L)]: samples[key][k]=value
    dv=v-mean_v;mean_v+=dv/(k+1);m2_v+=dv*(v-mean_v);raw_mean+=(np.linalg.norm(rp,axis=1)-raw_mean)/(k+1)
    if k==0:
        example={'A_error_pm':ea,'B_error_pm':eb,'B_component_0small_1large':component,'A_perturbed_pm':Ap,'B_perturbed_pm':Bp,'raw_pm':rp,'smooth_pm':v,'dot_POP_pm2':pop,'L1_POP_pm':l1,'angle_degree_valid':angle,'realization':k,'seed_pair':np.array([SEED,k])}
        np.savez_compressed(out/'data/example_realization_000.npz',**example)
        savemat(out/'data/example_perturbed_structure.mat',{**example,'adj_A_1based':adj+1,'lattice':lat,'valid_interior':valid,'A_original_pm':A,'B_original_pm':B,'polar_original_pm':raw,'polar_smoothed_original_pm':v0,'dot_POP_original_pm2':pop0,'L1_POP_original_pm':l10},do_compression=True)
        rA=np.linalg.norm(ea,axis=1);rB=np.linalg.norm(eb,axis=1)
        error_checks=[{'site':'A','KS_statistic':float(kstest(rA,lambda x:maxwell.cdf(x,scale=sigmaA)).statistic),'RMS_pm':rms(ea),'mean_vector_pm':ea.mean(0).tolist()},
                      {'site':'B','KS_statistic':float(kstest(rB,lambda x:sum(w*maxwell.cdf(x,scale=s) for w,s in zip(weights,sigmaB))).statistic),'RMS_pm':rms(eb),'mean_vector_pm':eb.mean(0).tolist()}]
    if (k+1)%32==0: status('monte_carlo',completed=k+1,total=REPS)
stats=np.asarray(stats)
with (out/'data/realization_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['realization']+metric_names);w.writerows([[k]+list(row) for k,row in enumerate(stats)])
np.savez_compressed(out/'data/ensemble_metrics.npz',metrics=stats,metric_names=metric_names,seed=SEED,realization_indices=np.arange(REPS))
pointwise={'valid_indices_0based':np.flatnonzero(valid),'smooth_vector_mean_pm':mean_v,'smooth_vector_sd_pm':np.sqrt(m2_v/(REPS-1)),'raw_magnitude_mean_pm':raw_mean}
for key,value in samples.items():
    pointwise[key+'_mean']=np.nanmean(value,axis=0);pointwise[key+'_sd']=np.nanstd(value,axis=0,ddof=1)
    pointwise[key+'_q025_q50_q975']=np.nanquantile(value,[.025,.5,.975],axis=0)
np.savez_compressed(out/'data/pointwise_ensemble_summary.npz',**pointwise)
original=[np.linalg.norm(raw[valid],axis=1).mean(),m0.mean(),rms(V0),0,0,1,0,0,D0.mean(),1,0,L0.mean(),1,0,np.linalg.norm(v0.mean(0)),0,0,np.nan,0]
original += [0,0,1,1,1,0,0,0,1,1,1,0,0,0,0,0]
summary={name:{'original':float(original[j]),'MC_mean':float(stats[:,j].mean()),'MC_sd':float(stats[:,j].std(ddof=1)),'q025':float(np.quantile(stats[:,j],.025)),'median':float(np.median(stats[:,j])),'q975':float(np.quantile(stats[:,j],.975)),'first_half_mean':float(stats[:REPS//2,j].mean()),'second_half_mean':float(stats[REPS//2:,j].mean())} for j,name in enumerate(metric_names)}
dump('summary.json',summary)
theory=float(noise_variance[valid].mean()); empirical=float(np.mean(stats[:,3]**2))
mc_se=float(np.std(stats[:,3]**2,ddof=1)/np.sqrt(REPS))
checks={'baseline_cache_reproduced':True,'fixed_adjacency_and_shared_A':True,'direct_coordinates_vs_error_propagation_max_tolerance_pm':1e-9,'example_distribution_checks':error_checks,'theoretical_added_smoothed_MSE_pm2':theory,'empirical_added_smoothed_MSE_pm2':empirical,'MC_standard_error_MSE_pm2':mc_se,'difference_in_MC_SE':(empirical-theory)/mc_se,'replicates':REPS,'not_independent_experimental_error_calibration':True}
assert abs(empirical-theory)<6*mc_se
dump('validation/numerical_checks.json',checks)

status('plotting')
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['png','svg']: fig.savefig(out/'figures'/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained');xx=np.linspace(0,85,700)
for ax,r,site in zip(axs,[rA,rB],['A','B']):
    ax.hist(r,bins=np.arange(0,86,1),density=True,color='#4393c3' if site=='A' else '#f6a45e',alpha=.7,label='Assigned errors, realization 000')
    if site=='A':ax.plot(xx,maxwell.pdf(xx,scale=sigmaA),'b-',label='Maxwell: sigma = 10.4 pm')
    else:
        ax.plot(xx,sum(w*maxwell.pdf(xx,scale=s) for w,s in zip(weights,sigmaB)),'r-',label='Mixture: 0.30 x 7.7 + 0.70 x 18.1 pm')
        for w,s in zip(weights,sigmaB):ax.plot(xx,w*maxwell.pdf(xx,scale=s),'r:',lw=1)
    ax.set(xlabel='3D assigned error magnitude (pm)',ylabel='Probability density (1/pm)',title=f'{site} site | n = {len(r):,}',xlim=(0,80));ax.legend(fontsize=8)
fig.suptitle('User-specified radial error models | no RMS rescaling');save(fig,'F01_assigned_error_distributions')

shifted=lat-lat.min(0); layer=int(np.median(shifted[:,1])); sl=valid&(shifted[:,1]==layer); shape=shifted.max(0)+1
def plane(values):
    z=np.full((shape[2],shape[0]),np.nan);z[shifted[sl,2],shifted[sl,0]]=values[sl];return z
def image(ax,values,title,vmin=None,vmax=None,cmap='viridis'):
    im=ax.imshow(plane(values),origin='lower',interpolation='nearest',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set(title=title,xlabel='x (lattice index)',ylabel='z (lattice index)');return im
ve=example['smooth_pm'];de=example['dot_POP_pm2'];le=example['L1_POP_pm']
fig,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained')
for row,(base,pert,label) in enumerate([(np.linalg.norm(v0,axis=1),np.linalg.norm(ve,axis=1),'Smoothed polarization displacement (pm)'),(pop0,de,'Dot POP (pm^2)'),(l10,le,'Archived L1 POP (pm)')]):
    vals=np.r_[base[valid],pert[valid]];low=min(0,float(vals.min()));high=float(np.quantile(vals,.99));delta=pert-base;lim=max(float(np.quantile(np.abs(delta[valid]),.99)),1e-10)
    for col,(values,title) in enumerate([(base,'Original'),(pert,'Perturbed: realization 000'),(delta,'Perturbed - original')]):
        im=image(axs[row,col],values,title, -lim if col==2 else low,lim if col==2 else high,'RdBu_r' if col==2 else 'viridis')
        fig.colorbar(im,ax=axs[row,col],shrink=.7,label=label)
fig.suptitle(f'Experimental structure + fitted errors | y index = {layer}\nOriginal / perturbed share each row color scale; 99th-percentile display limits',fontsize=13)
save(fig,'F02_spatial_comparison')

fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for ax,v,title in zip(axs[:2],[v0,ve],['Original polarization direction','Perturbed direction: realization 000']):
    im=image(ax,np.linalg.norm(v,axis=1),title,0,float(np.quantile(np.r_[m0,np.linalg.norm(ve[valid],axis=1)],.99)))
    use=sl&(shifted[:,0]%2==0)&(shifted[:,2]%2==0);vv=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-30)
    ax.quiver(shifted[use,0],shifted[use,2],vv[use,0],vv[use,2],angles='xy',scale_units='xy',scale=1.2,color='white',width=.006)
    fig.colorbar(im,ax=ax,shrink=.7,label='Smoothed displacement (pm)')
angle_all=np.full(nB,np.nan);angle_all[valid]=example['angle_degree_valid']
im=image(axs[2],angle_all,'Angle between original and perturbed',0,180,'magma');fig.colorbar(im,ax=axs[2],shrink=.7,label='Rotation (degree)')
fig.suptitle('Arrows: normalized 3D polarization projected into the x-z plane');save(fig,'F03_polarization_directions')

fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
cols=[1,6,9,11,12,10]
titles=['Mean smoothed displacement (pm)','Median rotation (degree)','Dot POP Pearson r','Mean archived L1 POP (pm)','L1 POP Pearson r','Dot POP relative absolute change (%)']
for ax,j,title in zip(axs.flat,cols,titles):
    ax.hist(stats[:,j],bins=22,color='#3279a8',alpha=.8)
    if j in [1,9,11,12]:ax.axvline(original[j],color='#cf453b',label='Original',lw=1.8);ax.legend(fontsize=8)
    ax.set(xlabel=title,ylabel='Realizations')
fig.suptitle(f'Experimental-coordinate robustness | {REPS} independently seeded error realizations');save(fig,'F04_ensemble_comparison')

fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,orig,pert,label in zip(axs,[m0,D0,L0],[np.linalg.norm(ve[valid],axis=1),de[valid],le[valid]],['Smoothed displacement (pm)','Dot POP (pm^2)','Archived L1 POP (pm)']):
    lo=min(orig.min(),pert.min());hi=max(np.quantile(orig,.999),np.quantile(pert,.999));bins=np.linspace(lo,hi,90)
    ax.hist(orig,bins=bins,density=True,histtype='step',lw=1.6,label='Original',color='#2469a0')
    ax.hist(pert,bins=bins,density=True,histtype='step',lw=1.6,label='Perturbed 000',color='#d76e33')
    ax.set(xlabel=label,ylabel='Probability density');ax.legend(fontsize=8)
fig.suptitle('Pointwise distributions in the SAME interior mask | spatial points are not independent repeats');save(fig,'F05_pointwise_distributions')

src_image=task/'user_reference_distribution.png'
if src_image.exists():shutil.copy2(src_image,out/'inputs/user_reference_distribution.png')
shutil.copy2(__file__,out/'code/run_v005.py') if Path(__file__).resolve()!=(out/'code/run_v005.py').resolve() else None
method=f'''T03 v005：实验坐标按图示分布随机加误差

本版严格采用“实验结构+随机定位误差”的稳健性路线，不使用无极化参考。A={nA}，B={nB}，内部比较格点={nv}。所有坐标来源、哈希和参数见parameters.json。

图中Pb单Maxwell：sigma=10.4 pm；B双Maxwell：权重0.30/0.70，sigma=7.7/18.1 pm。sigma是各轴高斯标准差，不是三维RMSD。理论三维RMS分别为{np.sqrt(3*va):.4f}和{np.sqrt(3*vb):.4f} pm。仅能读取图例四舍五入参数，未声称复现原始直方图每个bin。绿色B单Maxwell不作为本次误差模型。

每次每个A原子生成一次三维独立高斯误差；B原子先随机选择混合组分，再抽取对应三维高斯。向量模长服从指定Maxwell分布，方向各向同性。误差直接加到实验坐标，不作精确RMS归一或样本去均值。共享A通过固定B–8A索引自然传播到多个晶胞。随机方向与跨原子独立是新增误差模型假设，原图径向分布本身不能确定这些相关性。

重新计算delta=rB−mean(8rA)，采用v001验证过的Gaussian平滑S（距离平方≤3，逐距离壳层sigma=2.5/3），POP邻域距离平方≤6，边缘有效mask由距离平方≤2含19格点定义。原始delta和平滑delta以pm保存；这是几何极化位移矢量，不擅自增加有效电荷/胞体积标定。

同时输出两种POP以匹配既有两种口径：dot POP=v_i·mean_neighbor(v)，单位pm²；历史图使用的L1 POP=||mean_neighbor(v)||_1，单位pm。不得把L1量当作点积或无量纲方向序参量。

使用{REPS}次实现，seed={SEED}，第k次SeedSequence([seed,k])。代表图固定使用第000次，不按结果挑图。每次对比同一内部mask、邻接和核，未重新分畴、重建邻接或重复填补B坐标。保存实验坐标沿用当前处理版本，本版不恢复历史单步处理真值，也不等于独立实验总误差标定。

summary.json的2.5–97.5%区间为指定模型下的随机实现分位区间，不是实验置信区间。原子空间格点不当作独立重复。数值校验包含直接扰动坐标与误差传播逐点一致、原基准复现、共享A的解析协方差预测与MC均方误差比较。解析与MC相差{(empirical-theory)/mc_se:.3f}个MC标准误。

复现：python code/run_v005.py --project "同步项目根目录" --output "新结果目录" --repeats {REPS}
依赖：numpy、scipy、matplotlib。坐标和邻接完整保存在data/example_perturbed_structure.mat，A/B原始及扰动坐标单位均为pm，邻接索引为MATLAB一基。
'''
(out/'方法与复现说明.txt').write_text(method,encoding='utf-8')
keylist=[('smooth_mean_magnitude_pm','平均平滑极化位移 / pm'),('median_rotation_degree','逐点转角中位数 / °'),('dot_POP_Pearson','dot POP逐点相关系数'),('L1_POP_Pearson','历史L1 POP逐点相关系数'),('dot_POP_relative_L1_percent','dot POP相对绝对变化 / %'),('L1_POP_relative_L1_percent','历史L1 POP相对绝对变化 / %')]
rows=''.join(f'<tr><td>{label}</td><td>{summary[k]["original"]:.4g}</td><td>{summary[k]["MC_mean"]:.4g}</td><td>{summary[k]["q025"]:.4g}–{summary[k]["q975"]:.4g}</td></tr>' for k,label in keylist)
html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T03 v005 实验结构扰动比较</title><style>body{font:16px/1.8 Arial,"Microsoft YaHei";max-width:1250px;margin:25px auto;padding:20px;color:#263d50}img{width:100%}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccc;text-align:left;padding:9px}.note{background:#eef4f8;padding:16px}a{color:#176b9e}</style><h1>T03 v005：实验A/B坐标 + 指定误差分布</h1>'
html+=f'<p class="note">A位：Maxwell σ=10.4 pm；B位：0.30×Maxwell(7.7 pm)+0.70×Maxwell(18.1 pm)。基于同一实验结构做{REPS}次随机扰动，并重新计算极化位移和两种POP。误差方向假设为各向同性；图中仅给出了误差模长分布。</p>'
html+='<table><tr><th>指标（固定内部mask）</th><th>原结构</th><th>随机实现均值</th><th>随机实现2.5–97.5%区间</th></tr>'+rows+'</table>'
for name,title in [('F01_assigned_error_distributions','1. 指定误差分布与实际赋值'),('F02_spatial_comparison','2. 原结构、扰动结构和差值'),('F03_polarization_directions','3. 极化方向与转角'),('F04_ensemble_comparison','4. 多次随机实现比较'),('F05_pointwise_distributions','5. 同一内部区域的分布比较')]:
    html+=f'<h2>{title}</h2><img src="figures/{name}.png"><p><a href="figures/{name}.svg">SVG矢量图</a></p>'
html+='<h2>数据与方法</h2><p><a href="方法与复现说明.txt">方法与复现说明</a> · <a href="data/example_perturbed_structure.mat">原始/扰动坐标和极化、POP（MAT）</a> · <a href="data/realization_metrics.csv">全部随机实现统计</a> · <a href="summary.json">汇总统计</a> · <a href="parameters.json">参数与来源</a> · <a href="validation/numerical_checks.json">数值核验</a></p><p>几何极化位移使用pm；dot POP使用pm²；历史L1 POP使用pm。原始结构已含测量误差，本实验增加指定模型的误差，评估稳健性，不能据此直接恢复无误差真值。</p></html>'
(out/'index.html').write_text(html,encoding='utf-8')
dump('validation/visual_review.json',{'status':'pending_actual_inspection'})
status('complete',realizations=REPS)
