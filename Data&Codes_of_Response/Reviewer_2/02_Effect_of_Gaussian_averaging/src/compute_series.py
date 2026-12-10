from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,json,time,hashlib
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent;src=O.parent/'POP_comparison/POP_comparison_data.mat';a=loadmat(src);prior=O.parent/'reference';z=np.load(O.parent/'input/pointwise.npz');lat=a['lattice_indices_1based'].astype(int)-1
assert np.array_equal(lat,z['lattice']);fields=np.concatenate([z['fields'][:1],np.moveaxis(a['smoothed_vectors'],-1,0)],axis=0);assert fields.shape[0]==17;assert np.max(abs(fields[8]-z['fields'][1]))<1e-12
D=a['diameter_nm'].ravel();sigma=a['sigma_effective_nm'].ravel();names=['original_reference']+[f'k{k:02d}' for k in range(1,17)];pos=z['positions_A'];N=len(pos);mag=np.linalg.norm(fields,axis=2);assert np.all(mag>0);unit=fields/mag[:,:,None];edges=np.linspace(0,200,1000)[:601];nb=600;cache=O/'F_series_exact.npz';cp=O/'checkpoint.npz';start_time=time.time()
if not cache.exists():
 sums=np.zeros((17,nb));counts=np.zeros(nb,np.int64);active=np.zeros(nb,np.int64);start=0
 if cp.exists():
  c=np.load(cp);sums=c['sums'];counts=c['counts'];active=c['active'];start=int(c['next_lo'])
 for lo in range(start,N,128):
  hi=min(lo+128,N);dist=cdist(pos[lo:hi],pos);bins=np.searchsorted(edges,dist,side='left')-1;rr,cc=np.nonzero((dist>0)&(bins>=0)&(bins<nb));idx=rr*nb+bins[rr,cc];cnt=np.bincount(idx,minlength=(hi-lo)*nb).reshape(hi-lo,nb);counts+=cnt.sum(0);active+=(cnt>0).sum(0)
  for f in range(17):
   dot=(unit[f,lo:hi]@unit[f].T)[rr,cc];total=np.bincount(idx,weights=dot,minlength=(hi-lo)*nb).reshape(hi-lo,nb);sums[f]+=np.divide(total,cnt,out=np.zeros_like(total),where=cnt>0).sum(0)
  if lo%2048==0 or hi==N:
   np.savez_compressed(cp,next_lo=hi,sums=sums,counts=counts,active=active);progress=dict(centers_done=hi,centers_total=N,kernels=17,elapsed_seconds=time.time()-start_time);(O/'progress.json').write_text(json.dumps(progress),encoding='utf-8');print(f'Series: {hi}/{N} centers, {time.time()-start_time:.1f}s',flush=True)
 np.savez_compressed(cache,edges=edges,F=sums/N,counts=counts,active=active,names=names)
f=np.load(cache);F=f['F'];x=f['edges'][:-1];base=np.load(prior/'F_exact.npz');errref=float(abs(F[0]-base['sums'][0,1]/N).max());err8=float(abs(F[8]-base['sums'][0,2]/N).max());assert max(errref,err8)<1e-10
# Same peak-envelope fit, without extending fitted lines beyond fitted peak coordinates.
def fun(x,A,xi,b):return A*np.exp(-x/xi)+b
fitrows=[];curverows=[];params=[];peakids=[]
q=np.indices((9,9,9))-4;d2=(q*q).sum(0)
for j,name in enumerate(names):
 for low,high in [(9,599),(9,500),(9,400),(25,599),(50,599)]:
  loc=find_peaks(F[j,low:high])[0]+low;p,_=curve_fit(fun,x[loc],F[j,loc],p0=[1,30,0],bounds=([0,1e-8,-1],[np.inf,np.inf,np.inf]),maxfev=50000);pred=fun(x[loc],*p);r2=1-((F[j,loc]-pred)**2).sum()/((F[j,loc]-F[j,loc].mean())**2).sum()
  fitrows.append(dict(field=name,k=j if j else 0,diameter_label_nm=float(D[j-1]) if j else 1.2,sigma_nm=float(sigma[j-1]) if j else 1/3,support_positions=int((d2<=j+.1).sum()) if j else 27,low_bin=low,high_bin_exclusive=high,A=p[0],xi_A=p[1],xi_nm=p[1]/10,offset=p[2],peak_fit_R2=r2,fitted_peaks=len(loc)))
  if (low,high)==(9,599):params.append(p);peakids.append(loc)
 for b in range(nb):curverows.append(dict(field=name,k=j,r_left_A=x[b],r_right_A=f['edges'][b+1],F=F[j,b],fit=fun(x[b],*params[j]),fitted_peak=bool(b in peakids[j]),ordered_pairs=int(f['counts'][b]),active_centers=int(f['active'][b])))
fr=pd.DataFrame(fitrows);fr.to_csv(O/'fit_parameters_and_sensitivity.csv',index=False);main=fr.query('low_bin==9 and high_bin_exclusive==599').copy();main['xi_change_vs_original_percent']=100*(main.xi_A/params[0][1]-1);main.to_csv(O/'kernel_series_summary.csv',index=False);pd.DataFrame(curverows).to_csv(O/'F_series_curves.csv',index=False)
colors=plt.get_cmap('turbo')(np.linspace(.04,.93,16))
fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
for j in range(1,17):ax.plot(f['edges'][1:600],F[j,:599],c=colors[j-1],lw=1,alpha=.85,label=f'd={D[j-1]:.3f} nm')
ax.plot(f['edges'][1:600],F[0,:599],c='black',lw=1.7,label='Original reference (3×3×3)');ax.set(xlabel='Distance (Å)',ylabel='F(r)',xlim=(0,120),ylim=(0,1),title='Gaussian-kernel series: radial polar–polar correlation');ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False);fig.savefig(O/'F_all_kernels_overlay.png',dpi=230);fig.savefig(O/'F_all_kernels_overlay.svg');plt.close(fig)
fig,axs=plt.subplots(4,4,figsize=(14,11),sharex=True,sharey=True,layout='constrained')
for j,ax in enumerate(axs.ravel(),1):
 ax.plot(f['edges'][1:600],F[j,:599],c=colors[j-1],lw=.7);loc=peakids[j];ax.plot(x[loc],fun(x[loc],*params[j]),c='#df2525',lw=1.3);ax.set(title=f'd={D[j-1]:.3f} nm; ξ={params[j][1]:.2f} Å',xlim=(0,120),ylim=(0,1));ax.spines[['top','right']].set_visible(False)
for ax in axs[-1]:ax.set_xlabel('Distance (Å)')
for ax in axs[:,0]:ax.set_ylabel('F(r)')
fig.suptitle('Source-style correlation and peak-envelope fits (no extrapolation)',fontsize=14);fig.savefig(O/'F_16_kernels_panels.png',dpi=210);fig.savefig(O/'F_16_kernels_panels.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained');vals=main[main.k>0];ax.plot(vals.diameter_label_nm,vals.xi_A,'o-',c='#2369a1',label='Main fit window, k=1…16')
for j,d in enumerate(D,1):
 v=fr[fr.k==j].xi_A;ax.plot([d,d],[v.min(),v.max()],c='#c4d8e8',lw=5,zorder=0)
ax.axhline(params[0][1],c='black',ls='--',lw=1.3,label=f'Original reference: ξ={params[0][1]:.2f} Å');ax.set(xlabel='Scan diameter label d (nm)',ylabel='Correlation length ξ (Å)',title='Kernel-size dependence; pale bars: fit-window sensitivity');ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False);fig.savefig(O/'xi_vs_kernel_size.png',dpi=250);fig.savefig(O/'xi_vs_kernel_size.svg');plt.close(fig)
meta=dict(N=N,source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),no_unsmoothed_field=True,all_ordered_pairs_exact=True,original_reference_curve_max_error=errref,k8_curve_max_error=err8,original_reference_xi_A=float(params[0][1]),k8_xi_A=float(params[8][1]),shell_width_A=200/999,method='Same Fig2D center-weighted normalized-vector radial correlation, empty center shells zero; full specimen; local-peak-envelope fit in bins9:599. Fitted lines only span fitted peaks.',kernel_definition='k=1…16; occupied spherical support r²<=k+0.1; exp[-r²/(0.455*(k+0.1))]; saved fields preserve original local shell-rank assignment at missing boundary shells.',diameter_note='d=(2sqrt(k)+1)*0.4 nm is scan label, not sigma. Original reference is an independently saved3x3x3 field, equivalent Gaussian denominator25/18, sigma1/3nm. Scan k1 also labels d1.2nm but has7-point support, NOT the27-point original reference; show reference separately.',no_domain_or_POP_peak_filter=True,fit_window_ranges='descriptive sensitivity, not confidence intervals')
(O/'validation_and_methods.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');(O/'结果说明.txt').write_text('16组平滑核F(r)精确扫描，原实验场另作参考；未包含no smoothing。\n'+main.to_string(index=False)+'\n\n注意：扫描d是历史支持直径标签，不是Gaussian σ。扫描k1的d1.2nm为7点球支持，与原实验3×3×3共27点核不是同一场，故原实验单独列示。\n各组按同一全样品36,979点、同一距离壳和原Fig2D局部峰拟合规则计算。实际相关曲线有短程壳振荡；拟合线不向小r端外推。浅色竖线是拟合窗口敏感性范围，不是置信区间。\n基准与已有独立计算核对：原实验及k8曲线差均<1e-10。',encoding='utf-8');print(main.to_string(index=False),flush=True);print('Validation',errref,err8,flush=True)
