from pathlib import Path
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, ks_2samp
from polar_fields import load_fields, local_mean, domain_labels

O = Path(__file__).resolve().parents[1] / 'output'
O.mkdir(exist_ok=True)
T = O
X, pos, D = load_fields()
G = X - X.min(axis=0)
N = len(X)
shape = G.max(axis=0) + 1
H = np.linalg.lstsq(np.c_[X, np.ones(N)], pos, rcond=None)[0][:3]
V = abs(np.linalg.det(H))
R = np.linalg.qr(H.T)[0]
display = (pos - pos.mean(axis=0)) @ R
lookup=np.full(shape,-1,int);lookup[tuple(G.T)]=np.arange(N)

def axis_pairs(distance, axis):
    shifted = G.copy()
    shifted[:, axis] += distance
    inside = shifted[:, axis] < shape[axis]
    left = np.flatnonzero(inside)
    right = lookup[tuple(shifted[inside].T)]
    found = right >= 0
    return left[found], right[found]


def connected_correlations(direction, sample):
    mean_direction = direction.mean(axis=0)
    mean_squared = np.dot(mean_direction, mean_direction)
    rows = []
    for distance in range(1, 13):
        total_dot = 0.0
        pairs = 0
        for axis in range(3):
            i, j = axis_pairs(distance, axis)
            total_dot += np.sum(direction[i] * direction[j])
            pairs += len(i)
        dot_mean = total_dot / pairs
        rows.append(dict(sample=sample, r_lattice_steps=distance, direction_dot_mean=dot_mean,
                         connected_direction_correlation=(dot_mean - mean_squared) / (1 - mean_squared),
                         pair_count=pairs))
    return rows


first_neighbors = [axis_pairs(1, axis) for axis in range(3)]
ii = np.concatenate([p[0] for p in first_neighbors])
jj = np.concatenate([p[1] for p in first_neighbors])
summary=[];domains=[]
for name,a in D.items():
 p=a['P'];mag=np.linalg.norm(p,axis=1);u=p/mag[:,None];rms=np.sqrt(np.mean(mag**2))
 lab=domain_labels(a['parents'], N)
 pop=np.sum(p * local_mean(X, p), axis=1)
 a.update(mag=mag,u=u,rms=rms,label=lab,POP=pop,POPnorm=pop/rms**2,nn=np.degrees(np.arccos(np.clip(np.sum(u[ii]*u[jj],1),-1,1))))
 sizes=np.array([np.size(x) for x in a['parents']]);diam=(6*sizes*V/np.pi)**(1/3)/10;centers=[];cp=[];pointdist=np.full(N,np.nan)
 for d,(ids,seed) in enumerate(zip(a['parents'],a['seeds']),1):
  ix=np.atleast_1d(ids).astype(int)-1;seed=np.atleast_1d(seed).astype(int)-1;assert np.isin(seed,ix).all();cen=pos[seed].mean(0);vec=p[seed].mean(0);centers.append(cen);cp.append(vec);rad=np.linalg.norm(pos[ix]-cen,axis=1)/10;pointdist[ix]=rad
  domains.append({'sample':name,'domain_id':d,'sites':len(ix),'equiv_diameter_nm':diam[d-1],'seed_count':len(seed),'POP_peak_native':pop[ix].max(),'POP_peak_normalized':pop[ix].max()/rms**2,'POP_mean_normalized':pop[ix].mean()/rms**2,'core_POP_mean_normalized':pop[seed].mean()/rms**2})
 a.update(sizes=sizes,diam=diam,centers=np.array(centers),corevec=np.array(cp),radial_distance=pointdist)
 row={'sample':name,'domains':len(sizes),'N_material':N,'assigned_sites':int(np.sum(lab>0)),'unassigned_sites':int(np.sum(lab==0)),'mean_magnitude_native':mag.mean(),'median_magnitude_native':np.median(mag),'rms_native':rms,'mean_normalized_magnitude':np.mean(mag/rms),'median_normalized_magnitude':np.median(mag/rms),'mean_NN_angle_deg':a['nn'].mean(),'median_NN_angle_deg':np.median(a['nn']),'median_domain_sites':np.median(sizes),'mean_domain_sites':np.mean(sizes),'mean_equiv_diameter_nm':diam.mean(),'median_equiv_diameter_nm':np.median(diam),'fraction_diameter_lt5nm':np.mean(diam<5),'positive_POP_fraction':np.mean(pop>0)}
 summary.append(row)
 np.savez_compressed(O/f'analysis_{name}.npz',X=X,G=G,P=p,u=u,POP=pop,POPnorm=pop/rms**2,label=lab,mag=mag,rms=rms,pos=pos,display=display,H=H,centers=a['centers'],corevec=a['corevec'],diam=diam,sizes=sizes,nn=a['nn'],radial_distance=pointdist)
pd.DataFrame(summary).to_csv(T/'manuscript_summary.csv',index=False)
pd.DataFrame(domains).to_csv(T/'domain_statistics.csv',index=False)
# Compute the connected directional correlation along all three lattice axes.
axis = [row for sample, data in D.items() for row in connected_correlations(data['u'], sample)]
pd.DataFrame(axis).to_csv(T / 'panel_d_connected_axis_correlation.csv', index=False)
compare=[]
for key in ['normalized_magnitude','nn','sizes']:
 x=D['MD']['mag']/D['MD']['rms'] if key=='normalized_magnitude' else D['MD'][key];y=D['EXP']['mag']/D['EXP']['rms'] if key=='normalized_magnitude' else D['EXP'][key]
 compare.append({'metric':key,'MD_n':len(x),'EXP_n':len(y),'MD_mean':np.mean(x),'EXP_mean':np.mean(y),'MD_median':np.median(x),'EXP_median':np.median(y),'MD_q25':np.quantile(x,.25),'MD_q75':np.quantile(x,.75),'EXP_q25':np.quantile(y,.25),'EXP_q75':np.quantile(y,.75),'KS_distance_no_pvalue':ks_2samp(x,y).statistic,'Wasserstein_distance':wasserstein_distance(x,y)})
pd.DataFrame(compare).to_csv(T/'panels_bce_descriptive_statistics.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False),flush=True)

