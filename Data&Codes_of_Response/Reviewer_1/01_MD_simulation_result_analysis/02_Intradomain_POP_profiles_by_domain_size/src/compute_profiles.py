from pathlib import Path
import numpy as np
import pandas as pd
from polar_fields import load_fields, local_mean, domain_labels

O = Path(__file__).resolve().parents[1] / 'output'
O.mkdir(exist_ok=True)
lattice, _, fields = load_fields(("MD",))
md = fields["MD"]
X = lattice.astype(float)
labels = domain_labels(md["parents"], len(X))
sizes = np.bincount(labels)[1:]
seeds = [np.atleast_1d(v).astype(int) - 1 for v in md["seeds"]]
pop = np.abs(local_mean(lattice, md["P"])).sum(axis=1)
cap = np.sort(pop)[int(np.ceil(.99 * len(pop))) - 1]
pop = np.minimum(pop, cap)
core=np.zeros(len(X),bool)
for d,ix in enumerate(seeds,1):
    assert not np.any(core[ix]);assert np.all(labels[ix]==d);core[ix]=True
lookup={tuple(x.astype(int)):i for i,x in enumerate(X)}
interface=np.zeros(len(X),bool)
for i,x in enumerate(X.astype(int)):
    for axis in range(3):
        q=x.copy();q[axis]+=1;j=lookup.get(tuple(q))
        if j is not None and labels[i]>0 and labels[j]>0 and labels[i]!=labels[j]:
            interface[[i,j]]=True
keep=~interface
assert core.sum()==2106 and interface.sum()==16583 and keep.sum()==20396

# Exact distance to the union of unit voxels centered on the original core sites.
# For an exterior point, its distance to the union equals its distance to its boundary.
distance=np.zeros(len(X));nearest=np.full(len(X),-1,int);surface_counts=[]
for d,seed in enumerate(seeds,1):
    domain_ix=np.flatnonzero(labels==d);coords=X[seed];core_set={tuple(v) for v in coords}
    faces=[];axes=[]
    for v in coords:
        for ax in range(3):
            for sign in [-1,1]:
                adjacent=v.copy();adjacent[ax]+=sign
                if tuple(adjacent) not in core_set:
                    center=v.copy();center[ax]+=.5*sign;faces.append(center);axes.append(ax)
    faces=np.array(faces);axes=np.array(axes);surface_counts.append(len(faces))
    for begin in range(0,len(domain_ix),256):
        ii=domain_ix[begin:begin+256]
        box_delta=np.maximum(abs(X[ii,None,:]-coords[None,:,:])-.5,0)
        d2=np.sum(box_delta**2,axis=2);arg=np.argmin(d2,axis=1)
        distance[ii]=np.sqrt(d2[np.arange(len(ii)),arg]);nearest[ii]=seed[arg]
assert np.all(labels[nearest]==labels)
width=.7;step_A=4.0027
# The core is an exact, separate zero bin. Positive bins are (0,w], (w,2w], ...
shell=np.where(core,0,np.maximum(1,np.ceil(distance/width-1e-12).astype(int)))
assert np.array_equal(shell==0,core)
pd.DataFrame({'input_row':np.arange(len(X))+1,'domain_id':labels,'is_core':core,
    'is_interface':interface,'included_in_POP':keep,'distance_to_core_surface_A':distance*step_A,
    'shell_index_zero_core':shell,'nearest_core_input_row':nearest+1}).to_csv(O/'point_inclusion_and_distance.csv',index=False)
audit=[]
for d in range(1, len(sizes) + 1):
    full=labels==d;mask=full&keep
    audit.append({'domain_id':d,'original_sites':int(full.sum()),'included_sites':int(mask.sum()),
        'interface_sites':int((full&interface).sum()),'original_core_sites':int((full&core).sum()),
        'included_core_sites':int((full&core&keep).sum()),'excluded_core_interface_sites':int((full&core&interface).sum()),
        'core_exposed_faces':surface_counts[d-1]})
pd.DataFrame(audit).to_csv(O/'domain_inclusion_counts.csv',index=False)
def reference(cuts):
    groups=np.where(sizes<cuts[0],0,np.where(sizes<cuts[1],1,np.where(sizes<=cuts[2],2,3)))
    rows=[]
    for g in range(4):
        mask=(groups[labels-1]==g)&keep;n_domains=int(np.sum(groups==g))
        for k in sorted(np.unique(shell[mask])):
            ix=np.flatnonzero(mask&(shell==k));nd=len(np.unique(labels[ix]))
            rows.append({'group':g,'shell':int(k),'n':len(ix),'nd':nd,'mean':float(pop[ix].mean()),
                'sd':float(np.std(pop[ix],ddof=1)) if len(ix)>1 else None,
                'x':float(distance[ix].mean()*step_A),'center':0 if k==0 else (k-.5)*width*step_A,
                'solid':nd>=max(2,int(np.ceil(n_domains/2)))})
    return {'cuts':cuts,'rows':rows,'groupCounts':np.bincount(groups,minlength=4).tolist()}
default = pd.DataFrame(reference([300, 600, 1000])['rows'])
default.to_csv(O / 'default_POP_300_600_1000.csv', index=False)
