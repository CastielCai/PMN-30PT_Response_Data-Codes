"""Export the unaveraged and 3x3x3-averaged fields for response Fig. R11.

Keep the historical L1 local-order field and the manuscript dot-product POP
under explicit, separate keys. Displacements are in reconstruction pixels.
"""
from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat
from scipy.sparse import load_npz
from scipy.ndimage import convolve

here=Path(__file__).resolve().parent
root=here/'smoothing/08_polar&domain&POP'
m=loadmat(root/'input/Model_output_02_Final_model.mat')
raw=(m['B_tr_rep']-m['A_trace'][m['polar_set_f'][:,1:9].astype(int)-1].mean(1))/3
S=load_npz(here/'smoothing_operator.npz')
averaged=S@raw
saved=loadmat(root/'output/smoothed_polar_vector.mat')['field_out']
error=float(np.max(np.abs(averaged-saved)))
assert error<1e-10
lat=m['Blat_final'].astype(int);lat-=lat.min(0)
shape=tuple(lat.max(0)+1);ix=tuple(lat.T)
occupied=np.zeros(shape);occupied[ix]=1
k=(np.sum((np.indices((5,5,5))-2)**2,axis=0)<=6).astype(float)
den=convolve(occupied,k,mode='constant');fields=np.stack([raw,averaged])
local=[]
for v in fields:
    grid=np.zeros((*shape,3));grid[ix]=v
    local.append(np.stack([convolve(grid[...,j],k,mode='constant')[ix]/den[ix] for j in range(3)],axis=1))
local=np.array(local)
data=dict(lattice_0based=lat,raw_displacement_pixel=raw,averaged_displacement_pixel=averaged,
          magnitude_pixel=np.linalg.norm(fields,axis=2),local_mean_pixel=local,
          POP_L1_pixel=np.abs(local).sum(2),POP_dot_pixel2=np.sum(fields*local,axis=2),
          slice_index_MATLAB=np.array(12),pixel_A=np.array(.3079))
np.savez_compressed(here/'before_after_averaging.npz',**data)
(here/'before_after_validation.json').write_text(json.dumps({
    'sites':len(lat),'max_abs_difference_from_deposited_averaged_field':error,
    'slice_index_MATLAB':12,'magnitude_definition':'norm of each local vector',
    'historical_POP_L1':'L1 norm of occupied-neighbor mean vector within squared lattice radius 6',
    'manuscript_POP_dot':'local vector dot occupied-neighbor mean vector within squared lattice radius 6',
    'units':'reconstruction pixels; POP_dot in pixels squared'},indent=2),'utf-8')
print('R11 field check',error)
