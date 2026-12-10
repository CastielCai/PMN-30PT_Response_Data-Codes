from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import plotly.graph_objects as go
from plotly.subplots import make_subplots
O=Path(__file__).resolve().parent;z=np.load(O.parent/'comparison_data.npz');X=z['lattice'];shape=X.max(0)+1;ix=tuple(X.T);inner=z['inner'];occ=np.zeros(shape,bool);occ[ix]=True;valid=np.zeros(shape,bool);valid[ix]=inner
pop=np.zeros((2,*shape));pop[(slice(None),*ix)]=z['POP'];C=np.rint(X.mean(0)).astype(int)
# Select a common centered cube with complete inner support. Requested default17 cells.
available=[]
for n in range(3,26,2):
 low=C-n//2;high=low+n
 if np.any(low<0) or np.any(high>shape):continue
 if valid[tuple(slice(a,b) for a,b in zip(low,high))].all():available.append(n)
assert available
n=max([v for v in available if v<=17] or [min(available)]);low=C-n//2;high=low+n;cube=np.zeros(shape,bool);cube[tuple(slice(a,b) for a,b in zip(low,high))]=True;assert np.all(valid[cube]);a=.4
# Exact exposed voxel faces; each face uses POP of its retained source cell.
def surface(mask):
 faces=[];owners=[];kind=[]
 for d in range(3):
  for sign in [-1,1]:
   shifted=np.zeros_like(mask);src=[slice(None)]*3;dst=src.copy()
   if sign==1:src[d]=slice(1,None);dst[d]=slice(None,-1)
   else:src[d]=slice(None,-1);dst[d]=slice(1,None)
   shifted[tuple(dst)]=mask[tuple(src)];sites=np.argwhere(mask&~shifted);uv=[q for q in range(3) if q!=d]
   for p in sites:
    v=np.repeat(p[None,:].astype(float),4,axis=0);v[:,d]+=(sign+1)/2;v[:,uv[0]]+=[0,1,1,0];v[:,uv[1]]+=[0,0,1,1]
    faces.append(v[:,[0,2,1]]*a);owners.append(p);kind.append((d,sign))
 return np.array(faces),np.array(owners),np.array(kind)
# Main extraction cube; supplementary open corner cut exposes internal central planes.
cut=occ.copy();cut[ix]=~((X[:,0]>=C[0])&(X[:,1]>=C[1])&(X[:,2]>=C[2]));geo={k:surface(m) for k,m in [('central_cube',cube),('specimen_cutaway',cut)]}
lo,hi=np.percentile(z['POP'][:,inner],[1,99]);norm=Normalize(lo,hi);base_cmap=plt.get_cmap('viridis');gamma=.5;cmap=ListedColormap(base_cmap(np.linspace(0,1,256)**gamma),name='viridis_extended_bright');scaler=matplotlib.cm.ScalarMappable(norm=norm,cmap=cmap)
for name,(faces,owners,kind) in geo.items():
 fig=plt.figure(figsize=(13,6),layout='constrained')
 for f,title in enumerate(['d = 1.200 nm','d = 2.663 nm']):
  ax=fig.add_subplot(1,2,f+1,projection='3d');vals=pop[f][tuple(owners.T)];col=Poly3DCollection(faces,facecolors=cmap(norm(vals)),edgecolors='none',linewidths=0,zsort='average');col.set_rasterized(True);ax.add_collection3d(col)
  bounds=np.array([low[[0,2,1]],high[[0,2,1]]])*a if name=='central_cube' else np.array([np.zeros(3),shape[[0,2,1]]])*a
  for q,setlim in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):setlim(bounds[0,q],bounds[1,q])
  ax.set_box_aspect(bounds[1]-bounds[0]);ax.view_init(elev=25,azim=43);ax.set_proj_type('ortho');ax.set(title=title,xlabel='Lattice x (nm)',ylabel='Lattice z (nm)',zlabel='Lattice y (nm)')
 fig.colorbar(scaler,ax=fig.axes,label='Displacement POP (pixel²)',shrink=.7)
 title=f'Central cube: {n} × {n} × {n} cells ({n*a:g} nm side); identical geometry and color scale' if name=='central_cube' else 'Same central corner removed; exposed surfaces colored by local POP'
 fig.suptitle(title,fontsize=13);fig.savefig(O/f'{name}_comparison.png',dpi=220);fig.savefig(O/f'{name}_comparison.pdf');plt.close(fig)
 # Export scientific surface values, identical geometry and face IDs for both fields.
 table=pd.DataFrame(dict(face_id=np.arange(len(faces)),source_x_layer=owners[:,0]+1,source_y_layer=owners[:,1]+1,source_z_layer=owners[:,2]+1,normal_axis=kind[:,0],normal_sign=kind[:,1],EXP_POP=pop[0][tuple(owners.T)],smooth_POP=pop[1][tuple(owners.T)]));table.to_csv(O/f'{name}_surface_values.csv',index=False)
# A standalone rotatable view with buttons switching between the central cube and cutaway.
fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],subplot_titles=['d = 1.200 nm','d = 2.663 nm'])
for gi,(name,(faces,owners,kind)) in enumerate(geo.items()):
 vv=faces.reshape(-1,3);ii=np.arange(len(faces))*4;tri=np.vstack([np.c_[ii,ii+1,ii+2],np.c_[ii,ii+2,ii+3]])
 for f in range(2):
  val=pop[f][tuple(owners.T)];vals=np.r_[val,val]
  fig.add_trace(go.Mesh3d(x=vv[:,0],y=vv[:,1],z=vv[:,2],i=tri[:,0],j=tri[:,1],k=tri[:,2],intensity=vals,intensitymode='cell',colorscale=[[float(t),'rgb('+','.join(str(int(round(c*255))) for c in base_cmap(t**gamma)[:3])+')'] for t in np.linspace(0,1,256)],cmin=lo,cmax=hi,flatshading=True,lighting=dict(ambient=1,diffuse=0,specular=0,roughness=1),showscale=(f==1),colorbar=dict(title='POP (pixel²)',len=.7),visible=(gi==0),hovertemplate='POP %{intensity:.5g}<extra>'+['d = 1.200 nm','d=2.663 nm'][f]+'</extra>',name=name),row=1,col=f+1)
cam=dict(eye=dict(x=1.6,y=1.6,z=1.2),projection=dict(type='orthographic'))
fig.update_scenes(aspectmode='data',camera=cam,xaxis_title='Lattice x (nm)',yaxis_title='Lattice z (nm)',zaxis_title='Lattice y (nm)')
fig.update_layout(title=f'Central POP cube: {n*a:g} nm per side',height=740,margin=dict(l=10,r=40,t=95,b=10),updatemenus=[dict(type='buttons',direction='right',x=0,y=1.12,buttons=[dict(label='Extracted central cube',method='update',args=[{'visible':[True,True,False,False]},{'title':f'Central POP cube: {n*a:g} nm per side'}]),dict(label='Specimen cutaway',method='update',args=[{'visible':[False,False,True,True]},{'title':'Specimen cutaway: common central corner removed'}])])])
html=fig.to_html(include_plotlyjs=True,full_html=True)
# Keep both views in sync while rotating either specimen.
sync="""<script>const gd=document.querySelector('.plotly-graph-div');let busy=false;gd.on('plotly_relayout',ev=>{if(busy)return;let cam=ev['scene.camera']||ev['scene2.camera'];if(!cam)return;busy=true;Plotly.relayout(gd,{'scene.camera':cam,'scene2.camera':cam}).then(()=>busy=false);});</script>"""
html=html.replace('</body>',sync+'</body>');(O/'interactive_POP_cube.html').write_text(html,encoding='utf-8')
np.savez_compressed(O/'geometry_and_POP.npz',lattice=X,POP=z['POP'],cube_mask=cube,cutaway_mask=cut,cube_low0=low,cube_high_exclusive0=high,center0=C)
meta=dict(center_lattice_1based=(C+1).tolist(),cube_low_layer_1based=(low+1).tolist(),cube_high_layer_1based=high.tolist(),side_cells=int(n),side_nominal_nm=float(n*a),cube_occupied_sites=int(cube.sum()),cube_all_sites_in_valid_inner=True,geometry_shared=True,color_limits=[float(lo),float(hi)],POP='Manuscript dot-product POP already calculated; no new scalar smoothing. Face color equals source occupied-cell POP; no gradient shading or added interpolation.',surface='Exact exposed voxel faces, closed six-face extracted cube; supplementary sample cutaway removes X>=centerX,Y>=centerY,Z>=centerZ to show3 central interior surfaces.',units='Nominal lattice spacing0.4nm for geometry; displacement POP in pixel squared, not calibrated polarization units.',cube_available_complete_inner_side_cells=available,manual_labels_unchanged=True,color_mapping='Linear numeric colorbar; viridis color positions remapped t -> sqrt(t), extending bright colors toward lower POP. Values and endpoints unchanged; identical on both samples.',brightness_gamma=gamma,display_labels=['d = 1.200 nm','d = 2.663 nm'],reference_label_definition='1.200nm is original3x3x3 cube support width;2.663nm is existing k8 scan diameter label. Neither denotes Gaussian sigma.')
(O/'methods.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');(O/'说明.txt').write_text('主图：从样品中心取出同一位置、同一尺寸的方块，边长'+str(n*a)+'nm（'+str(n)+'个晶格），六个表面按各自正文点积POP着色。色带用t→sqrt(t)扩展亮色范围，色标数值线性、端点及POP数据不变。方块全部格点位于有效内区；两组共用几何、视角和色标。每个表面小面直接使用对应晶格点POP，不增加平滑。\n另附样品挖角视图：从中心向+X,+Y,+Z挖去一个角块，露出三个内部截面，同样以POP着色。\n交互HTML可切换“中心方块”和“样品切口”，两侧旋转同步。surface_values.csv保留每个面的来源与POP；geometry_and_POP.npz保留几何和全精度场。',encoding='utf-8')
assert cube.sum()==n**3;assert len(geo['central_cube'][0])==6*n*n
print(json.dumps(meta,ensure_ascii=False))

