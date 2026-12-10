"""Build the MD74 / EXP60 viewer from the common source fields."""
from pathlib import Path
import json,csv,hashlib,colorsys
import numpy as np
from polar_fields import INPUT, load_fields, local_mean, domain_labels
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm,to_hex
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from skimage.color import rgb2lab
from plotly.offline import get_plotlyjs

SRC = Path(__file__).resolve().parent
O = SRC.parent / 'output'
O.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lattice, positions, fields = load_fields()
grid = lattice - lattice.min(axis=0)
A = {}
for name, field in fields.items():
    vectors = field["P"]
    pop = np.sum(vectors * local_mean(lattice, vectors), axis=1)
    magnitude = np.linalg.norm(vectors, axis=1)
    rms = np.sqrt(np.mean(magnitude ** 2))
    centers = np.array([positions[np.atleast_1d(s).astype(int) - 1].mean(axis=0)
                        for s in field["seeds"]])
    A[name] = dict(G=grid, pos=positions, centers=centers, POPnorm=pop / rms**2,
                   label=domain_labels(field["parents"], len(grid)))
origin = positions[grid[:, 1] == 0].mean(axis=0) / 10
view = json.loads((INPUT / "view_geometry.json").read_text(encoding="utf-8"))
B = np.array(view["display_basis_columns"])
vmax = float(np.quantile(np.r_[A["MD"]["POPnorm"], A["EXP"]["POPnorm"]], .99))
norm=PowerNorm(1/3,0,vmax,clip=True)
cm=plt.get_cmap("jet")
colorscale=[[float(t),to_hex(cm(t))] for t in np.linspace(0,1,256)]

def geometry(a):
    G=a["G"];labels=a["label"].astype(int)
    lookup={tuple(g):i for i,g in enumerate(G)}
    assert len(lookup)==len(G)
    face={}
    interface=np.zeros(len(G),bool)
    # Positive-direction bonds visit each occupied face pair exactly once.
    for i,g in enumerate(G):
        if labels[i]<=0:continue
        for axis in range(3):
            q=g.copy();q[axis]+=1;j=lookup.get(tuple(q))
            if j is not None and labels[j]>0 and labels[i]!=labels[j]:
                edge=tuple(sorted([int(labels[i]),int(labels[j])]))
                face[edge]=face.get(edge,0)+1
                interface[i]=interface[j]=True
    pairs=np.array(sorted(face),int)
    visible=(labels>0)&~interface
    return labels,pairs,interface,visible,face

def palette(count,pairs):
    rgb=np.array([colorsys.hsv_to_rgb((.58+i*.61803398875)%1,[.70,.88,.76][i%3],[.76,.91,.98,.83][i%4]) for i in range(count)])
    lab=rgb2lab(rgb.reshape(1,count,3)).reshape(count,3)
    degree=np.bincount(pairs.ravel(),minlength=count+1)[1:]
    near={d:set(pairs[pairs[:,0]==d,1])|set(pairs[pairs[:,1]==d,0]) for d in range(1,count+1)}
    assigned={};available=set(range(count))
    for d in sorted(range(1,count+1),key=lambda d:(-degree[d-1],d)):
        neighbors=[assigned[e] for e in sorted(near[d]) if e in assigned]
        used=list(assigned.values())
        def score(i):
            target=neighbors or used
            return float(np.linalg.norm(lab[i]-lab[target],axis=1).min()) if target else -i
        ci=max(sorted(available),key=score);assigned[d]=ci;available.remove(ci)
    colors=[to_hex(rgb[assigned[d]]) for d in range(1,count+1)]
    text=[]
    for d in range(1,count+1):
        c=rgb[assigned[d]];linear=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
        lum=float(linear@np.array([.2126,.7152,.0722]))
        text.append("#112238" if (lum+.05)/.05>=1.05/(lum+.05) else "#ffffff")
    assert len(set(colors))==count
    return colors,text

D={};stats={};geo={}
for name,a in A.items():
    count=74 if name=="MD" else 60
    lab,pairs,interface,keep,face=geometry(a)
    assert pairs.shape==(381 if name=="MD" else 234,2)
    assert keep.sum()==(20396 if name=="MD" else 19079)
    assert set(lab[keep])==set(range(1,count+1))
    P=(a["pos"]/10-origin)@B
    C=(a["centers"]/10-origin)@B
    q=a["POPnorm"]
    colors,text=palette(count,pairs)
    data={"name":name,"domainCount":count,"expectedVisible":int(keep.sum()),"expectedPairs":len(pairs),
          "xyz":np.round(P[keep],8).tolist(),"domain":lab[keep].tolist(),"row":(np.flatnonzero(keep)+1).tolist(),
          "pop":np.round(q[keep],8).tolist(),"normPop":np.round(np.asarray(norm(q[keep])),8).tolist(),
          "cores":np.round(C,8).tolist(),"pairs":pairs.tolist(),"vmax":vmax,
          "domainColors":colors,"domainTextColors":text,"colorscale":colorscale,
          "allCounts":np.bincount(lab,minlength=count+1)[1:].tolist(),
          "visibleCounts":np.bincount(lab[keep],minlength=count+1)[1:].tolist()}
    D[name]=data
    stats[name]={"domains":count,"pairs":len(pairs),"cross_domain_face_bonds":sum(face.values()),
        "visible_sites":int(keep.sum()),"hidden_interface_sites":int(interface.sum()),
        "hidden_unassigned_sites":int((lab==0).sum()),"visible_POP_min":float(q[keep].min()),
        "visible_POP_max":float(q[keep].max()),"visible_color_clipped_below_0":int((q[keep]<0).sum()),
        "visible_color_clipped_above_vmax":int((q[keep]>vmax).sum()),
        "core_source":"frozen original seed-set centers","site_position_rounding_nm":1e-8}
    np.savez_compressed(O/f"geometry_{name}.npz",input_row=np.arange(1,len(lab)+1),
        domain=lab,original_nm=P,core_original_nm=C,face_pairs=pairs,interface_hidden=interface,
        visible=keep,POPnorm=q,origin_source_nm=origin,display_basis_columns=B)
    geo[name]=(P[keep],C,pairs,lab[keep],q[keep],colors)
    with (O/f"neighbor_pairs_{name}_six_face.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["domain_a","domain_b","shared_face_bonds"]);w.writerows((*edge,face[tuple(edge)]) for edge in pairs)
    with (O/f"domain_cores_colors_{name}.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["domain_id","core_x_nm","core_y_nm","core_height_nm","all_sites","visible_sites","hex_color"])
        w.writerows((d,*C[d-1],data["allCounts"][d-1],data["visibleCounts"][d-1],colors[d-1]) for d in range(1,count+1))

j=json.dumps(D,separators=(",",":"))
template=(SRC/"viewer_template.html").read_text(encoding="utf8")
for key,value in {"__PLOTLY_JS__":get_plotlyjs(),"__DATA_JSON__":j,
                  "__SCENE_MODEL_JS__":(SRC/"scene_model.js").read_text(encoding="utf8"),
                  "__VIEWER_JS__":(SRC/"viewer_dual.js").read_text(encoding="utf8")}.items():
    template=template.replace(key,value)
assert "__DATA_JSON__" not in template and "__SCENE_MODEL_JS__" not in template
(O/"MD74_EXP60_synchronized.html").write_text(template,encoding="utf8")
meta={"version":"v007","datasets":stats,"position_frame":"shared experimental sampling lattice",
 "origin_source_nm":origin.tolist(),"origin_basal_sites":int((A["MD"]["G"][:,1]==0).sum()),
 "basis_columns":B.tolist(),"EXP_original_seed_sites":sum(np.size(seed) for seed in fields["EXP"]["seeds"]),
 "adjacency":"unordered domain pairs with directly occupied positive-label cross-domain 6-face bonds; fixed before masking/displacement",
 "hidden_interface":"both endpoints of occupied 6-face bonds between different positive labels; label 0 hidden separately",
 "displacement":"point_new=point_relative+a*core_relative; core_new=(1+a)*core_relative",
 "shared_controls":["factor","color","pointSize","pointEdgeColor","pointEdgeWidth","pointOpacity","pointEdgeOpacity","lineStyle","lineWidth","body","edges","cores","numbers","axes"],
 "axes_visibility":{"default":True,"shared_across_scenes":True,"includes":["axes","titles","ticks","grid"],"export_follows_current_state":True},
 "point_alpha_rule":"fill RGBA alpha=pointOpacity; edge RGBA alpha=pointEdgeOpacity (independent); marker and trace global multipliers remain 1; independent opaque POP colorbar",
 "view_sync":{"events":["plotly_relayouting","plotly_relayout"],"shared":["camera","orthographic aspectratio zoom","axis ranges"],"independent_domain_ids":True},
 "POP":{"gamma":1/3,"range":[0,vmax],"upper_limit":"pooled 99th percentile from all MD+EXP source sites (same as v003)","clipping_only_affects_color":True},
 "source_sha256":{p.name:sha(p) for p in sorted(INPUT.iterdir()) if p.is_file()},
 "browser_render_verified":False}
(O/"provenance_and_definitions.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
# Scientific reference, not a screenshot of the browser implementation.
plt.rcParams.update({"font.family":"Arial","font.size":10})
az=np.deg2rad(-57);el=np.deg2rad(18)
R=np.array([[-np.sin(az),np.cos(az),0],[-np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),np.cos(el)],[np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]])
for mode in ["domain","pop"]:
    fig,axs=plt.subplots(1,2,figsize=(14,8.6))
    fig.subplots_adjust(left=.02,right=.98,bottom=.12,top=.86,wspace=.07)
    projected={}
    for name,(p,c,pairs,l,q,colors) in geo.items():
        projected[name]=((p+c[l-1])@R.T,(2*c)@R.T)
    bounds=np.vstack([v for x in projected.values() for v in x]+[np.zeros((1,3))])
    mn=bounds[:,:2].min(0)-1.5;mx=bounds[:,:2].max(0)+1.5
    for ax,name in zip(axs,["MD","EXP"]):
        p,c=projected[name];_,_,pairs,l,q,colors=geo[name];order=np.argsort(p[:,2],kind="stable")
        ax.add_collection(LineCollection(c[pairs-1][:,:,:2],colors="#68788f",linewidths=.5,alpha=.4,zorder=1))
        col=np.array(colors)[l-1] if mode=="domain" else cm(norm(q))
        ax.scatter(p[order,0],p[order,1],c=col[order],s=3.5,edgecolors="none",zorder=2)
        ax.scatter(c[:,0],c[:,1],s=18,c="#1b2b43",edgecolors="white",linewidths=.5,zorder=4)
        ax.scatter([0],[0],s=75,c="#d77b1e",marker="D",zorder=5)
        ax.set_xlim(mn[0],mx[0]);ax.set_ylim(mn[1],mx[1]);ax.set_aspect("equal");ax.axis("off")
        ax.set_title(f'{name} | {len(c)} domains | {len(pairs)} face-contact pairs',fontsize=15,loc="left",pad=15)
    fig.suptitle("MD74 / EXP60 | Shared space, scale and viewing direction",fontsize=18,y=.97)
    fig.text(.5,.915,"Expansion 1 | Interface hidden | "+("Uniform color per domain" if mode=="domain" else "POP: common cube-root color scale"),ha="center",color="#52657f")
    if mode=="pop":
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.35,.055,.30,.019]),orientation="horizontal")
        cb.set_ticks([0,.1,.5,1,2,3,vmax]);cb.set_ticklabels(["0","0.1","0.5","1","2","3","4.63"])
        cb.set_label(r"Local POP / $\langle |P|^2\rangle$",fontsize=10)
    else:fig.text(.5,.06,"Domain identities are independent; colors do not encode cross-dataset correspondence.",ha="center",color="#52657f")
    fig.savefig(O/f"comparison_{mode}.png",dpi=300)
    plt.close(fig)
