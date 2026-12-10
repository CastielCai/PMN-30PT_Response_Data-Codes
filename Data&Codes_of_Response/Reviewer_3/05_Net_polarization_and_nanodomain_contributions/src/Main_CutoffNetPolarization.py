"""Full net-polarization analysis using cutoff_Dcell, with immutable figure versions.
Run this file; each execution creates the next versions/vNNN folder.
"""
from pathlib import Path
import argparse,csv,hashlib,json,shutil
import numpy as np
from scipy.io import loadmat,savemat
from src.net_polarization import make_labels,calculate,erosion_sensitivity
from src.overview_figures import build_figures
from src.domain_polarization_figures import build_domain_figures,domain_marker_sizes,project_directions
from src.cutoff_report import write_report,plot_surface_sensitivity,plot_local_magnitude_distributions

HERE=Path(__file__).resolve().parent
DEFAULT_INPUT=HERE.parent/'input'
ORIGINAL=DEFAULT_INPUT/'original'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input-dir',type=Path,default=DEFAULT_INPUT)
    args=parser.parse_args();source=args.input_dir
    versions=HERE/'versions'
    previous=[int(p.name[1:]) for p in versions.glob('v[0-9]*') if p.is_dir() and p.name[1:].isdigit()]
    version=f'v{max([0]+previous)+1:03d}';out=versions/version
    out.mkdir(parents=True,exist_ok=False)
    for folder in ['output','figures','code/src']:(out/folder).mkdir(parents=True)
    ffile=source/'smoothed_polar_vector.mat';dfile=source/'cutoff_Dcell.mat'
    oldfile=source/'PMN30PT_Domains.mat';baseline=source/'analysis_v1/output/site_data.mat'
    structure_file=ORIGINAL/'input/structureData.mat';original_cutoff=ORIGINAL/'input/cutoff_Dcell.mat'
    field=loadmat(ffile)['field_out'];groups=loadmat(dfile)['cutoff_Dcell'].ravel()
    old_groups=loadmat(oldfile)['cell_Domain'].ravel();data=loadmat(baseline)
    coords=data['Blat_final'].astype(int);structure=loadmat(structure_file)
    np.testing.assert_array_equal(field,data['field_out'])
    np.testing.assert_array_equal(field,structure['use_polar'])
    np.testing.assert_array_equal(coords+1-coords.min(0),structure['use_BLI'])
    assert sha(dfile)==sha(original_cutoff),'The source index provenance requires rechecking.'
    labels=make_labels(groups,len(field));old_labels=make_labels(old_groups,len(field))
    np.testing.assert_array_equal(old_labels,data['Domain_label'].ravel())
    p,g,regions,domains,h=calculate(field,labels,.3079*258)
    old_p,old_g,old_regions,old_domains,old_h=calculate(field,old_labels,.3079*258)
    np.testing.assert_array_equal(p,old_p)
    sensitivity=erosion_sensitivity(p,labels,coords)
    # Site transition accounting retains the supplied IDs, including moves
    # from one old domain to another, instead of assuming a simple cutoff.
    change=dict(old_domain_sites=int(sum(old_labels>0)),new_domain_sites=int(sum(labels>0)),
        retained_same_domain=int(sum((old_labels==labels)&(labels>0))),
        changed_domain=int(sum((old_labels>0)&(labels>0)&(old_labels!=labels))),
        domain_to_interface=int(sum((old_labels>0)&(labels==0))),
        interface_to_domain=int(sum((old_labels==0)&(labels>0))),
        interface_in_both=int(sum((old_labels==0)&(labels==0))))
    assert sum(change[k] for k in ['retained_same_domain','changed_domain','domain_to_interface','interface_to_domain','interface_in_both'])==len(field)
    domain_changes=[]
    for d,old_d in zip(domains,old_domains):
        j=d['domain_id'];a=labels==j;b=old_labels==j
        domain_changes.append(dict(domain_id=j,old_N=int(b.sum()),cutoff_N=int(a.sum()),
            retained=int(sum(a&b)),removed=int(sum(b&~a)),added=int(sum(a&~b)),
            old_net_magnitude=old_d['mean_vector_magnitude'],cutoff_net_magnitude=d['mean_vector_magnitude']))
    sizes=np.array([d['N'] for d in domains]);vectors=np.array([[d['mean_P'+axis] for axis in 'xyz'] for d in domains])
    mag,unit,xy,hemisphere,edges=build_domain_figures(vectors,g['P_net_magnitude'],g['mean_local_magnitude'],
        out/'figures',global_vector=np.array(g['P_net_xyz']),cell_counts=sizes)
    build_figures(out/'figures',g,regions,domains,h)
    plot_surface_sensitivity(sensitivity,out/'figures')
    local_histogram,local_histogram_rows=plot_local_magnitude_distributions(p,labels,out/'figures')
    marker_sizes=domain_marker_sizes(sizes)
    for d,m,u,q,hem,size in zip(domains,mag,unit,xy,hemisphere,marker_sizes):
        d.update(stereographic_X=float(q[0]),stereographic_Y=float(q[1]),hemisphere='upper' if hem>0 else 'lower',
                 marker_size_pt2=float(size),marker_radius_pt=float(np.sqrt(size)/2))
    r2=(xy**2).sum(1)
    reconstructed=np.column_stack((2*xy[:,0]/(1+r2),2*xy[:,1]/(1+r2),hemisphere*(1-r2)/(1+r2)))
    np.testing.assert_allclose(reconstructed,unit,atol=1e-14)
    np.testing.assert_allclose(marker_sizes/sizes,.18,atol=1e-14)
    oldsummary=loadmat(source/'analysis_v1/output/site_data.mat')['P_net'].ravel()
    np.testing.assert_array_equal(np.array(g['P_net_xyz']),oldsummary)
    first_layer_all=next(r['N'] for r in sensitivity if r['eroded_layers']==1 and r['region']=='all')
    surface_counts={}
    for name in ['nanodomain','diffuse_interface']:
        interior=next(r['N'] for r in sensitivity if r['eroded_layers']==1 and r['region']==name)
        total=next(r['N'] for r in regions if r['region']==name)
        surface_counts[name]=dict(surface=total-interior,interior=interior)
    summary=dict(figure_version=version,classification_source='cutoff_Dcell.mat',global_result=g,regions=regions,
        domain_cancellation=h,surface_sensitivity=sensitivity,surface_membership=surface_counts,
        segmentation_changes=change,baseline=dict(regions=old_regions,domain_cancellation=old_h),
        local_magnitude_distribution=local_histogram,
        domain_plots=dict(n_upper=int(sum(hemisphere>0)),n_lower=int(sum(hemisphere<0)),
            min_domain_magnitude=float(mag.min()),max_domain_magnitude=float(mag.max()),
            min_domain_cells=int(sizes.min()),max_domain_cells=int(sizes.max()),
            histogram_edges=edges.tolist(),histogram_counts=np.histogram(mag,edges)[0].tolist(),
            marker_area_scale_pt2_per_cell=.18,legend_unit_cells=[100,500,1000]))
    output=out/'output'
    for name,rows in [('domain_summary.csv',domains),('region_summary.csv',regions),('surface_sensitivity.csv',sensitivity),('membership_comparison.csv',domain_changes)]:
        write_csv(output/name,rows)
    write_csv(output/'local_magnitude_histogram.csv',local_histogram_rows)
    transition=[dict(input_row_1based=i+1,old_domain=int(old_labels[i]),cutoff_domain=int(labels[i])) for i in np.flatnonzero(labels!=old_labels)]
    write_csv(output/'changed_site_labels.csv',transition)
    dump(output/'summary.json',summary)
    savemat(output/'site_data.mat',dict(field_out=field,P_uC_cm2=p,Blat_final=coords,Domain_label=labels[:,None],
        Previous_domain_label=old_labels[:,None],interface_mask=(labels==0)[:,None],pixel_A=.3079,kappa=258,
        P_net=np.array(g['P_net_xyz']),domain_net_P=vectors,domain_N=sizes[:,None],
        domain_stereographic_XY=xy,domain_hemisphere_sign=hemisphere[:,None],
        marker_size_pt2=marker_sizes[:,None]),do_compression=True)
    files=[ffile,dfile,oldfile,baseline,structure_file,original_cutoff,ORIGINAL/'Fr_and_Lr_vs_diatance.m']
    provenance=dict(inputs=[dict(path=str(q),sha256=sha(q)) for q in files],
        index_basis='MATLAB 1-based rows of use_polar and use_BLI; reference analysis code indexes both by cutoff_Dcell.',
        row_order_checks='field_out exactly equals structureData.use_polar and baseline field; shifted integer coordinates equal use_BLI.',
        axes='User-confirmed x=[100], y=[010], z=[001]; no extra rotation, axis permutation or sign change.',
        region_rule='cutoff_Dcell union is nanodomain; its complement among all occupied rows is diffuse interface.',
        conversion='P = field_out * 0.3079 * 258 uC/cm^2; no additional division by three.',
        input_polarization_unchanged=True,equal_cell_volume_assumed=True)
    dump(output/'provenance.json',provenance)
    checks=dict(status='PASS',matlab_crosscheck='pending',n_domains=len(groups),n_sites=len(field),
        valid_nonoverlapping_1based_indices=True,index_coordinate_polarization_alignment=True,
        source_cutoff_file_identical=True,region_vector_closure=True,domain_triangle_inequality=True,
        full_field_net_invariant_to_segmentation=True,stereographic_inverse_check=True,marker_size_mapping_verified=True,
        classification_transition_accounting=True)
    dump(output/'validation.json',checks)
    write_report(out,summary,domains,provenance)
    for path in HERE.glob('*.py'):shutil.copy2(path,out/'code'/path.name)
    for path in HERE.glob('*.m'):shutil.copy2(path,out/'code'/path.name)
    for path in (HERE/'src').glob('*'):
        if path.is_file():shutil.copy2(path,out/'code/src'/path.name)
    (HERE/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=versions/{version}/index.html"><a href="versions/{version}/index.html">cutoff_Dcell 净极化分析 {version}</a>',encoding='utf-8')
    print(json.dumps(dict(output=str(out),summary=summary),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
