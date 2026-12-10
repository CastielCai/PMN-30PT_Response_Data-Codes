"""Run the bundled scientific scripts with their original relative-file layout.

Only src and input are read. Generated work files are temporary; selected
scientific results are copied to output. File paths in workflow.json are local.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def run(here):
    here=Path(here).resolve()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--matlab',default='matlab',help='MATLAB executable; only used for MD postprocessing')
    ap.add_argument('--check-inputs',action='store_true',help='Verify all packaged inputs without running the analysis')
    a=ap.parse_args()
    spec=json.loads((here/'src/workflow.json').read_text('utf-8'))
    for row in spec['files']:
        p=here/row['file']
        if not p.is_file() or sha(p)!=row['sha256']:
            raise RuntimeError('Missing or changed package file: '+row['file'])
    if a.check_inputs:
        print('Verified',len(spec['files']),'input and source files');return
    out=here/'output';out.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    started=time.time();counts={};records=[]
    # Short temporary paths also allow MATLAB and native libraries to handle
    # long installation paths. No file outside this temporary folder is changed.
    with tempfile.TemporaryDirectory(prefix='response_dc_') as temp:
        work=Path(temp)
        for row in spec['files']:
            dest=work/row['target'];dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(here/row['file'],dest)
        if spec.get('md_preprocess'):
            import numpy as np,tifffile
            data=np.load(work/'pmnpt.npy',mmap_mode='r');assert data.shape==(2501,100000,3)
            avg=np.zeros(data.shape[1:],dtype=np.float64)
            for frame in data[-1000:]:avg+=frame
            avg/=1000
            dest=work/'pipeline/01_extract_polar/extract_tiff';dest.mkdir(parents=True,exist_ok=True)
            tifffile.imwrite(dest/'pmnpt_polar.tiff',avg)
            ref=tifffile.imread(work/'reference_average.tiff')
            assert np.max(np.abs(avg-ref))<1e-12
            del frame
            data._mmap.close()
            del data
            prefs=work/'matlab_preferences';prefs.mkdir();env['MATLAB_PREFDIR']=str(prefs)
        with (out/'run.log').open('w',encoding='utf-8') as log:
            for index,args in enumerate(spec['commands'],1):
                if args[0]=='MATLAB':
                    entry=str(work/args[1]).replace("'","''")
                    cmd=[a.matlab,'-batch',f"run('{entry}');"]
                else:
                    cmd=[sys.executable,str(work/args[0])]+[v.replace('{work}',str(work)) for v in args[1:]]
                print('Stage',index,'of',len(spec['commands']),Path(args[-1] if args[0]=='MATLAB' else args[0]).name,flush=True)
                t=time.time()
                code=subprocess.call(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
                log.flush();records.append({'stage':index,'entry':args[0],'exit_code':code,'seconds':round(time.time()-t,2)})
                if code:
                    (out/'verification.json').write_text(json.dumps({'passed':False,'stages':records},indent=2),'utf-8')
                    raise RuntimeError('Analysis stopped; see output/run.log')
        for item in spec['collect']:
            sources=sorted(work.glob(item['pattern']))
            sources=[p for p in sources if p.is_file() and p.suffix.lower() not in ['.pyc']]
            if not sources:raise RuntimeError('Missing scientific result: '+item['pattern'])
            for source in sources:
                name=item.get('name',source.name)
                dest=out/item.get('folder','')/name;dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,dest)
            counts[item['pattern']]=len(sources)
        checks=[]
        for item in spec.get('numeric_checks',[]):
            import numpy as np
            source=work/item['result'];reference=work/item['reference']
            if item['kind']=='npz':
                x=np.load(source);y=np.load(reference)
                for key in item['keys']:np.testing.assert_allclose(x[key],y[key],rtol=item.get('rtol',1e-10),atol=item.get('atol',1e-10),equal_nan=True)
            checks.append(item['result'])
    (out/'verification.json').write_text(json.dumps({'passed':True,'stages':records,'result_files':counts,'numeric_checks':checks,'seconds':round(time.time()-started,2)},indent=2),'utf-8')
    print('Complete:',out,flush=True)
