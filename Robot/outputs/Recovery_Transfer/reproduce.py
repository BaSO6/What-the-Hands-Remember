"""Read-only reproduction using a temporary workspace and the checked-in inputs.

Quick: independent counts and successful branch consistency.
Scores: also repeat the entire paired bootstrap and compare outputs.
Primary: additionally refit core methods without evaluation labels.
All: also refit every control; this is more computationally expensive.
"""
from pathlib import Path
import json,sys,tempfile,subprocess,os,shutil,hashlib,argparse
import numpy as np
from independent_check import manifest,one
from branch_audit import verify

ROOT=Path(__file__).resolve().parent

def copy_in(path,work):
    (work/path).parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(ROOT/path,work/path)

def execute(work,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable,'-B',*args],cwd=work,env=env,check=True)

def compare_predictions(f,t):
    differences={}
    with np.load(f,allow_pickle=False) as a,np.load(t,allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for name in a.files:
            if a[name].dtype.kind=='f':
                differences[name]=float(np.max(np.abs(a[name]-b[name])))
            else:
                count=np.count_nonzero(a[name]!=b[name])
                assert count==0,(name,count)
    print('All discrete choices matched. Largest absolute array differences',differences,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scope',choices=['quick','scores','primary','all'],default='quick')
    opts=ap.parse_args()
    os.chdir(ROOT)
    plan=json.loads((ROOT/'plan.json').read_text())
    for fn in ['FREEZE.sha256','PREDICTIONS.sha256','RESULTS.sha256']:
        manifest(ROOT,fn)
    for tag,n,seed in plan['blocks']:
        report=verify(tag,ROOT/'branches'/(tag+'.npz'))
        assert report['targets']==n*3
        print(tag,report,flush=True)
    summary=one(ROOT,None)
    print(json.dumps(summary,indent=1),flush=True)
    if opts.scope=='quick':return
    with tempfile.TemporaryDirectory(prefix='hands-replay-') as tmp:
        work=Path(tmp)
        for f in ['memory.py','methods.py','action_model.py','baseline.py','predict.py',
                  'verify_prediction.py','instructions.json','data/dev.npz','data/dev_y.npz']:
            copy_in(f,work)
        for tag,n,seed in plan['blocks']:
            copy_in('data/'+tag+'.npz',work)
        if opts.scope=='all':
            for tag,n,seed in plan['blocks']:
                execute(work,'predict.py',tag,'rebuilt')
                compare_predictions(ROOT/'predictions'/(tag+'.npz'),work/'rebuilt'/(tag+'.npz'))
        for tag,n,seed in plan['blocks']:
            copy_in('predictions/'+tag+'.npz',work)
            if opts.scope in ('primary','all'):execute(work,'verify_prediction.py',tag)
        # No evaluation outcomes entered policy work. Add them for frozen scoring now.
        for f in ['evaluate.py','plan.json']:copy_in(f,work)
        for tag,n,seed in plan['excluded']+plan['blocks']:
            for suffix in ['.npz','_y.npz']:copy_in('data/'+tag+suffix,work)
        execute(work,'evaluate.py')
        for line in (ROOT/'RESULTS.sha256').read_text().splitlines():
            want,name=line.split('  ',1)
            assert hashlib.sha256((work/name).read_bytes()).hexdigest()==want,name
        print('All official scoring files reproduced byte-for-byte.')

if __name__=='__main__':main()
