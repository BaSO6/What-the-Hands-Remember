"""Read-only archive verification on macOS/Linux with Python 3.10+ and NumPy."""
from pathlib import Path
import os,tempfile,sys,subprocess,json,hashlib,shutil,csv,math
base=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_file(path,top):
    for line in path.read_text().splitlines():
        h,f=line.split('  ',1);assert sha(top/f)==h,f
def table(p):
    with p.open()as f:return list(csv.DictReader(f))
def run(c,root):
    res=subprocess.run([sys.executable,'-B']+c.split(),cwd=root,capture_output=True,text=True,
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    if res.returncode:
        print(res.stdout,res.stderr);res.check_returncode()
    print('PASS',c,flush=True)
def physics():
    P=base/'panda';seen=set()
    for old in ['dev','public800','public400','public256']:
        seen.update(x['initial_sha256'] for x in table(P/old/'calibration.csv'))
    assert len(seen)==1496
    check_file(P/'frozen.sha256',P)
    for n in (320,288):
        public=P/f'public{n}'
        metadata=table(public/'calibration.csv')
        assert len(metadata)==n
        for j,x in enumerate(metadata):
            assert x['initial_sha256']not in seen and int(x['scene'])==j
            seen.add(x['initial_sha256'])
            assert sha(public/'frames'/f'{j:03d}.png')==x['frame_sha256']
        mapping={(x['block'],x['local_scene']):x['scene']for x in metadata};ep={}
        for name in sorted({x['block']for x in metadata}):
            block=P/name
            assert sha(block/'sealed.sha256')==json.loads((block/'READY.json').read_text())['sealed']
            check_file(block/'sealed.sha256',block)
            run(f'panda/verify.py panda/{name}/private/run',base)
            for row in table(block/'private/run/branches.csv'):
                j=mapping[name,row['scene']]
                ep[j,row['action']]=dict(row,scene=j,local_scene=row['scene'],block=name)
        merged=table(P/f'endpoints{n}.csv')
        assert ep=={(x['scene'],x['action']):x for x in merged}and len(ep)==len(merged)==n*2
    assert len(seen)==2104
def compare(a,b):
    if type(a)==dict:return a.keys()==b.keys()and all(compare(a[k],b[k])for k in a)
    if type(a)==list:return len(a)==len(b)and all(compare(x,y)for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11)
    return a==b
def audits():
    with tempfile.TemporaryDirectory()as td:
        root=Path(td)
        for k in ['prior','panda','out']:(root/k).symlink_to((base/k).resolve(),target_is_directory=True)
        outputs=['results/metrics.json','rep/metrics.json','results/patch_results.json','results/follow.json',
                 'results/attribution.json','results/witness.json','rep/witness.json','results/risks.csv','results/field_contributions.csv']
        for k in ['run','results','rep']:shutil.copytree(base/k,root/k)
        for x in outputs:(root/x).unlink()
        for cmd in ['score.py results','score.py rep','patch_results.py','attribution.py --experiments prior --results results',
                  'witness.py','rep_witness.py','risk.py','follow.py','decomposition.py']:
            run('run/'+cmd,root)
        for k in outputs:
            if k.endswith('csv'):assert (root/k).read_text()==(base/k).read_text(),k
            else:assert compare(json.loads((root/k).read_text()),json.loads((base/k).read_text())),k
    print('PASS | 608 independent starts, 1216 branches, all numerical summaries')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not run with -O')
    if (base/'SHA256SUMS.txt').exists():check_file(base/'SHA256SUMS.txt',base)
    physics();audits()
