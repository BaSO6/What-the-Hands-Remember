"""Read-only / offline. Requires Python >=3.10 and NumPy. Run after unpacking, without -O."""
from pathlib import Path
import importlib.util,tempfile,shutil,sys,subprocess,json,hashlib,csv,os,math
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'run'))
from held_results import ROOT,HELD,sha,read
from latch_results import lock,tab
def verify_shapes():
    lock(HELD/'locked.txt',1)
    ids={r['initial_sha256']for r in tab(root/'panda/dev/calibration.csv')}
    for n in [800,400,256]:
        data=ROOT/'panda'
        cal=tab(data/f'public{n}/calibration.csv');scenes={}
        for r in cal:
            h=r['initial_sha256'];assert h not in ids;ids.add(h)
            scenes[r['block'],r['local_scene']]=r
        true={}
        for b in sorted({s['block']for s in cal}):
            d=data/b
            assert sha(d/'sealed.sha256')==read(d/'READY.json')['sealed']
            for line in (d/'sealed.sha256').read_text().splitlines():
                h,x=line.split('  ',1);assert sha(d/x)==h,x
            run=d/'private/run'
            subprocess.run([sys.executable,'-B',str(root/'panda/verify.py'),str(run)],check=True)
            for r in tab(run/'branches.csv'):
                key=(b,r['scene'])
                assert scenes[key]['initial_sha256']==r['initial_sha256']
                t=dict(r,block=b,local_scene=r['scene'],scene=scenes[key]['scene'])
                true[t['scene'],t['action']]=t
        ep=tab(data/f'endpoints{n}.csv')
        assert len(true)==len(ep)==2*n and true=={(x['scene'],x['action']):x for x in ep}
    assert len(ids)==1496
    print('PASS | 1496 unique states including development. Physical results and checksums verified.',flush=True)
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[x],b[x])for x in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y)for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-11)
    return a==b
def scores():
    with tempfile.TemporaryDirectory() as dest:
        d=Path(dest);(d/'experiments').mkdir()
        shutil.copytree(root/'run',d/'run')
        for target in [root/'panda',ROOT/'out',ROOT/'panda']:
            (d/target.relative_to(root)).symlink_to(target,target_is_directory=True)
        for name in ['dev_results','held_results','direction_results','latch_results','position_results','robustness']:
            p=subprocess.run([sys.executable,'-B',str(d/'run'/(name+'.py'))],capture_output=True,text=True)
            if p.returncode:print(p.stdout,p.stderr);p.check_returncode()
            f=name+'.json'
            assert same(read(d/'experiments'/f),read(ROOT/f)),name
            print('PASS',f,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    if (root/'SHA256SUMS.txt').exists():
        for line in (root/'SHA256SUMS.txt').read_text().splitlines():
            h,x=line.split('  ',1);assert sha(root/x)==h,x
        print('PASS | File manifest',flush=True)
    verify_shapes();scores()
