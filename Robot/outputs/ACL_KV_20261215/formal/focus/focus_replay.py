"""Temporary isolated replay with only raw archives, Python and NumPy. Check every release CSV cell."""
import tempfile,os,sys,subprocess,zipfile,hashlib,csv
from pathlib import Path
arc=Path('../../outputs/ACL_KV_20261215/formal').resolve()
with tempfile.TemporaryDirectory(prefix='recheck_',dir='formal') as tmp:
    base=Path(tmp).resolve()
    w=base/'work'/'acl_kv_20261215';w.mkdir(parents=True)
    for f,manifest in [('closed_raw','files.sha'),('first_frame','contents.sha')]:
        zpath=arc/(f+'.zip')
        h=hashlib.sha256()
        with zpath.open('rb') as src:
            for part in iter(lambda:src.read(1<<20),b''):h.update(part)
        assert h.hexdigest()==(arc/(f+'.sha')).read_text().split()[0]
        with zipfile.ZipFile(zpath) as z:
            n=0
            for line in z.read(manifest).decode().splitlines():
                he,path=line.split('  ',1)
                if f=='first_frame' and not path.startswith(('formal/forensics/scene/','formal/forensics/panel/')):continue
                b=z.read(path)
                assert hashlib.sha256(b).hexdigest()==he
                dst=(w/path).resolve()
                assert w in dst.parents and not dst.exists()
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.write_bytes(b)
                n+=1
            print(f,n,flush=True)
    for name in ['focus_score','focus_diagnose','focus_effects']:
        subprocess.run([sys.executable,'-W','error::RuntimeWarning','formal/'+name+'.py'],cwd=w,check=True)
    out=base/'outputs'/'ACL_KV_20261215'/'formal'/'focus'
    results=sorted(out.glob('*.csv'))
    assert len(results)==11
    for f in results:
        assert f.read_bytes()==(arc/'focus'/f.name).read_bytes(),f.name
        print(f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
    print('Verified 11 outputs byte for byte.',flush=True)
