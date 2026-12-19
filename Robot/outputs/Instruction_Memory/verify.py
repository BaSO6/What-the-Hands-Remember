"""Read-only audit of this bundle. All regenerated files go to a temporary copy."""
from pathlib import Path
import sys, tempfile, shutil, subprocess, hashlib, csv, json
root=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def validate():
    if not __debug__: raise RuntimeError('Run without -O. Assertions are required.')
    lines=(root/'SHA256SUMS.txt').read_text().splitlines()
    for line in lines:
        sig,name=line.split('  ',1)
        assert digest(root/name)==sig,name
    print('Verified SHA256 for',len(lines),'files.')
    with tempfile.TemporaryDirectory() as d:
        dest=Path(d)/'data'
        dest.mkdir()
        for sub in ['recovery','transfer','evidence','old_pairs','pilot','physics','study']:
            shutil.copytree(root/sub,dest/sub)
        for cmd in ['evidence/build.py','old_pairs/count.py','transfer/recompute.py','recovery/check.py','physics/cups.py --verify','pilot/panel.py','pilot/metric.py','study/check.py','study/code_control.py','study/shortcut.py','study/balance.py']:
            p=subprocess.run([sys.executable,'-B',*cmd.split()],cwd=dest,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if p.returncode:print(p.stdout);p.check_returncode()
            print('PASS',cmd,flush=True)
        files=['study/shortcut.csv','study/balance.csv','study/code_control.csv','old_pairs/paired.csv','transfer/summary.json','transfer/pairs.csv']
        files.extend(str(p.relative_to(root))for p in (root/'pilot/reference').iterdir()if p.is_file())
        for f in files:
            a,b=root/f,dest/f
            if a.suffix=='.json':assert json.loads(a.read_text())==json.loads(b.read_text()),f
            else:assert a.read_text()==b.read_text(),f
        print('PASS. Matched',len(files),'stored result files. Model training and new foundation-model inference excluded.')
if __name__=='__main__':validate()
