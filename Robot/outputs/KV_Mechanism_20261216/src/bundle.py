"""Create a self-contained analysis archive, excluding model weights and environments."""
import zipfile,hashlib
from pathlib import Path
here=Path.cwd();files={}
def add(p):
 if p.is_file() and '__pycache__' not in str(p) and p.name!='.DS_Store':files[p.relative_to(here.parent).as_posix()]=p
for name in ('scenes','src','results','prismatic','model','meta'):
 for f in (here/name).rglob('*'):add(f)
for ext in ('*.md','*.pdf','*.svg','*.png','*.sha256','*.sh','fetch.py'):
 for f in here.glob(ext):add(f)
for name in ('offline.log','offline2.log','dose.log','env.txt','branch.log','verify_old.log','up','build'):
 add(here/'logs'/name)
for pat in ('by_state/*/probabilities.npz','physics/*/rows.csv'):
 arr=list((here.parent/'G10_Final/new').glob(pat));assert len(arr)==72
 for f in arr:add(f)
add(here.parent/'ACL_KV_20261215/next_results/third_metrics.csv')
assert all((here/i).exists() for i in ('results/dose.json','results/quant.json','results/pairs.json','results/exit.json'))
out=here/'KV_Mechanism_Evidence.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for k,p in sorted(files.items()):z.write(p,k)
 z.writestr('CONTENT.sha256',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+k+'\n' for k,p in sorted(files.items())))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(out,len(files),out.stat().st_size)
