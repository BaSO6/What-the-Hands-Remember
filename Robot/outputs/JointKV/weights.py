"""Retrieve public OpenVLA files pinned by the E1 manifest. No model code executed here."""
import argparse,concurrent.futures as cf,hashlib,json,os,time,threading
from pathlib import Path
import requests
from urllib.parse import quote
ap=argparse.ArgumentParser()
ap.add_argument('directory',type=Path)
ap.add_argument('--threads',type=int,default=10)
ap.add_argument('--chunk',type=int,default=32)
ap.add_argument('--offline',action='store_true')
args=ap.parse_args()
root=args.directory
spec=(Path('cpplus/inputs/E1_environment.json')).read_bytes()
assert hashlib.sha256(spec).hexdigest()=='d64877142b53a70390df8d4237bb874ca57a91237b133ff8b5ba899d2358c749'
meta=json.loads(spec)
t0=time.monotonic()
files={}
for k,v in meta['assets'].items():
    group='code' if 'openvla-code/' in k else 'model'
    f=root/group/Path(k).name
    f.parent.mkdir(parents=True,exist_ok=True)
    files[f]=v
def check(f):
    sha=hashlib.sha256()
    if not f.exists() or f.stat().st_size!=files[f]['bytes']:return False
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(8<<20),b''):sha.update(b)
    return sha.hexdigest()==files[f]['sha256']
local=threading.local()
def get(todo):
    f,l,r=todo
    length=r-l
    weight=f.suffix=='.safetensors'
    if not hasattr(local,'s'):local.s=requests.Session()
    base='openvla/openvla-7b-finetuned-libero-10/resolve/'+meta['config']['model_revision'] if f.parent.name=='model' else 'openvla/openvla-7b/raw/main'
    url='https://huggingface.co/'+base+'/'+quote(f.name)
    dest=f.with_suffix('.block'+str(l)) if weight else f
    if weight and dest.exists() and dest.stat().st_size==length:return length
    for trial in range(6):
        try:
            if length==0:
                dest.write_bytes(b'')
                return 0
            headers={'Range':f'bytes={l}-{r-1}'} if weight else {}
            with local.s.get(url,headers=headers,timeout=(20,75),stream=True) as res:
                if res.status_code not in (200,206):raise ValueError('http '+str(res.status_code))
                if weight and res.headers.get('content-range','').lower()!=f"bytes {l}-{r-1}/{files[f]['bytes']}":
                    raise ValueError('range '+str(res.headers.get('content-range')))
                tmp=dest.with_name(dest.name+'.tmp')
                n=0
                with tmp.open('wb') as stream:
                    for b in res.iter_content(512*1024):
                        n+=len(b)
                        if n>length:raise ValueError('overflow')
                        stream.write(b)
                if n!=length:raise ValueError('length '+str(n))
                tmp.replace(dest)
                return n
        except Exception as e:
            print('retry',f.name,l,trial,type(e).__name__,str(e)[:100] if type(e)==ValueError else '',flush=True)
            time.sleep(1+trial*2)
    raise RuntimeError(f'{f.name} {l}')
chunk=args.chunk*2**20
pending=[]
for f in files:
    if check(f):continue
    if args.offline:raise ValueError(f)
    n=files[f]['bytes']
    if f.suffix!='.safetensors':pending.append((f,0,n))
for f in files:
    if f.suffix=='.safetensors' and not f.exists():
        n=files[f]['bytes']
        pending.extend((f,l,min(l+chunk,n)) for l in range(0,n,chunk))
with cf.ThreadPoolExecutor(max_workers=args.threads) as pool:
    active=[pool.submit(get,x) for x in pending]
    done=0
    for i,p in enumerate(cf.as_completed(active)):
        done+=p.result()
        if i%6==0:print('blocks',i+1,'/',len(active),'MB',done//10**6,'MB/s',round(done/(time.monotonic()-t0)/1e6,2),flush=True)
for f,s in files.items():
    if f.suffix=='.safetensors' and not f.exists():
        blocks=[f.with_suffix('.block'+str(l)) for l in range(0,s['bytes'],chunk)]
        tmp=f.with_suffix('.assembled')
        with tmp.open('wb') as dst:
            for b in blocks:dst.write(b.read_bytes())
        tmp.replace(f)
        if not check(f):raise ValueError(f)
        for b in blocks:b.unlink()
    elif not check(f):raise ValueError(f)
    print('verified',f.name,flush=True)
