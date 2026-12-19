from pathlib import Path
import glob,json,hashlib,time,os,sys,concurrent.futures as cf,urllib.parse as up,subprocess
tag=sys.argv[1]
fname=dict(vla='openvla',pro="ScreenSpot-Pro",sse="ScreenSpot-Efficiency",tars="UI-TARS-1.5-7B",qwen="Qwen3-VL-4B-Instruct")[tag]
d=json.load(open(f"meta/{fname}.blob.json"))
repo=('datasets/' if tag in ('pro','sse') else '')+d['id']
def valid(p,x):
    if not p.exists() or p.stat().st_size!=x['size']:return False
    if 'lfs' in x:
        h=hashlib.sha256();target=x['lfs']['sha256']
    else:
        h=hashlib.sha1(b'blob %d\0'%x['size']);target=x['blobId']
    with p.open('rb') as f:
        while (b:=f.read(8388608)):h.update(b)
    return h.hexdigest()==target
def one(x):
    f=x['rfilename'];p=Path('data')/tag/f
    assert '..' not in Path(f).parts and not f.startswith('/')
    p.parent.mkdir(exist_ok=True,parents=True)
    if valid(p,x):return p
    t=p.with_name(p.name+'.part')
    for i in range(9):
        rev=d['sha'] if i%2 else 'main'
        url=f'https://hf-mirror.com/{repo}/resolve/{rev}/'+up.quote(f)
        if tag=='qwen' and i%3==0 and f.endswith('.safetensors'):url='https://www.modelscope.cn/models/'+repo+'/resolve/master/'+f
        if t.exists() and t.stat().st_size>=x['size']:
            if valid(t,x):t.rename(p);return p
            t.unlink()
        rc=subprocess.run(['curl','-sSfL','--connect-timeout','15','--speed-limit','2048','--speed-time','45','--max-time','1200','-C','-','-o',str(t),url],capture_output=True)
        if valid(t,x):
            t.rename(p);return p
        print('retry',i,f,rc.returncode,rc.stderr[:110],t.stat().st_size if t.exists() else 0,flush=True)
        if rc.returncode==33 and t.exists():t.unlink()
        time.sleep(min(90,2**i))
    raise ValueError(f)
def keep(f):
    if tag=="pro":return f.startswith(('annotations/','images/')) and not f.endswith('.DS_Store')
    if tag=='sse':return f.endswith('.parquet')
    return f.endswith('.safetensors')
files=[x for x in d['siblings'] if keep(x['rfilename'])]
print('start',d['sha'],len(files),sum(x['size'] for x in files),flush=True)
bad=[]
with cf.ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    jobs=[pool.submit(one,x) for x in files]
    for j,f in enumerate(cf.as_completed(jobs),1):
        try:
            a=f.result()
            if tag!='pro' or j%25==0:print(time.ctime(),j,len(files),a,flush=True)
        except Exception as e:print(e,flush=True);bad.append(str(e))
if bad:raise ValueError(bad)
Path('meta/'+tag+'.verified').write_text(json.dumps(dict(repo=repo,revision=d['sha'],files=len(files),bytes=sum(x['size'] for x in files))))
print('verified',flush=True)
