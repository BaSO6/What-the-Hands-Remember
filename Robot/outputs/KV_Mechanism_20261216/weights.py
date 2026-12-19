"""Fetch large LFS blobs in resumable range requests, pinned by LFS SHA256."""
import os,concurrent.futures as cf,sys,subprocess,time,json,shutil
from pathlib import Path
ns={}
exec(Path("fetch.py").read_text().split('bad=[]')[0],ns)
tag=ns['tag']
def segment(job):
    x,p,start,end=job
    t=p.with_name(p.name+'.chunk_'+str(start))
    for i in range(18):
        size=t.stat().st_size if t.exists() else 0
        if size==end-start:return t
        assert size<end-start
        rel=ns['repo']+'/resolve/'+ns['d']['sha']+'/'+x['rfilename']
        url=('https://www.modelscope.cn/models/'+rel.replace('/main/','/master/') if tag=='qwen' and i%3!=2 else ('https://aifasthub.com/' if tag=='vla' and i%2==0 else 'https://hf-mirror.com/')+rel)
        tmp=t.with_suffix(t.suffix+'.tmp')
        cmd=['curl','--speed-limit','16384','--speed-time','45','--connect-timeout','18','--max-time','320','--max-filesize',str(end-start-size),'-r',f'{start+size}-{end-1}','-sSfL','-w','%{http_code}','-o',str(tmp),url]
        if False and not (Path('run/dynamic.checked.json').exists() and Path('run/static.checked.json').exists()):
            cmd[1:1]=['--limit-rate','760K']
        rc=subprocess.run(cmd,capture_output=True)
        if rc.stdout==b'206' and tmp.exists():
            with t.open('ab') as a,tmp.open('rb') as b:shutil.copyfileobj(b,a,2**20)
            tmp.unlink()
            if t.stat().st_size==end-start:return t
        print(time.ctime(),p,start,'retry',i,rc.stdout,rc.stderr[:90],flush=True)
        time.sleep(65 if rc.stdout==b'429' else min(20,i+1))
    raise RuntimeError(t)
jobs=[];targets=[]
for x in ns['files']:
    p=Path('data')/tag/x['rfilename']
    if ns['valid'](p,x):continue
    if not str(p).endswith(".safetensors"):ns['one'](x);continue
    t=p.with_suffix(".safetensors.part");base=t.stat().st_size if t.exists() else 0
    targets.append((x,p,t))
    for start in range(base,x['size'],192*2**20):jobs.append((x,p,start,min(start+192*2**20,x['size'])))
with cf.ThreadPoolExecutor(int(sys.argv[2])) as pool:
    results={pool.submit(segment,j):j for j in jobs}
    for i,ft in enumerate(cf.as_completed(results),1):print(time.ctime(),i,len(jobs),ft.result(),flush=True)
for x,p,t in targets:
    with t.open('ab') as a:
        for j in jobs:
            if j[1]!=p:continue
            seg=segment(j)
            assert j[2]==a.tell()
            with seg.open('rb') as f:shutil.copyfileobj(f,a,8*2**20)
            seg.unlink()
    if not ns['valid'](t,x):raise RuntimeError(p)
    t.rename(p)
