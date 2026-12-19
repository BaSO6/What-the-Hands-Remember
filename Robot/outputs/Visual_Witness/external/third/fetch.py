"""Fetch only public non-code assets. Verify HF LFS SHA256 and Git object IDs."""
from pathlib import Path
import sys,json,hashlib,subprocess,concurrent.futures,time,os
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).expanduser().resolve()
root.mkdir(exist_ok=True,parents=True)
meta=json.loads((here/'metadata.json').read_text())
host=sys.argv[2] if len(sys.argv)>2 else 'https://huggingface.co'
base=host + '/OpenGVLab/InternVL3_5-2B-HF/resolve/' + meta['sha'] + '/'
def check(path,item):
    if not path.is_file() or path.stat().st_size!=item['size']:return False
    sha=hashlib.sha256() if 'lfs' in item else hashlib.sha1(('blob %d\0'%item['size']).encode())
    with path.open('rb')as f:
        for data in iter(lambda:f.read(1024*1024),b''):sha.update(data)
    return sha.hexdigest()==(item['lfs']['sha256']if 'lfs' in item else item['blobId'])
def fetch(o):
    item,start,end=o
    n=item['rfilename']
    dest=root/(n+'.range.%d'%start)
    if dest.exists()and dest.stat().st_size==end-start:return
    for j in range(3):
        tmp=dest.with_suffix(dest.suffix+'.tmp')
        cmd=['curl','--fail','-sSL','--connect-timeout','8','--max-time','180','--max-filesize',str(max(end-start,65536)),'-o',str(tmp)]
        if start or end<item['size']:cmd+=['-r','%d-%d'%(start,end-1)]
        proc=subprocess.run(cmd+[base+n])
        if proc.returncode==0 and tmp.stat().st_size==end-start:
            tmp.replace(dest);return
        time.sleep(1)
    raise ValueError(n,start)
items=[x for x in meta['siblings'] if x['rfilename'].endswith(('.txt','.json','.safetensors','.jinja'))]
chunk=32*1024**2
ops=[]
pending=[]
for i in items:
    if check(root/i['rfilename'],i):continue
    pending.append(i)
    ops.extend((i,k,min(k+chunk,i['size']))for k in range(0,i['size'],chunk))
t=time.monotonic()
if not os.environ.get('CHECK_ONLY'):
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool:
        for j,op in enumerate(pool.map(fetch,ops)):
            if j%5==0:print(j,'of',len(ops),'elapsed',round(time.monotonic()-t,2),flush=True)
    for item in pending:
        path=root/item['rfilename']
        tmp=root/(item['rfilename']+'.pending')
        with tmp.open('wb')as out:
            for start in range(0,item['size'],chunk):
                out.write((root/(item['rfilename']+'.range.%d'%start)).read_bytes())
        if not check(tmp,item):raise RuntimeError('Hash mismatch for '+item['rfilename'])
        tmp.replace(path)
        for start in range(0,item['size'],chunk):(root/(item['rfilename']+'.range.%d'%start)).unlink()
for i in items:
    assert check(root/i['rfilename'],i),i['rfilename']
    print('verified',i['rfilename'],i['size'],flush=True)
