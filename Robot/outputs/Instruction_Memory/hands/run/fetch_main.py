"""Public release download. Verify ModelScope hashes before use. Resume only validated files."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,subprocess,hashlib,sys,os
base='https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/'
filelist=Path('filelist.json')
if not filelist.exists():subprocess.check_call(['curl','-fsSL','--retry','3','https://www.modelscope.cn/api/v1/models/Qwen/Qwen4-35B-A3B/repo/files?Revision=master&Recursive=true','-o',str(filelist)])
files=[i for i in json.loads(filelist.read_text())['Data']['Files'] if i['Type']=='blob']
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(8<<20),b''):h.update(buf)
    return h.hexdigest()
def get(i):
    p=Path('qwen4')/i['Path']
    p.parent.mkdir(parents=True,exist_ok=True)
    n=i['Size']
    assert p.resolve().is_relative_to(Path('qwen4').resolve())
    if p.exists() and p.stat().st_size==n and hashfile(p)==i['Sha256']:return
    tmp=p.with_name(p.name+'.part')
    for _ in range(10):
        if tmp.exists() and tmp.stat().st_size==n:
            if hashfile(tmp)==i['Sha256']:
                tmp.replace(p);print(time.strftime('%T'),p,n,'verified',flush=True);return
            tmp.unlink()
        a=subprocess.run(['curl','-fLSs','--connect-timeout','12','--speed-time','30','--speed-limit','10000','--max-time','500','-C','-','-o',str(tmp),base+i['Path']])
        if a.returncode:time.sleep(2+_)
    raise RuntimeError(p)
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 10) as pool:list(pool.map(get,sorted(files,key=lambda i:i['Size']>50000000)))
print('ALL VERIFIED',len(files),flush=True)
