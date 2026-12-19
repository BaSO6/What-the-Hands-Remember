"""Public ModelScope snapshot google/gemma-4-12B-it. CPU only, no credentials."""
import os,hashlib,subprocess,json,concurrent.futures as cf,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
files=json.loads(Path('manifest.json').read_text())['Data']['Files']
url='https://modelscope.cn/models/google/gemma-4-12B-it/resolve/master/'
model=Path('model');model.mkdir(exist_ok=True)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def fetch(name,path,size,start=None):
    if path.exists() and path.stat().st_size==size:return
    tmp=path.with_suffix(path.suffix+'.partial')
    for t in range(15):
        offset=tmp.stat().st_size if start is not None and tmp.exists() else 0
        if offset==size:tmp.replace(path);return
        r=['--range',f'{start+offset}-{start+size-1}'] if start is not None else []
        part=tmp.with_suffix('.download')
        if part.exists():part.unlink()
        out=subprocess.run(['curl','-q','--proto','=https','-fsSL','--connect-timeout','12','--max-time','150','--speed-time','18','--speed-limit','32768','--max-filesize',str(size-offset),*r,'-o',str(part),'-w','%{http_code}',url+name],capture_output=True)
        if part.exists() and ((start is not None and out.stdout==b'206') or (start is None and out.returncode==0 and out.stdout==b'200')) and part.stat().st_size<=size-offset:
            with tmp.open('ab' if offset else 'wb') as buf,part.open('rb')as h:
                for b in iter(lambda:h.read(4*1024**2),b''):buf.write(b)
            part.unlink()
            if tmp.stat().st_size==size:tmp.replace(path);return
        print(name,start,offset,'retry',t,out.stdout,out.returncode,flush=True)
        time.sleep(min(8,2**t))
    raise ValueError((name,start))
def main():
    start_time=time.time()
    sums={}
    for f in sorted(files,key=lambda a:a['Size']):
        name=f['Name'];size=f['Size'];target=model/name
        assert Path(name).name==name and f['Type']=='blob'
        if target.is_file() and target.stat().st_size==size and digest(target)==f['Sha256']:
            sums[name]=f['Sha256'];continue
        if size<64*1024**2:
            fetch(name,target,size)
        else:
            chunks=Path('parts');chunks.mkdir(exist_ok=True)
            stride=128*1024**2
            offsets=list(range(0,size,stride))
            def part(offset):
                path=chunks/f'{offset:012d}'
                fetch(name,path,min(stride,size-offset),offset)
                return path
            tmp=target.with_suffix('.tmp')
            with cf.ThreadPoolExecutor(max_workers=6)as pool,tmp.open('wb')as buf:
                for i,path in enumerate(pool.map(part,offsets)):
                    with path.open('rb')as h:
                        for b in iter(lambda:h.read(8*1024**2),b''):buf.write(b)
                    if i%4==0:print(f'part {i+1}/{len(offsets)}, {buf.tell()/1e9:.2f}GB, {buf.tell()/1e6/(time.time()-start_time):.1f}MB/s',flush=True)
            if digest(tmp)!=f['Sha256']:raise ValueError(('mismatched',name))
            tmp.replace(target)
            for offset in offsets:(chunks/f'{offset:012d}').unlink()
        sums[name]=digest(target)
        if sums[name]!=f['Sha256']:raise ValueError(('mismatch',name))
        print('verified',name,size,flush=True)
    Path('verified.json').write_text(json.dumps(sums,indent=2)+'\n')
    print('PASS',len(sums),'files',flush=True)
if __name__=='__main__':main()
