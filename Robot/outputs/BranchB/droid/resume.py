"""Complete partial public downloads in bounded parallel byte ranges, then verify the original GCS MD5."""
from fetch import *
from collections import deque
def remaining(r):
    dst=Path('raw')/Path(r['name']).name
    if dst.exists():return []
    size=int(r['size']); folder=Path('segments')/dst.name
    folder.mkdir(parents=True,exist_ok=True)
    sources=[Path(str(dst)+k) for k in ['.part','.prefetch']]
    prefix=folder/'prefix'
    if not prefix.exists():
        data=max([f.read_bytes() for f in sources if f.exists()]+[b''],key=len)
        prefix.write_bytes(data)
    start=prefix.stat().st_size
    work=[]
    for pos in range(start,size,4<<20):
        end=min(pos+(4<<20),size)
        seg=folder/('%012d'%pos)
        if not seg.is_file() or seg.stat().st_size!=end-pos: work.append((r,dst,seg,pos,end))
    return work
def grab(arg):
    r,dst,seg,pos,end=arg
    for n in range(5):
        if dst.exists():return
        try:
            req=url.Request(BASE+r['name']+'?generation='+r['generation']+'&alt=media',
                headers={'Range':'bytes=%d-%d'%(pos,end-1)})
            with url.urlopen(req,timeout=18)as f:
                assert f.status==206 and f.getheader('Content-Range')=='bytes %d-%d/%s'%(pos,end-1,r['size'])
                data=f.read()
                assert len(data)==end-pos
            seg.write_bytes(data)
            return
        except Exception as e:print('retry',dst.name[-14:],pos,repr(e),flush=True)
    raise RuntimeError(str(seg))
def finish(r):
    dst=Path('raw')/Path(r['name']).name
    if dst.exists():return
    folder=Path('segments')/dst.name
    temp=folder/'complete'
    with temp.open('wb')as out:
        for p in [folder/'prefix']+sorted(folder.glob('0*')):out.write(p.read_bytes())
    assert valid(temp,r)
    if not dst.exists(): os.replace(temp,dst)
    print('RESUMED',dst,flush=True)
def main():
    rs=load()[2:]
    with concurrent.futures.ThreadPoolExecutor(14)as ex:
        jobs=[(r,[ex.submit(grab,arg)for arg in remaining(r)])for r in rs]
        for r,fs in jobs:
            for f in fs:f.result()
            finish(r)
    print('ALL RAW READY')
if __name__=='__main__':main()
