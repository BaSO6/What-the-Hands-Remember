"""Additional workers prefetching remaining large shards from the same GCS source."""
from fetch import Path,BASE,url,valid,os,load,concurrent
def run(x):
    target=Path('raw')/Path(x['name']).name
    tmp=Path(str(target)+'.prefetch')
    if target.exists() or Path(str(target)+'.part').exists():return
    try:
        with url.urlopen(BASE+x['name'],timeout=45) as f,tmp.open('wb') as o:
            for b in iter(lambda:f.read(1<<20),b''):
                if target.exists():return
                o.write(b)
        assert valid(tmp,x)
        if not target.exists(): os.replace(tmp,target)
        print('verified',target,flush=True)
    finally:
        if tmp.exists():tmp.unlink()
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(6) as x:
        list(x.map(run,load()[2:][::-1][:7]))
