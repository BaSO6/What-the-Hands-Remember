"""Fetch the official DROID 100 TFDS release and check each exact GCS object."""
from pathlib import Path
import urllib.request as url,json,hashlib,os,base64,concurrent.futures,time
PREFIX='robotics/droid_100/1.0.0/'
BASE='https://storage.googleapis.com/gresearch/'
LIST='https://storage.googleapis.com/storage/v1/b/gresearch/o?prefix='+PREFIX+'&maxResults=100'
def get(uri):
    with url.urlopen(uri,timeout=60) as f:return f.read()
def load():
    m=Path('gcs.json')
    if not m.exists(): m.write_bytes(get(LIST))
    rows=json.loads(m.read_bytes())['items']
    table={x['name'][len(PREFIX):]:x for x in rows}
    names=['dataset_info.json','features.json']+['r2d2_faceblur-train.tfrecord-%05d-of-00031'%i for i in range(31)]
    assert set(names).issubset(table)
    return [table[n] for n in names]
def valid(path,r):
    if not path.exists() or path.stat().st_size!=int(r['size']):return False
    md=hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20), b''):md.update(chunk)
    return base64.b64encode(md.digest()).decode()==r['md5Hash']
def fetch(r):
    n=r['name'][len(PREFIX):];target=Path(n) if n.endswith('.json') else Path('raw')/n
    tmp=target.with_suffix(target.suffix+'.part')
    if valid(target,r):return target
    assert not target.exists()
    for run in range(5):
        try:
            with url.urlopen(BASE+r['name']+'?generation='+r['generation'],timeout=80) as f, tmp.open('wb') as out:
                for b in iter(lambda:f.read(1<<20),b''):out.write(b)
            assert valid(tmp,r)
            os.replace(tmp,target)
            print('verified',target,r['size'],flush=True);return target
        except Exception as e:
            print('retry',n,str(e),flush=True);time.sleep(1+2*run)
    raise RuntimeError(str(target))
if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    z=load()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex: result=list(ex.map(fetch,z))
    m=json.loads(Path('dataset_info.json').read_text())['splits'][0]
    assert sum(int(v['size']) for v in z[2:])==int(m['numBytes'])
    assert sum(map(int,m['shardLengths']))==100
    Path('RAW_SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in result))
    print('VERIFIED RAW',len(result)-2,m['numBytes'])
