import sys,random,hashlib,json
from pathlib import Path
import pyarrow.parquet as pq
d=Path('external/confirm')
x=pq.read_table(sys.argv[1])
ix=list(range(1000));random.Random(264118).shuffle(ix);ix=ix[360:720]
r0=json.loads(Path('external/flickr/meta.json').read_text())
h={a[k+'_sha']for a in r0 for k in 'abx'}
rows=[]
for j in range(120):
    ids=ix[3*j:3*j+3];r={'id':j,'ix':ids}
    for u,i in zip('abx',ids):
        q=x['image'][i].as_py()['bytes']
        sha=hashlib.sha256(q).hexdigest();assert sha not in h;h.add(sha)
        r[u]='%03d_%s.jpg'%(j,u);r[u+'_sha']=sha
        (d/r[u]).write_bytes(q)
        if u!='x':r[u+'_text']=x['caption_0'][i].as_py()
    rows.append(r)
assert len(h)==720
(d/'meta.json').write_text(json.dumps(rows,indent=1))
