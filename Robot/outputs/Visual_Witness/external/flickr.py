"""Extract fixed disjoint triples from jxie/flickr8k test. No semantic selection."""
import pyarrow.parquet as pq
import sys,json,random,hashlib
from pathlib import Path
from PIL import Image
from io import BytesIO
p=Path(sys.argv[1])
x=pq.read_table(p)
assert len(x)==1000
d=Path('external/flickr');d.mkdir(exist_ok=True)
ix=list(range(1000));random.Random(264118).shuffle(ix)
meta=[];hashes=set()
for j in range(120):
    ids=ix[3*j:3*j+3];r={'id':j,'ix':ids}
    for u,i in zip("abx",ids):
        q=x['image'][i].as_py()['bytes']
        h=hashlib.sha256(q).hexdigest();assert h not in hashes;hashes.add(h)
        Image.open(BytesIO(q)).verify()
        r[u]='%03d_%s.jpg'%(j,u)
        (d/r[u]).write_bytes(q)
        r[u+'_sha']=h
        if u!='x':r[u+'_text']=x['caption_0'][i].as_py()
    meta.append(r)
(d/'meta.json').write_text(json.dumps(meta,indent=1))
(d/'source.json').write_text(json.dumps(dict(source='https://huggingface.co/datasets/jxie/flickr8k',revision='56f58c967835f7c508d684f36bd7897cca9d7634',file=p.name,original='data/test-00000-of-00001-42a2661d12c73e48.parquet',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),selected=len(meta),seed=264118),indent=2))
