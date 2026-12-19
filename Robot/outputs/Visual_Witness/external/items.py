from pathlib import Path
from PIL import Image,ImageOps
import hashlib,json,sys
from functools import lru_cache
from itertools import product
D=Path('external')
def load(dataset):return json.loads((D/dataset/'meta.json').read_text())
@lru_cache(None)
def photo(p):
    im=Image.open(p).convert('RGB')
    if max(im.size)>224:im=ImageOps.pad(im,(224,224),method=Image.Resampling.LANCZOS,color=(128,128,128))
    return im
def sample(dataset,r,y,rev,pos):
    order=list('ba'if rev else 'ab')
    names=['Candidate 1.\n','\nCandidate 2.\n']
    if pos!=2:
        place=0 if pos==0 else 2
        order.insert(place,'x')
        names.insert(place,'\nUnrelated record. Ignore this picture.\n')
    imgs=[photo(D/dataset/r[k])for k in order]
    if dataset=='libero':
        text='\nThe two candidates are from one demonstration of the instruction "'+r['instruction']+'". They may be shown in either order. Which candidate frame occurred '+['earlier','later'][y]+' in the demonstration? Reply with only the digit 1 or 2.'
    else:
        text='\nWhich of the two candidates is the photograph described by this caption? "'+r['ab'[y]+'_text']+'" Reply with only the digit 1 or 2.'
    return imgs,names,text
def requests(dataset):
    for pos in [2,0,1]:
        for r in load(dataset):
            for y,rev in product(range(2),repeat=2):
                yield (r['id'],y,rev,pos),sample(dataset,r,y,rev,pos)
def hashes():
    names=[D/'items.py',D/'PROTOCOL.md',D/'probe.py',D/'flickr.py',Path('base/engine_h.py')]
    for dataset in ['flickr','libero']:
        names.append(D/dataset/'meta.json')
        for r in load(dataset):names.extend(D/dataset/r[k]for k in 'abx')
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in names}
if __name__=='__main__':
    h=hashes()
    out=D/'language.lock'
    if '--verify' in sys.argv:assert h==json.loads(out.read_text())
    else:
        with out.open('x')as f:json.dump(h,f,indent=1)
    print(len(h),hashlib.sha256(out.read_bytes()).hexdigest())
