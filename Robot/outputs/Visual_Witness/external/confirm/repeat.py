from pathlib import Path
import json,sys
sys.path.extend(['external','external/third'])
from items import load,photo
from itertools import product
from check import check,D
import time
def requests(letters):
    for pos in (0,1):
        for r in load('confirm'):
            for y,rev in product(range(2),repeat=2):
                order=list('ba'if rev else 'ab');names=['Candidate 1.\n','\nCandidate 2.\n']
                place=0 if pos==0 else 2
                order.insert(place,'x');names.insert(place,'\nUnrelated record. Ignore this picture.\n')
                imgs=[photo(D/r[k])for k in order]
                text='\nWhich of the two candidates is the photograph described by this caption? "'+r['ab'[y]+'_text']+'" Reply with only the digit 1 or 2.'
                if letters:
                    text=text.replace('digit 1 or 2.','letter A or B.')
                    names=[s.replace(' 1.',' A.').replace(' 2.',' B.')for s in names]
                yield (r['id'],y,rev,pos),(imgs,names,text)
def go(m):
    assert check()==json.loads((D/'lock.json').read_text())
    if m=='intern':
        import third_choice as th
    else:
        from probe_alt import make
    st=time.time();bs=12 if m=='intern'else 24
    e=None
    for j,tokens in enumerate(['12','AB']):
        if m=='intern':
            th.CHOICES=tuple(tokens);th.option_ids.cache_clear()
            ids=[x[0] for x in th.option_ids()];print('options',ids,flush=True)
            fn=th.get_interleaved
        else:fn,e=make(m,tokens,e)
        p=D/(m+tokens+'.jsonl')
        done={tuple(json.loads(l)['id'])for l in p.read_text().splitlines()}if p.exists()else set()
        rows=[item for item in requests(j)if item[0] not in done]
        with p.open('a')as f:
            for k in range(0,len(rows),bs):
                part=rows[k:k+bs]
                rec=fn([r[1]for r in part])
                assert len(part)==len(rec)
                for (key,_),(z,raw)in zip(part,rec):f.write(json.dumps(dict(id=key,scores=z,raw=raw))+'\n')
                f.flush()
                if k%192==0:print(m,tokens,k,len(rows),round(time.time()-st,3),flush=True)
        assert len(p.read_text().splitlines())==960
    print('COMPLETE',flush=True)
if __name__=='__main__':go(sys.argv[1])
