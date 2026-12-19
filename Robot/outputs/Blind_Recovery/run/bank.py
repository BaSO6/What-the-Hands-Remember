import json,time,itertools,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run_bank(e,path,prompts,opts,batch=48):
    path=Path(path);texts=sorted(set(prompts))
    if path.exists():assert not path.stat().st_size or set(json.loads(x)['q']for x in path.read_text().splitlines())<=set(texts)
    seen=set(json.loads(x)['q'] for x in path.read_text().splitlines()) if path.exists() else set()
    todo=sorted(set(texts)-seen,key=lambda x:(len(x),x))
    ids=[e.t.encode(v,add_special_tokens=False)for v in opts]
    assert all(len(x)==1 for x in ids),ids
    prev=e.ids
    try:
        e.ids=[x[0]for x in ids]
        with path.open('a')as f:
            for j in range(0,len(todo),batch):
                b=todo[j:j+batch]
                rr=e.run([([],x)for x in b],'read',batch)
                for text,r in zip(b,rr,strict=True):f.write(json.dumps({'q':text,'scores':r.pop('lr_logits'),'tokens':opts,'ids':e.ids,**r})+'\n')
                f.flush()
                print('progress',path,len(seen)+min(j+batch,len(todo)),len(texts),flush=True)
    finally:e.ids=prev
    print('recorded',path,sha(path))
def bank(path):
    result={}
    for line in Path(path).read_text().splitlines():
        r=json.loads(line);assert r['q']not in result;result[r['q']]=r
    return result
def scores(r):
    return [max(v for v,c in zip(r['scores'],r['tokens']) if c.strip()==x)for x in sorted(set(c.strip()for c in r['tokens']))]
def options(s):return list(s) if s.isdigit() else list(s)+[' '+x for x in s]
