from engine_h import Engine
from prompts import *
from reader import query_role,EXT,L
from PIL import Image
import sys
def examples():
    for i in [*range(16),*range(64,96)]:
        for k in range(8):
            for v in range(5):
                for d in ([0] if v<3 else [1,2]):
                    yield i,k,v,d
T0='Inspect this fixed close-up of one cup. Is the CENTER of its open rim to the left or the right of the image center? Ignore the handle and any cut-off objects at the edge. Answer A for left or B for right.'
T1='Look at the centers of the two main cup openings. Their nominal centers are 27% and 73% of the image width from the left. Each center can be near its nominal position or about 21% of the image width further left or right. A tied pair of cameras has an unknown shift. Return the two apparent offsets in cup order. Choose one letter. A = both centered. B = both shifted left. C = both shifted right. D = left cup shifted left, right cup centered. E = left centered, right shifted left. F = left shifted right, right centered. G = left centered, right shifted right.'
def pictures(e,p):
    f=p/'rgb.jsonl';seen=set(tuple(json.loads(s)['id'])for s in f.read_text().splitlines())if f.exists() else set()
    def batch(rows,v):
        opts=options('AB'if v<3 else 'ABCDEFG')
        ids=[e.t.encode(a,add_special_tokens=False)for a in opts]
        assert all(len(x)==1 for x in ids)
        e.ids=[x[0] for x in ids]
        ims=[Image.open('rgb/%03d/%d_%d_%d.jpg'%x).convert('RGB')for x in rows]
        ans=e.run([([im],T0 if v<3 else T1)for im in ims],'rgb',24)
        with f.open('a')as out:
            for x,r in zip(rows,ans):
                out.write(json.dumps(dict(id=x,scores=r.pop('lr_logits'),tokens=opts,**r))+'\n')
    for v in range(5):
        todos=[r for r in examples()if r[2]==v and r not in seen]
        for j in range(0,len(todos),96):batch(todos[j:j+96],v)
        print('view',v,len(todos),flush=True)
if __name__=='__main__':
    m=sys.argv[1];e=Engine(m);p=Path('results')/m;p.mkdir(exist_ok=True,parents=True)
    (p/'info.json').write_text(json.dumps(e.info))
    run_bank(e,p/'roles.jsonl',[query_role(t,c,k)[0]for t in L for c in EXT for k in range(4)],options('ABCD'))
    run_bank(e,p/'plan.jsonl',prompts(),options('ABCDE'),batch=36)
    pictures(e,p)
    print('COMPLETE',flush=True)
