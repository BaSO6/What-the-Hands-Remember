"""Independent reconstruction of the counterbalanced preferences and every linked action."""
from pathlib import Path
import json, numpy as np
base=Path(__file__).resolve().parent
def get(s):return json.loads((base/s).read_text())
groups=get('groups.json')['groups'];end=np.load(base/'phys/endpoint.npy')
def center(a):
    u=a-a.mean()
    return u/max(1.e-8,float(np.linalg.norm(u)/2))
for model in ['gemma','qwen']:
    observed=get('decisions.json')[model]
    totals={k:0 for k in observed};n=0
    def load(stage):
        aa={}
        for line in (base/'logits'/f'{stage}_{model}.jsonl').read_text().splitlines():
            v=json.loads(line);kk=tuple(v['id'])
            assert kk not in aa
            aa[kk]=v['scores']
        return aa
    p0=load('p0');p2=load('p2')
    def d(aa,s,n,g,h):
        return np.array([sum(aa[(s,n,g,h,j)][(i-j)%4] for j in range(4))/4 for i in range(4)])
    def inverse(s,g,h):
        return np.array([v[0]-v[1]for v in (p2[(s,'I',g,h,i)] for i in range(4))])
    def first(x):
        return max(range(4),key=lambda i:x[i])
    a0=get('p0.json')[model];a1=get('p1.json')[model];a2=get('p2.json')[model]
    flips=0
    for s in ['rich','last','tail','null']:
        count=0
        for g,ids in enumerate(groups):
            for h in range(8):
                k=first(d(p0,s,'D',g,h))
                success=end[ids[k],ids[h//2]]
                count+=int(success)
                if s=='rich':
                    if h%2==0:old=success
                    else:flips+=int(success!=old)
        assert count==a0[s]['success_count']
    assert flips==a1['all']['pass_to_fail']+a1['all']['fail_to_pass']
    for g,ids in enumerate(groups):
        for h in range(8):
            want={}
            for s in 'ULW':
                a=d(p2,s,'D',g,h); b=d(p2,s,'F',g,h)
                u=d(p2,s,'D',g,8)
                q=inverse(s,g,h);v=inverse(s,g,8)
                want[s+'-direct']=first(a)
                want[s+'-prompt2']=first(b)
                want[s+'-ensemble']=first(center(a)+center(b))
                if s=='L':continue
                for i in range(2):
                    for j in range(2):
                        term=center(a-u*j/2)
                        if i:term+=center(q-v*j/2)
                        want[s+str(i)+str(j)]=first(term)
                want[s+'-wrongA']=first(center(a-u[[3,0,1,2]]/2)+center(q-v[[3,0,1,2]]/2))
                want[s+'-wrongLink']=(want[s+'11']+1)%4
            assert set(want)==set(observed)
            for method,j in want.items():
                assert j==observed[method][g][h],(g,h,method)
                totals[method]+=int(end[ids[j],ids[h//2]])
                n+=1
    assert all(totals[k]==a2['methods'][k]['success_count']for k in totals)
    print('PASS independent verification',model,'P0, P1, P2',n,'P2 action selections')
