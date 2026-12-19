from design import *
from bank import *
def query(w,abc,t,style):
    # Canonical camera order, reverse row order in a second version, and permute camera labels.
    views=choices(w)
    ordered=list(views)
    if style%2:ordered.reverse()
    mapping={v:'ABCDE'[j] for j,v in enumerate(ordered)}
    order=sorted(w,reverse=bool(style%2))
    def row(i):
        return ' '.join([''.join('LMR'[x+1]for x in obs(i,v))if v>=3 else 'LR'[obs(i,v)[0]]for v in ordered]+['->',str(1+action(i,abc,t)//2)+'LR'[action(i,abc,t)%2]])
    open0='A robot must choose the correct cup AND grasp direction in every possible case. Minimize the mean number of RGB frames until the action is known. Each remaining case is equally likely. A camera costs one frame. Each row shows what each camera would return in that case, then the required action. Identical readings leave those rows indistinguishable. You may choose further cameras based on their readings.\n'
    ends='\n'.join(row(i)for i in order)
    guide='\n'
    if style>=2:
        guide+='For each camera, cases needing another frame, then correct cases if forced to act immediately, then number of unresolved conflicting pairs. Fewer unresolved cases is usually better.\n'
        for v in ordered:
            l,g,k,c=step(w,abc,t,v)
            guide+=f'{mapping[v]} {l} {g} {c}\n'
    return open0+' '.join(mapping.values())+' -> action\n'+ends+guide+'Which camera should you acquire next? Reply with just one of '+' '.join(mapping.values())+'.',ordered
def prompts():
    return sorted(set(query(w,abc,t,s0)[0]for abc in PERMS for t in range(4)for w in nodes(abc,t) if len(choices(w))>1 for s0 in range(4)))
from functools import lru_cache
def predict(m):
    b=bank(Path('results')/m/'plan.jsonl')
    @lru_cache(None)
    def logits(w,abc,t,k):
        txt,order=query(w,abc,t,k)
        z=scores(b[txt])[:len(order)]
        a=sum(z)/len(z);sd=max(.25,(sum((x-a)**2 for x in z)/len(z))**.5)
        return {v:(x-a)/sd for x,v in zip(z,order)}
    @lru_cache(None)
    def pick(w,abc,t,style):
        q=choices(w)
        if len(q)==1:return q[0]
        styles=[(0,1),(2,3),(0,1,2,3)][style]
        return max(q,key=lambda v:sum(logits(w,abc,t,k)[v]for k in styles))
    return pick
