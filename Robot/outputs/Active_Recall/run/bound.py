"""Post-test ceiling with privileged payoff tables but no current world ID.
A separate ideal policy at each ID is allowed, so the bound applies even when two
physical checkpoints share a memory. Counts and reward mass are in tenths.
"""
from exscore import e, h, mask, goal, wt, SG, Z, Path, np, json, sys, sql, nread
from collections import Counter
from fractions import Fraction
def exact():
    # Separate tables for each known question and physical scenario.
    pay=np.stack([e[h,mask,j,goal] for j in range(6)],-1).astype(int)
    mass=np.rint(10*wt).astype(int)
    assert np.allclose(mass/10,wt)
    r=mass[...,None]*pay
    best=r.max(-1)
    full=best.sum(-1)
    base=r.sum(-2).max(-1)
    reward=[base];cost=[np.zeros_like(base)]
    for j in range(3):
        bit=SG[64:,None,None,:,j]
        one=0;extra=0
        for v in [0,1]:
            m=mass*(bit==v)
            one+=((bit==v)[...,None]*r).sum(-2).max(-1)
            extra+=((m>0).sum(-1)==2)*m.sum(-1)
        split=(mass*bit).sum(-1)
        valid=(split>0)&(split<10)
        reward.extend([one,np.where(valid,full,base)])
        cost.extend([np.full_like(base,10),np.broadcast_to(10+extra,base.shape)])
    arr=np.stack([np.stack(cost,-1),np.stack(reward,-1)],-1).reshape(-1,14)
    ticks=len(arr)*10
    edges=Counter()
    for pts,n in Counter(map(tuple,arr)).items():
        hull=[]
        for x,y in sorted(set(zip(map(int,pts[::2]),map(int,pts[1::2]))),key=lambda a:(a[0],-a[1])):
            if hull and (hull[-1][0]==x or y<=hull[-1][1]): continue
            while len(hull)>1:
                a,b=hull[-2];c,d=hull[-1]
                if (d-b)*(x-c)>(c-a)*(y-d): break
                hull.pop()
            hull.append((x,y))
        for (x,y),(u,v) in zip(hull,hull[1:]):
            edges[Fraction(v-y,u-x)]+=n*(u-x)
    X,Y=0,int(base.sum())
    points=[[0.,Y/ticks]]
    for slope,c in sorted(edges.items(),reverse=True):
        X+=c;Y+=c*slope
        assert Y.denominator==1
        points.append([X/ticks,float(Y/ticks)])
        # Independent dual bound at every price breakpoint.
        a,b=slope.numerator,slope.denominator
        assert int((b*arr[:,1::2]-a*arr[:,::2]).max(1).sum())==Y*b-X*a
    assert Y==int(full.sum())
    x,y=np.array(points).T
    reports=json.loads((Z/'report.json').read_text())
    refs={};events={}
    for m in ('gemma','qwen'):
        refs[m]={}
        for k,z in reports[m]['summary'].items():
            assert z['success']<=np.interp(z['reads'],x,y)+1e-12
            if k not in ('raw_prompt','fit_prompt','hard_fit_prompt','hard_fit_risk'):continue
            t=z['reads']*.5;ub=np.interp(t,x,y);need=np.interp(z['success'],y,x)
            refs[m][k]=dict(half=t,ceiling=ub,target=z['success'],slack_pp=100*(ub-z['success']),min_cost=need,max_save_pct=100*(1-need/z['reads']))
        f=np.load(Z/m/'decisions.npz')
        def wins(k):return e[h,mask,f[k+'_a'][64:],goal].astype(int)
        orig=wins('raw_prompt');strong=wins('fit_prompt');ours=wins('fit_budget')
        count=nread(f['fit_budget_p'][64:])
        events[m]=dict(language_pp=100*sql(strong-orig).mean(),observation_pp=100*sql(ours-strong).mean(),
            saved_by_n=[100*sql((count==i)&(ours>strong)).mean()for i in range(3)],
            lost_by_n=[100*sql((count==i)&(ours<strong)).mean()for i in range(3)])
    return dict(frontier=points,comparisons=refs,decomposition=events)
if __name__=='__main__':
    d=exact()
    p=Z/'oracle.json'
    if '--verify' in sys.argv:
        from check_platform import compare
        assert compare(json.loads(p.read_text()),d)<1e-10
    else:
        with p.open('x')as out:json.dump(d,out,indent=1)
    print(json.dumps(d,indent=1))
