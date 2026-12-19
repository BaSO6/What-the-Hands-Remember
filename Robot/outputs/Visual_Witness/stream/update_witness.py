"""Exact two-episode sufficiency witness, then replay over untouched image codes and physics."""
from run_online import *
from seal import stream
from check_platform import compare
from fractions import Fraction as F
abc=(0,2,1);task=2
def model(x):
    prior=(2+x*H[7])/16.
    assert np.all(prior[1::2].sum()==.5)
    return prior
def updated(x,bit):
    # Infer a bit of the *first* mask by comparing one paid local view to the old direction.
    # With probability 1/2 retain that earlier mask and with probability 1/2 refresh uniformly.
    return model(x)*((BITS&1)==bit)+1/16
def calculate():
    plans,L,C=front(abc,task)
    def recursive(q,w=ROOT):
        if not unresolved(w,abc,task):return F(0),()
        wt=sum(F(float(q[i%8]))for i in w)/2
        values=[(wt+sum(recursive(q,g)[0]for g in split(w,v).values()),v)for v in options(w)]
        lo=min(x for x,v in values)
        return lo,tuple(v for x,v in values if x==lo)
    assert np.array_equal((model(1)@H)[:7],(model(-1)@H)[:7])
    out={}
    for bit in (0,1):
        d=[]
        for x in (-1,1,0):
            q=updated(x,bit);cost=L@q
            val,j=recursive(q)
            assert val==F(float(cost.min()))
            d.append(dict(parity=x,p=q.tolist(),moments=(q@H).tolist(),optimal=float(val),first=list(j),costs=cost.tolist()))
        assert np.allclose((updated(-1,bit)+updated(1,bit))/2,updated(0,bit))
        gap=d[2]['optimal']-(d[0]['optimal']+d[1]['optimal'])/2
        out[str(bit)]=dict(laws=d,regret=gap)
    assert out['1']['laws'][0]['first']==[3] and out['1']['laws'][1]['first']==[4]
    assert out['1']['regret']==1/32
    # Vary contrast continuously; ties split at epsilon=0.
    for power in range(1,12):
        eps=2.**-power
        assert recursive(updated(-eps,1))[1]==(3,) and recursive(updated(eps,1))[1]==(4,)
    # Each previous frame is read from a real rendered image. Pair each next checkpoint with the
    # previous distinct one. Integrate probabilities of all compatible earlier masks exactly.
    hist=stream(R/'results/memory.bin')
    E=np.load(R/'phys/endpoints.npy')
    cases=[i for i,(_,o)in enumerate(hist)if not any(o)]
    traces=[]
    for i in cases:
        prev=(i-1)%256
        for k in range(8):
            vis=int(a[prev,k,0,0,0]);paid=vis^hist[prev][1][0]
            assert paid==k%2
        for x in (-1,1):
            for bit in (0,1):
                pv=updated(x,bit)
                row=[]
                for known in (True,False):
                    q=pv if known else updated(0,bit)
                    plan=plans[int((L@q).argmin())];wins=expense=0.
                    for k,d in product(range(8),range(2)):
                        read=lambda v:tuple(int(u)for u in a[i,k,v,d]if u!=9)
                        act,tr,_=execute(plan,abc,task,read)
                        assert act==action(k,abc,task)
                        wins+=pv[k]/2*E[i,k,act,act//2];expense+=pv[k]/2*len(tr)
                    row.append((expense,wins))
                assert row[0][1]==row[1][1]
                traces.append((bit,*row[0],*row[1]))
    y=np.stack(traces)
    for b in (0,1):
        vals=y[y[:,0]==b].mean(0)
        assert np.isclose(vals[3]-vals[1],out[str(b)]['regret'])
        out[str(b)]['replay']=dict(full=vals[1],merged=vals[3],success=vals[2])
    out['overall']=dict(old000=len(cases),full=y[:,1].mean(),merged=y[:,3].mean(),success=y[:,2].mean(),
        regret=(y[:,3]-y[:,1]).mean(),first_paid_frames=1)
    return out
if __name__=='__main__':
    result=calculate()
    print(json.dumps(result,indent=1))
    f=R/'results/update.json'
    if '--verify'in sys.argv:assert compare(json.loads(f.read_text()),result)<1e-10
    else:
        with f.open('x')as p:json.dump(result,p,indent=2)
