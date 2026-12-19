"""Post-lock diagnostics. No method is selected by these results."""
from exscore import *
from policies import decision,weight,split,exact,coalition,enough
from functools import lru_cache
@lru_cache(None)
def cost(z,t,policy):
    if enough(z,t):return 0.
    j=decision(z,t,policy)
    return 1+sum(weight(v)*cost(v,t,policy) for v in split(z,j))/weight(z)
def supports():
    out={}
    for t in range(4):
        designs=[tuple((k,1)for k in range(8)if (i>>k)&1)for i in range(1,256)]
        c={p:np.array([cost(z,t,p)for z in designs])for p in ['first','entropy','voi','cut','shapley','rem','ours','exact']}
        diff=c['ours']-c['rem']
        assert (c['ours']>=c['exact']-1e-10).all()
        out[NAMES[t]]=dict(mean={k:float(v.mean())for k,v in c.items()},ties=int(sum(abs(diff)<1e-10)),helps=int(sum(diff< -1e-10)),hurts=int(sum(diff>1e-10)))
    return out
def ablation():
    # Complementarity of measurement coalitions on the whole cube. Predict the eighth value from the other seven.
    z=tuple((k,1)for k in range(8))
    out={}
    for t in range(4):
        vals=np.array([coalition(z,t,m)for m in range(8)])
        err={}
        for deg in (1,2):
            cols=np.stack([[1 if (v&mask)==mask else 0 for v in range(8)]for mask in range(8)if bin(mask).count('1')<=deg],axis=1)
            g=[]
            for i in range(8):
                keep=np.arange(8)!=i
                cf=np.linalg.lstsq(cols[keep],vals[keep],rcond=None)[0]
                g.append(float(cols[i]@cf))
            err[str(deg)]=dict(predicted=g,mae=float(abs(vals-g).mean()))
        out[NAMES[t]]=dict(expected_action_accuracy=vals.tolist(),leave_one_out=err)
    return out
def frontier(m):
    d=dict(np.load(Z/m/'decisions.npz'))
    keys=['fit_budget','fit_free','raw_prompt','fit_prompt','raw_risk','hard_fit_risk','raw_ours','fit_one']
    def record(k):
        act=d[k+'_a'][64:];path=d[k+'_p'][64:]
        return np.array([sql(e[h,mask,act,goal]).mean(),sql(nread(path)).mean(),sql(path>0).mean()])
    r={k:record(k)for k in keys}
    a,b=r['fit_budget'],r['fit_free']
    out={}
    for ref in ['raw_prompt','fit_prompt','raw_risk','hard_fit_risk']:
        u=r[ref]
        alpha=float(np.clip((u[0]-a[0])/(b[0]-a[0]),0,1))
        z=a+alpha*(b-a)
        beta=float(np.clip((.5*u[1]-a[1])/(b[1]-a[1]),0,1))
        r0=a+beta*(b-a)
        out[ref]=dict(alpha=alpha,possible=bool(z[0]+1e-12>=u[0]),success=z[0],reads=z[1],save_pct=100*(1-z[1]/u[1]),at_half_success=r0[0] if r0[1]<=.5*u[1]+1e-12 else None,at_half_pp=100*(r0[0]-u[0])if r0[1]<=.5*u[1]+1e-12 else None,
            all_in_one_pct=100*(1-a[2]/u[2]))
    # Was a chosen view about another cup? Branch paths are in absolute slot order.
    p=d['fit_budget_p'][64:];aa=d['fit_budget_a'][64:];first=p%4-1
    r0=sql(p>0).mean()
    out['survey']=dict(other_cup_in_first=float(sql(((first!=(aa//2))&(p>0))).mean()/r0),
       zero=float(sql(p==0).mean()),one=float(sql(nread(p)==1).mean()),two=float(sql(nread(p)==2).mean()))
    return out
def main():
    r=dict(supports=supports(),hold8=ablation(),tradeoff={m:frontier(m)for m in ['gemma','qwen']})
    d=Z/'diagnostics.json'
    from check_platform import compare
    if '--verify'in sys.argv:assert compare(json.loads(d.read_text()),r)<1e-10
    else:d.write_text(json.dumps(r,indent=1))
    print(json.dumps(r['tradeoff'],indent=1))
    for k,v in r['supports'].items():print(k,v)
    for k,v in r['hold8'].items():print(k,v['expected_action_accuracy'],[d['mae']for d in v['leave_one_out'].values()])
if __name__=='__main__':main()
