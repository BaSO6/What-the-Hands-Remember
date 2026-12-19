"""Compare hard-calibrated stopping and the matching prompt including exact per-world checks."""
from exscore import *
from strict import decide
from check_platform import compare
def evaluate2(m):
    a=dict(np.load(Z/m/'decisions.npz')); mem=(Z/'history.bin').read_bytes()
    count=0
    for k in range(64,256):
        for r in set(a['hard_fit'].argmax(1)):
            js=np.flatnonzero(a['hard_fit'].argmax(1)==r)
            for t in range(4):
                for i in np.flatnonzero(PR[k]):
                    def ask(j):return 2*int(SG[k,i,j])-1
                    out=decide(mem[2*k:2*k+2],NAMES[t],int(r),ask)
                    path=sum((1+b['slot'])*4**d for d,b in enumerate(out['reads']))
                    assert (path==a['hard_fit_ours_p'][k,js,t,i]).all()
                    assert (out['action']==a['hard_fit_ours_a'][k,js,t,i]).all()
                    count+=len(js)
    result={}
    for base in ('prompt','risk','shield'):
        def get1(ctrl):
            act=a['hard_fit_'+ctrl+'_a'][64:]
            return act,sql(nread(a['hard_fit_'+ctrl+'_p'][64:]))
        act,c=get1('ours');old,d=get1(base)
        assert not np.any((act!=old)&(wt>0))
        ratio=100*(1-boot(c)/boot(d))
        result[base]=dict(world_paths=count,action_changes=0,success=sql(e[h,mask,act,goal]).mean(),reads=c.mean(),
            reference_reads=d.mean(),save_pct=100*(1-c.mean()/d.mean()),save_ci=ci(ratio))
    return result
if __name__=='__main__':
    result={m:evaluate2(m)for m in ('gemma','qwen')}
    p=Z/'same_action.json'
    if '--verify'in sys.argv:assert compare(json.loads(p.read_text()),result)<1e-10
    else:
        with p.open('x')as f:json.dump(result,f,indent=2)
    print(result)
