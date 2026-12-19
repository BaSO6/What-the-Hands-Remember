"""Score a legal pre-pulse prefix. Never loads a world matrix or training labels."""
from freeze import *
from menu import make_menu
class Selector:
    def __init__(self,folder):
        assert sha(folder/'deploy.npz')==read(folder/'plan.json')['model_sha256']
        w=self.w=dict(np.load(folder/'deploy.npz',allow_pickle=False))
        self.nets={(L,seed):make_net(w,f'L{L}s{seed}_') for L in [1,8] for seed in [1729,2718,3141]}
    @torch.inference_mode()
    def score(self,task,clock,proprio,nominal):
        w=self.w
        s=np.column_stack([proprio,nominal]).astype(float)
        assert s.shape==(8,16) and np.isfinite(s).all() and 0<=task<10
        mask=make_menu(nominal[-1])['feasible']
        c=np.r_[np.eye(10)[task],(clock-w['clock'][0])/w['clock'][1]][None]
        d={};vals={}
        def save(name,score):
            score=score.astype(float).copy();assert np.isfinite(score).all()
            vals[name]=score[0].tolist()
            score[:,~mask]=-np.inf
            for mode in ('z','full'):d[name+'_'+mode]=str(A[pick(score,mode)[0]])
        for f in ('Current','History'):
            x=s[-1] if f=='Current' else np.r_[s[-1],(s[:-1]-s[-1]).reshape(-1)]
            lat=np.einsum('i,ij->j',x-w[f+'_mu'],w[f+'_proj'])
            m={k:w[f+'_'+k] for k in ['S','W','D','p0','r','h']}
            v=infer(np.c_[c,lat[None]],m)
            for k in GOALS:save(f+'_'+k,v[k])
            for k in ('p0','R','H','pe'):vals[f+'_'+k]=v[k][0].tolist()
        cc=torch.tensor(c,dtype=torch.float32)
        for L in [1,8]:
            sd=w[f'sd{L}'];x=np.where(sd>1.e-6,(s[-L:]-w[f'm{L}'])/np.maximum(sd,1.e-6),0)
            seq=torch.tensor(x[None],dtype=torch.float32);arr=[]
            for seed in [1729,2718,3141]:
                v=torch.sigmoid(self.nets[L,seed](seq,cc)).numpy().astype(float)
                arr.append(v);save(f'GRU{L}s{seed}_W',v)
            save(f'GRU{L}mean_W',np.mean(arr,axis=0))
        return dict(choices=d,scores=vals)
def check(folder):
    obj=Selector(folder);a=dict(np.load(ROOT/'panel/inputs.npz'))
    times=[];seq=np.concatenate([a['proprio'],a['action']],2)
    ids=np.arange(40)
    for f in ['Current','History']:
        x=features(a,ids,f)
        raw=seq[:,-1] if f=='Current' else np.c_[seq[:,-1],(seq[:,:-1]-seq[:,[-1]]).reshape(40,-1)]
        assert np.max(np.abs(x[:,11:]-(raw-obj.w[f+'_mu'])@obj.w[f+'_proj']))<1e-7
    for i in range(40):
        args=[a[k][i] for k in ['task','clock','proprio','action']]
        r=obj.score(*args)
        t0=time.perf_counter();assert obj.score(*args)==r;times.append(time.perf_counter()-t0)
    latency={}
    with torch.inference_mode():
        for L in [1,8]:
            ts=[];w=obj.w;net=obj.nets[L,1729];sd=w[f'sd{L}']
            for _ in range(10):
                for i in ids:
                    t0=time.perf_counter_ns()
                    b=np.column_stack((a['proprio'][i,-L:],a['action'][i,-L:]))
                    z=np.where(sd>1.e-6,(b-w[f'm{L}'])/np.maximum(sd,1.e-6),0)
                    c=np.r_[np.eye(10)[a['task'][i]],(a['clock'][i]-w['clock'][0])/w['clock'][1]][None]
                    v=torch.sigmoid(net(torch.tensor(z[None],dtype=torch.float32),torch.tensor(c,dtype=torch.float32))).numpy()
                    pick(v.astype(float),'z');ts.append((time.perf_counter_ns()-t0)*1e-6)
            latency['GRU'+str(L)]=np.percentile(ts,[50,95])
    write(folder/'cpu_latency.json',dict(n_repeated_prefixes=len(times),all_models_ms_p50_p95=np.percentile(times,[50,95])*1000,single_ms_p50_p95=latency,policy_calls=0))
if __name__=='__main__':check(Path(sys.argv[1]))
