"""Independent ledger and PyTorch GRU reconstruction; requires NumPy, SciPy only."""
from core import *
from collections import defaultdict
def check():
    a,y,ws=data();root=ROOT/'result'
    lookup={w['world']:i for i,w in enumerate(ws)}
    metric={};groups=defaultdict(list)
    def key(r):return r['scope'],r['split'],r['method']
    def rows(k):
        with (root/(k+'.csv')).open() as h:yield from csv.DictReader(h)
    for r in rows('metrics'):
        assert key(r) not in metric;metric[key(r)]=r
    total=0
    for r in rows('worlds'):
        idx=lookup[r['world']];j=list(A).index(r['choice']);z,e=map(int,[y[idx,0],y[idx,j]])
        assert [int(r[x]) for x in ['base','success','R','H','U']]==[z,e,int(e>z),int(e<z),(1+z)*(e-z)]
        groups[key(r)].append((idx,j));total+=1
    assert set(metric)==set(groups)
    for k,r in metric.items():
        ix,c=np.array(groups[k]).T
        assert np.array_equal(ix,np.arange(40) if k[0]=='all' else np.where(a['task']!=2)[0])
        assert all(abs(float(r[n])-v)<1.e-12 for n,v in summary(y[ix],c).items())
    ntrans=0
    for r in rows('transitions'):
        k=key(r);base=metric[k[:2]+(r['reference'],)]
        for col,target in [('dU','U'),('dS','success')]:
            assert sum(int(r[v+'_'+col]) for v in ('add','cancel','switch','same'))==int(metric[k][target])-int(base[target])
        ntrans+=1
    nprob=0
    for r in rows('probabilities'):
        if r['p0']:
            q=np.array([float(r[k]) for k in ('P00','P01','P10','P11')])
            assert np.all(q>=-1e-12) and abs(q.sum()-1)<1e-12
            assert abs(q[1]+q[3]-float(r['pe']))<1e-12 and abs(q[1]-2*q[2]-float(r['J']))<1e-12
            nprob+=1
    p=dict(np.load(ROOT/'v3/oof.npz'));m=dict(np.load(ROOT/'gru/models.npz'));m.update(dict(np.load(ROOT/"v3/controls.npz")));diff=0.;n=0
    t=a['task'];states=np.concatenate([a['proprio'],a['action']],axis=-1)
    def linear(z,weight,bias):return np.einsum('ij,kj->ik',z,weight)+bias
    for sc,sp,u,tr,te in splits(a):
        wt=weights(t[tr]);mu=sum(wt*a['clock'][tr]);sd=np.sqrt(sum(wt*(a['clock'][tr]-mu)**2))
        c=np.c_[np.eye(10)[t[te]],(a['clock'][te]-mu)/sd]
        c[:,np.setdiff1d(np.arange(10),np.unique(t[tr]))]=0
        c0=c.copy()
        for label in [1,8,"OnlyID","IDClock"]:
            c=c0.copy();length=1 if label==1 else 8
            if label=="OnlyID":c[:,-1]=0
            x=states[:,-length:];mm=np.sum(x[tr]*wt[:,None,None],axis=(0,1))/length
            std=np.sqrt(np.sum((x[tr]-mm)**2*wt[:,None,None],axis=(0,1))/length)
            x=(x[te]-mm)/np.maximum(std,1e-6)*(std>1e-6)
            if type(label)==str:x[:]=0
            for seed in [1729,2718,3141]:
                k=f'{sc}|{sp}|GRU{label}s{seed}|W'
                get=lambda j:m[k+'|'+u+'|'+j].astype(float)
                h=np.zeros((len(te),8))
                for i in range(length):
                    ir,iz,ig=np.split(linear(x[:,i],get('rec.weight_ih_l0'),get('rec.bias_ih_l0')),3,axis=1)
                    hr,hz,hg=np.split(linear(h,get('rec.weight_hh_l0'),get('rec.bias_hh_l0')),3,axis=1)
                    r=expit(ir+hr);z=expit(iz+hz);h=(1-z)*np.tanh(ig+r*hg)+z*h
                v=expit(linear(np.c_[h,c],get('head.weight'),get('head.bias')))
                diff=max(diff,float(np.max(abs(p[k][te]-v))))
                for mode in ('z','full'):
                    assert np.array_equal(pick(p[k][te],mode),pick(v,mode)),(k,u,mode)
                n+=1
    assert diff<2.e-5
    return dict(metrics=len(metric),decision_rows=total,transition_rows=ntrans,probability_rows_J=nprob,GRU_models_numpy_reconstructed=n,max_abs_score_error=diff,decision_changes=0)
if __name__=='__main__':
    r=check();print(r);write(ROOT/'verification.json',r)
