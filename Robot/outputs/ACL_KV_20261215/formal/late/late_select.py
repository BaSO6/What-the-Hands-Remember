"""Record decisions before any joins to complete branch truth. No model changes after launch."""
from stats import *
from probe_rule import choose,corrected
from active import predict,scores
from gap_gp import covariance,planner,order,update
from local_response import design,predict_one
p=P/'late'
spec=json.loads((P/'mid_plan.json').read_text())
methods=spec['pool']+spec['extended']
def ask(full,ix,cmd):
    assert len(set(ix))==len(np.unique(cmd[ix],axis=0))==len(ix)==min(8,len(np.unique(cmd,axis=0)))
    return full[ix].copy()
def options(cmd,q,d,z,i):
    ret=choose(cmd,q,d,z,8,20122026+i)
    ret.update(design(cmd,d,z))
    stats=planner(d,z)
    K=covariance(cmd,.03,'mix')
    for k,v in stats.items():ret['var_'+k]=order(cmd,K,v,8)
    assert len(ret)==20
    return ret,K
def estimate(cmd,d,z,ix,observed,K):
    f=predict(cmd,d,z,ix,observed)
    return dict(weak=predict_one(cmd,z,ix,observed,1.e-5),moderate=predict_one(cmd,z,ix,observed,.001),affine=f['action_linear_0.01'],rbf=f['action_rbf_1.0'],idw=f['fit_idw_1'],mix=update(cmd,K,z,ix,observed))
def decide(i,uid,fn):
    file=p/'panel'/(uid+'.npz');src=p/'inputs'/file.name
    a=load(file);b=load(p/'response'/file.name)
    assert list(a['labels'])==methods and sha(file)==b['source'] and sha(src)==a['source']
    assert np.array_equal(a['seq'],b['seq']) and all(a['metrics'][:,0]*16==int(a['full'])*3)
    assert 40<int(b['frame_count'])<=80
    y=np.stack([a['base'],*a['p']])
    assert np.array_equal(y,a['casts'][:,3]) and np.array_equal(y,a['casts'][:,13])
    prob,q=events(y);cmd=a['commands'];z=fn(cmd)
    rows=[]
    for n in [11,9]:
        d=q[1:n+1]-q[0];actions,K=options(cmd,q[0],d,z,i)
        truth=b['x']
        def append(k,ix,s):
            assert len(s)==n and np.isfinite(s).all()
            rows.append(dict(uid=uid,pool=n,budget=len(ix),rule=k,requested=' '.join(map(str,ix)),pick=int(s.argmin()),score=s.min(),tie=int((s==s.min()).sum()>1)))
        append('Fit2',[],norm(z,d))
        append('Action',[],norm(cmd[:,None],d))
        append('TV',[],abs(prob[1:n+1]-prob[0]).sum(-1)/2)
        append('KL',[],(prob[0]*np.log(prob[0].clip(1.e-100)/prob[1:n+1].clip(1.e-100))).sum(-1))
        for j,m in enumerate(['Attention MSE','KV MSE','Fisher','VJP squared']):append(m,[],a['metrics'][:n,j+1])
        est={}
        for k,ix in actions.items():
            visible=ask(truth,ix,cmd)
            for method,value in estimate(cmd,d,z,ix,visible,K).items():est[k+'/'+method]=value
            if k=='var_contrast':
                assert np.array_equal(est[k+'/mix'][ix],visible)
                assert np.allclose(predict_one(cmd,z,ix,visible),est[k+'/affine'],atol=2.e-11,rtol=1.e-13)
                assert np.allclose(corrected(cmd,z,ix,visible),est[k+'/idw'],atol=2.e-11,rtol=1.e-13)
        for k,vals in scores(est,d).items():append(k,actions[k.split('/')[0]],vals)
    assert len(rows)==256
    return rows
def main(worker,total):
    fn=fit('fit2');dest=p/'selected';dest.mkdir(exist_ok=True)
    for i,uid in enumerate(probes):
        if i%total!=worker:continue
        f=dest/(uid+'.csv')
        if f.exists():continue
        rows=decide(i,uid,fn);tmp=f.with_suffix('.tmp')
        with tmp.open('w')as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tmp.replace(f)
    print('sealed',worker)
if __name__=='__main__':main(*map(int,sys.argv[1:3]))
