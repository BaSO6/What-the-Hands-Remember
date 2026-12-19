"""Blind prediction for the independent compute-constrained study."""
from pathlib import Path
import numpy as np
import sys,json
import baseline as B
from memory import read,digest
import action_model as M
from compact_policy import Compact,features,indices
from predict import forbid_outcomes

def forest_stats(trees,X):
    tot=0;nodes=0
    for t in trees.estimators_:
        state=t.tree_.__getstate__()
        tot+=state['values'].nbytes+state['nodes'].nbytes
        nodes+=t.tree_.node_count
    paths=trees.decision_path(X)[0]
    visits=np.diff(paths.indptr)-trees.n_estimators
    return nodes,tot,visits

def build(h):
    t=read('data/dev.npz');y=np.load('data/dev_y.npz')['y'].astype(float)
    dev=B.features(t);test=B.features(h)
    n=len(h[0]);out={}
    b=B.fit(dev,y);b.n_jobs=1
    out['original_scores']=B.predict(test,b)
    out['original']=out['original_scores'].argmax(1)
    sorted_b=B.fit(B.features(M.canonical(t)),y);sorted_b.n_jobs=1
    out['sorted']=B.predict(B.features(M.canonical(h)),sorted_b).argmax(1)
    out['hand']=B.m.geometric_baseline(dev,test)
    gr=M.geometry(h)[-1]
    for key,bias in [('nearest',10),('nearest4',4)]:
        out[key]=10+np.abs(gr[:,None]+bias-M.POS).argmin(1)
    reader=Compact().fit(t,y)
    out['compact_scores']=reader.score(h)
    out['compact']=out['compact_scores'].argmax(1)
    out['legal']=indices(h).reshape(n,9).astype('u1')
    for key,kw in [('no_W',{'W':'off'}),('no_I',{'I':False}),('no_A',{'A':False}),
                   ('nearby',{'W':'nearby'}),('plain',{'auxiliary':False})]:
        out[key]=Compact(**kw).fit(t,y).choose(h)
    X=M.inputs(t,True)[0];T=M.inputs(h,True)[0]
    direct=M.direct_model(X,y,200)
    out['flat200']=M.score_direct(direct,T).argmax(1)
    base=M.Reader().fit(t,y)
    # Keep large pair tensors bounded and preserve complete scenes per chunk.
    def read_in_parts(r):
        return np.concatenate([r.choose(tuple(x[j:j+900] for x in h)) for j in range(0,n,900)])
    out['full6000']=read_in_parts(base)
    for m,k in ((base.main,7),(base.edge,1)):
        m.estimators_=m.estimators_[:k];m.n_estimators=k
    out['tiny195']=read_in_parts(base)
    # Independent strict-budget competitor. Only slow actions, sharing the
    # same 93 input features across all five positions, 5 x 40 traversals.
    slow=M.direct_model(X[:,10:],y[:,10:],40)
    out['simple_slow']=10+slow.predict(T[:,10:].reshape(5*n,-1)).reshape(n,5).argmax(1)
    for tag,m,z in [('compact',reader.model,features(h).reshape(3*n,-1)),
                    ('original',b,B.m.tele_feature(test,True))]:
        nodes,size,visits=forest_stats(m,z)
        out['cost_'+tag]=np.array([m.n_estimators,len(z)//n*m.n_estimators,nodes,size])
        out['visits_'+tag]=visits.reshape(n,-1).sum(1)
    assert (out['cost_compact']<=out['cost_original']).all()
    assert np.all((out['legal']==out['compact'][:,None]).any(1))
    for k,z in list(out.items()):
        assert np.isfinite(z).all()
        if not k.startswith(('visits_','cost_')) and z.ndim==1:
            assert len(z)==n and np.isin(z,range(15)).all()
            out[k]=z.astype('u1')
    return out

def main(tag,dest='compact/predictions'):
    sys.addaudithook(forbid_outcomes)
    p=Path('data')/(tag+'.npz')
    h=read(p)
    out=build(h)
    inst=json.loads(Path('instructions.json').read_text())['confirm']
    assert len(inst)==12
    out['instruction_id']=np.array([(i//3*7+i%3*5)%12 for i in range(len(h[0]))],dtype='u1')
    out['sealed_sha256']=np.load(p)['sha256']
    f=Path(dest)/(tag+'.npz')
    f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():raise FileExistsError(f)
    np.savez_compressed(f,**out)
    print('No evaluation labels read.',f,len(h[0]),digest(f.read_bytes()))
    print('Compact and original costs',out['cost_compact'],out['cost_original'])

if __name__=='__main__':main(*sys.argv[1:])
