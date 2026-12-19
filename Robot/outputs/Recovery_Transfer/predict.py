"""Predict using sealed public archives, isolated from all evaluation outcomes."""
from pathlib import Path
import sys,json,time,itertools,hashlib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import action_model as M
from memory import read,digest
import baseline as B

def forbid_outcomes(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,Path)):
        p=Path(str(args[0]))
        if 'private' in p.parts or ('_y.npz' in p.name and p.name!='dev_y.npz'):
            raise RuntimeError('inadmissible path for a blind policy')

def basic(t,y,h,out):
    dev=B.features(t)
    test=B.features(h)
    timer={}
    for inv in [True,False]:
        name='original' if inv else 'original_no_inverse'
        start=time.perf_counter()
        model=B.fit(dev,y,inv)
        model.n_jobs=1
        mid=time.perf_counter()
        scores=B.predict(test,model,inv)
        out[name]=scores.argmax(1)
        timer[name]=[mid-start,time.perf_counter()-mid,sum(tree.tree_.node_count for tree in model.estimators_)]
        if inv:
            out['base_scores']=scores
            # Invariant voting without selecting a lucky order.
            X=B.m.tele_feature(test,True)
            w=(len(test[0]['tele'])-3)//4
            blocks=X[:,3:3+4*w].reshape(len(X),4,w)
            perm=[]
            for order in itertools.permutations(range(4)):
                x=X.copy()
                x[:,3:3+4*w]=blocks[:,order,:].reshape(len(X),-1)
                perm.append(model.predict(x))
            out['vote24']=np.mean(perm,axis=0).argmax(1)
            out['base_perms']=np.stack(perm).argmax(2).T.astype('u1')
    out['hand']=B.m.geometric_baseline(dev,test)
    out['attempt']=np.array([B.m.best_attempt(v) for v in test])
    out['fixed']=np.full(len(test),y.sum(0).argmax())
    out['nearest']=10+np.abs(M.geometry(h)[-1][:,None]+10-M.POS).argmin(1)
    sorted_model=B.fit(B.features(M.canonical(t)),y)
    sorted_model.n_jobs=1
    out['sorted']=B.predict(B.features(M.canonical(h)),sorted_model).argmax(1)
    # Equal number of tree traversals to 160*15 + 40*90. Not equal FLOPs or model size.
    start=time.perf_counter()
    m=ExtraTreesRegressor(n_estimators=6000,min_samples_leaf=2,max_features=.6,
                       n_jobs=4,random_state=B.m.SEED).fit(B.m.tele_feature(dev,True),y)
    m.n_jobs=1
    mid=time.perf_counter()
    out['old6000']=B.predict(test,m).argmax(1)
    timer['old6000']=[mid-start,time.perf_counter()-mid,sum(tree.tree_.node_count for tree in m.estimators_)]
    return timer

def sensor_view(h,what):
    a,x=h; x=x.copy()
    if what=='no_touch':x[:,:,:,4:6]=0
    elif what=='no_gap':x[:,:,:,3]=0
    elif what=='no_rgb_motion':x[:,:,:,8:]=x[:,:,0:1,8:]
    else:raise KeyError(what)
    return a,x

def models(t,y,h,out,times):
    # One joint factorial design. All independent switches use exactly the same supervision.
    for I in [True,False]:
        X,z=M.inputs(t,I);T,Z=M.inputs(h,I)
        direct=M.direct_model(X,y)
        q=M.score_direct(direct,T)
        if I:
            out['direct_scores']=q
            out['flat160']=q.argmax(1)
            out['flat160_slow']=10+q[:,10:].argmax(1)
            same=M.direct_model(X,y,200)
            q2=M.score_direct(same,T)
            out['flat200']=q2.argmax(1)
            out['flat200_slow']=10+q2[:,10:].argmax(1)
        else:
            out['pose160']=q.argmax(1)
        for W,A in itertools.product([False,True],repeat=2):
            name=f'W{int(W)}I{int(I)}A{int(A)}'
            m=M.contrast_model(z,M.geometry(t)[-1],y,W,A)
            c=M.score_edges(m,Z,A)
            val,p,g=M.aggregate(q,c,A)
            out[name]=val.argmax(1)
            if W and I and A:
                out['primary_scores']=val
                out['primary_slow']=10+val[:,10:].argmax(1)
                k=np.arange(len(val)); u=out[name]; v=out['original']
                out['credit']=np.column_stack([p[k,u,v],g[k,u,v]])
                # Every permutation produces the same canonical tensor.
                a0,x0=M.canonical(h)
                for perm in itertools.permutations(range(4)):
                    a1,x1=M.canonical((h[0][:,perm],h[1][:,perm]))
                    assert np.array_equal(a0,a1) and np.array_equal(x0,x1)
                # Negative control: sever action/measurement pairing, keeping each bag of readings.
                broken=(a0,x0[:,[1,2,3,0]])
                J,L=M.inputs(broken,True)
                out['broken_binding']=M.aggregate(M.score_direct(direct,J),M.score_edges(m,L,True),True)[0].argmax(1)
    # A structurally matched competitor learns disagreement without testing for a disjoint history.
    X,z=M.inputs(t,True);T,Z=M.inputs(h,True)
    a,b=M.pairs(True);edges=M.crossed(z,a,b);delta=y[:,a]-y[:,b];sel=delta!=0
    ctrl=ExtraTreesRegressor(n_estimators=40,min_samples_leaf=4,max_features=.4,random_state=M.SEED+1,n_jobs=1)
    ctrl.fit(edges[sel],delta[sel])
    out['disagree_only']=M.aggregate(out['direct_scores'],M.score_edges(ctrl,Z,True),True)[0].argmax(1)
    for name in ('no_touch','no_gap','no_rgb_motion'):
        r=M.Reader().fit(sensor_view(t,name),y)
        out[name]=r.choose(sensor_view(h,name))
    # Re-run the full model without intermediate caching for a reproducible check and timing.
    start=time.perf_counter()
    full=M.Reader().fit(t,y)
    mid=time.perf_counter()
    assert np.array_equal(out['W1I1A1'],full.choose(h))
    times['W1I1A1']=[mid-start,time.perf_counter()-mid,sum(tree.tree_.node_count for r in (full.main,full.edge) for tree in r.estimators_)]
    # Equal or fewer traversals than the old 200, clearly a different capacity.
    tiny=M.Reader().fit(t,y)
    for model,k in [(tiny.main,7),(tiny.edge,1)]:
        model.estimators_=model.estimators_[:k]
        model.n_estimators=k
    out['tiny195']=tiny.choose(h)

def write(out,filename):
    filename.parent.mkdir(exist_ok=True,parents=True)
    if filename.exists():raise FileExistsError(filename)
    np.savez_compressed(filename,**out)
    print(filename,digest(filename.read_bytes()),flush=True)

def main(tag,destination='predictions'):
    sys.addaudithook(forbid_outcomes)
    t=read('data/dev.npz');y=np.load('data/dev_y.npz')['y'].astype(float)
    assert len(t[0])==180 and y.shape==(180,15)
    public=Path('data')/(tag+'.npz')
    h=read(public)
    inst=json.loads(Path('instructions.json').read_text())['confirm']
    assert len(inst)==12
    out={}
    times=basic(t,y,h,out)
    models(t,y,h,out,times)
    n=len(h[0])
    for key,arr in list(out.items()):
        assert np.isfinite(arr).all()
        if arr.ndim==1:
            assert arr.shape==(n,) and np.isin(arr,range(15)).all()
            out[key]=arr.astype(np.uint8)
    # All instructions carry the same objective. Readers consume the requested slot, not text.
    out['instruction_id']=np.array([(i//3*7+i%3*5)%len(inst) for i in range(n)],dtype='u1')
    out['sealed_sha256']=np.load(public)['sha256']
    p=Path(destination)/(tag+'.npz')
    write(out,p)
    p.with_suffix('.timing.json').write_text(json.dumps(times,indent=2)+'\n')
    print(n,'queries sealed. No evaluation labels read.')
if __name__=='__main__':main(*sys.argv[1:])
