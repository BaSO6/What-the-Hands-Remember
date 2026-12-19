"""Development of action contrasts, with/without set-disjoint witness examples."""
import numpy as np
from itertools import product
from field_dev import input_arrays,reg
from duels_dev import choose,pair,transform
from probe_dev import raw,simple,canon,result,D,G
from sklearn.ensemble import ExtraTreesRegressor
from scipy.special import softmax

def witness(h,y,aa,bb):
    r=simple(h)[-1]
    # The same action cannot save both histories. Count opponents with the reverse preference.
    incompatible=(y@y.T==0)&y.any(1)[:,None]&y.any(1)[None,:]
    close=np.exp(-.5*((r[:,None]-r[None,:])/10.)**2)
    z=y[:,aa]-y[:,bb]
    count=(incompatible*close)@(z<0).astype(float)
    opp=count+((incompatible*close)@(z>0).astype(float))*(z<0)
    return np.where(z<0,opp-count,count)
def compare(h,y,t,inv,w,a,nt=120,seed=689,kind='local',leaf=4,nj=1):
    typ='axis' if a else 'all'
    aa,bb=choose(y,h,typ)
    feat=kind if inv else 'basic'
    Z=pair(transform(h,feat),aa,bb)
    R=y[:,aa]-y[:,bb]
    if w=='base':wt=np.ones(R.shape)
    elif w=='direct':wt=(R!=0).astype(float)
    elif w=='strict':wt=np.minimum(1,witness(h,y,aa,bb))*(R!=0)
    elif w=='witness':wt=(.15+np.minimum(1,witness(h,y,aa,bb)))*(R!=0)
    elif w=='blend':wt=1+2*np.minimum(1,witness(h,y,aa,bb))*(R!=0)
    else:raise KeyError(w)
    mask=wt>0
    model=ExtraTreesRegressor(n_estimators=nt,max_features=.4,min_samples_leaf=leaf,random_state=seed,n_jobs=nj)
    model.fit(Z[mask],R[mask],sample_weight=wt[mask])
    F=transform(t,feat)
    C=np.zeros((len(F),15,15))
    for i in range(0,len(F),64):
        xt=pair(F[i:i+64],aa,bb)
        C[i:i+64,aa,bb]=model.predict(xt.reshape(-1,xt.shape[-1])).reshape(len(xt),-1)
    return (C-C.transpose(0,2,1))*.5

def credit(C):
    # a = (p,g), b = (s,h), x = (s,g), z = (p,h)
    u,v=np.indices((15,15))
    x=u//5*5+v%5
    z=v//5*5+u%5
    P=(C[:,u,x]+C[:,z,v])*.5
    G=(C[:,u,z]+C[:,x,v])*.5
    return P,G
def combine(Q,C,A,scale=.4,prob=False):
    if prob:
        C=C*(Q[:,:,None]+Q[:,None,:]-2*Q[:,:,None]*Q[:,None,:])
    if A:C=sum(credit(C))
    adj=(softmax(6*Q,axis=1)[:,None,:]*C).sum(2)
    return Q+scale*adj
def run(settings):
    h,y=raw('dev');t,z=raw('design')
    inv,w,a=settings
    q=reg(input_arrays(h,inv),y,input_arrays(t,inv),np.ones(len(y)),nt=160)
    c=compare(h,y,t,inv,w,a)
    vals=[q]+[combine(q,c,a,scale,b) for b in [False,True] for scale in [.25,.5,1.0]]
    return [inv,w,a,*['/'.join(map(str,result(t,z,r.argmax(1))[:2])) for r in vals]]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as p:
        for row in p.imap(run,product([1,0],['base','direct','strict','witness','blend'],[0,1])):
            print(*row,flush=True)
