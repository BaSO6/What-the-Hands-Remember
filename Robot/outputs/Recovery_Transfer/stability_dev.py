"""Check sensitivity to model seed across development scenes, before the blind split."""
from compare_dev import *
from field_dev import override
import baseline as bl
from probe_dev import feats,fit
from pathlib import Path

def fold(s):
    h,y=raw("dev");t,z=raw(s)
    a,x=canon(t)
    i=np.arange(len(z))
    def show(name,p):
        v=result(t,z,p)
        print(name,*v,flush=True)
    b=bl.fit(bl.features(h),y)
    show("oracle",z.argmax(1))
    show("original",bl.predict(bl.features(t),b).argmax(1))
    show("sort",bl.predict(bl.features(canon(t)),bl.fit(bl.features(canon(h)),y)).argmax(1))
    show("geo",10+abs(simple(t)[-1][:,None]+10-np.array([0,-40,-20,20,40])).argmin(1))
    show("full",fit(feats(h,'full'),y,feats(t,'full'),nt=200).argmax(1))
    show("fullslow",10+fit(feats(h,'full'),y,feats(t,'full'),nt=200)[:,10:].argmax(1))
    xy=input_arrays(h);xt=input_arrays(t)
    out=[]
    for seed in [523,983,62190823]:
        q=reg(xy,y,xt,np.ones(len(y)),nt=200,seed=seed,nj=3)
        out.append(q)
        show(f"flat{seed}",q.argmax(1))
        show(f"slow{seed}",q[:,10:].argmax(1)+10)
    q=np.mean(out,axis=0)
    show("flatmean",q.argmax(1))
    show("slowmean",10+q[:,10:].argmax(1))
    for w,credit_ in [('base',0),('base',1),('strict',0),('strict',1)]:
        c=compare(h,y,t,1,w,credit_,nt=200,nj=4)
        score=combine(q,c,credit_,.5,True)
        show(w+str(credit_),score.argmax(1))
        if w=='strict' and credit_:
            for j in [1,3,4,5]:
                show(f"rule{j}",override(t,score,j))
            for ms in [0,.015,.03,.06,.12]:
                p=(score+np.array([0]*10+[ms]*5)).argmax(1)
                show(f"margin{ms}",p)
if __name__=='__main__':
    import sys
    for s in sys.argv[1:]:
        assert s in ['design','legacy','tuning']
        print(s,flush=True)
        fold(s)
