"""Exact diagnostic decomposition of the G7 fixed-budget comparisons."""
from pathlib import Path
import sys, json, csv,itertools
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
D=Path(__file__).resolve().parent
import measures as stats
S=D/'dev'
stats.here=S
toks=['x','y','z','rx','ry','rz','grip']
def mean(vals):return float(np.mean(vals))
def project(T,p,q):
    A=np.concatenate([(u==np.unique(u)[:,None]).astype(float) for u in T.T])
    w=np.sqrt((p+q)*.5)
    _,s,V=np.linalg.svd(A*w[None,:],full_matrices=False)
    Z=V[s>s[0]*1.e-12]
    M=w*np.einsum('ij,i->j',Z,np.einsum('ij,j->i',Z,(q-p)/w))
    residual=q-p-M
    assert np.max(abs(np.einsum('ij,j->i',A,residual)))<2e-11
    return M,residual
def decomp(a,k,data):
    p=a['raw'];p=p/p.sum()
    q=a[k];q=q/q.sum()
    v=q-p
    m,joint=project(a['T'],p,q)
    # Shapley vectors of normalized probability changes, all 2^6 hybrid prefix policies.
    changes=np.log(a[k+'_cond']/a['raw_cond'])
    assert np.all(changes[:,0]==0)
    X=np.array(list(itertools.product([0,1],repeat=6)),int)
    combos=softmax(np.log(p)[None,:]+np.einsum('ij,kj->ik',X,changes[:,1:]),axis=1)
    import math
    U=[]
    for i in range(6):
        weights=np.array([1/(6*math.comb(5,int(s))) for s in X[X[:,i]==0].sum(1)])
        U.append(np.einsum('ij,i->j',combos[X[:,i]==1]-combos[X[:,i]==0],weights))
    U=np.array(U)
    assert np.max(abs(U.sum(0)-v))<1e-12
    # Signed terms sum to ED. Joint residual is a local weighted projection, not an intervention.
    def evaluate(x):
        A=-cdist(x,x)
        def dot(u,w):return np.einsum('...i,ij,j->...',u,A,w)
        ed=np.sqrt(max(0.,dot(v,v)))
        assert ed>0
        terms=dot(U,v)/ed
        assert abs(sum(terms)-ed)<2e-11
        pure=np.array([max(0.,dot(u,u)) for u in U])
        return np.r_[ed,terms,np.sqrt(max(0.,dot(joint,joint))),dot(joint,v)/ed,
                     np.sqrt(max(0.,dot(m,m))),pure.sum(),ed**2-pure.sum(),ed**2]
    z=np.mean([evaluate(x) for _,x,y,c in data],axis=0)
    tv=.5*abs(v).sum()
    return dict(ed=z[0],tv=tv,slope=z[0]/tv,**dict(zip(toks[1:],z[1:7])),pure_joint=z[7],signed_joint=z[8],
                marginal=z[9],diag2=z[10],cross2=z[11],total2=z[12],outside=1.-a[k].sum())
def main():
    rows=[];summ=[];paired=[]
    import score
    for stage,n in [('dev',26),('fresh',18)]:
        stats.here=D/stage
        folder=D/'results'/stage/'stress'
        base=stats.read(folder/'states.csv')
        assert len(base)==n*4
        labels={r['world']:r['win'] for r in stats.read(D/'results/old_split.csv')}
        for f in sorted((D/stage/'stress').glob('*.npz')):
            a=np.load(f);w=f.stem;data=stats.observations(w,'total',a['T'])
            for k in ['fisher','transfer','equal','root']:
                r=decomp(a,k,data)
                ref=next(i for i in base if i['world']==w and i['method']==k)
                assert abs(r['ed']-float(ref['position']))<1e-10
                rows.append(dict(stage=stage,world=w,method=k,**r))
        for k in ['fisher','transfer','equal','root']:
            group=[r for r in rows if r['method']==k and r['stage']==stage]
            means={i:mean([r[i] for r in group]) for i in ['ed','tv']+toks[1:]}
            summ.append(dict(stage=stage,method=k,**means))
            print(stage,k,*(round(float(z),7) for z in means.values()))
        for key in ['all']+(['win','loss'] if stage=='dev' else []):
            sub=[r for r in base if key=='all' or labels[r['world']]==str(int(key=='win'))]
            for m in ['transfer','root','equal']:
                for other in ['fisher','equal']:
                    if m==other:continue
                    paired.append(dict(stage=stage,group=key,**score.compare(sub,m,other,'position')))
    stats.save(D/'results/steps.csv',rows)
    stats.save(D/'results/step_means.csv',summ)
    stats.save(D/'results/compare.csv',paired)
    for k in ['transfer','root']:
        checks=[r['stable'] for r in paired if r['method']==k and r['group']=='all']
        assert len(checks)==4
        print('ready for independent validation',k,all(checks),checks)
if __name__=='__main__':main()
