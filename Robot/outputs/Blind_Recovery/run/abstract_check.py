from newrules import *
from compression import hamming,pam
from itertools import combinations
def data():
    O=np.array(W).reshape(216,9)
    G=np.array([(O[:,i]==O[:,j]).astype(int)for i,j in combinations([0,2,3,5,6,8],2) if i//3!=j//3]).T
    P=np.array(A).T
    # All 24 conditional transfers along the remaining axis, symmetric to branch inversion
    F=np.array([np.where(O[:,i]==O[:,j],O[:,9-i//3*3-j//3*3],O[:,11-i//3*3-j//3*3])for i,j in combinations([0,2,3,5,6,8],2) if i//3!=j//3]).T
    U=np.column_stack((F,np.array([np.where(O[:,i]!=O[:,j],O[:,9-i//3*3-j//3*3],O[:,11-i//3*3-j//3*3])for i,j in combinations([0,2,3,5,6,8],2) if i//3!=j//3]).T))
    T=actions(tab('newtask')['menu']).T
    assert set(map(tuple,T.T))<=set(map(tuple,U.T))
    return O,G,P,U,T
def check():
    O,G,P,U,T=data()
    starts=tab('compression')['protocol']['starts']
    H,L,J,B=map(hamming,[O,G,P,U])
    for name,dist in [('rank',H),('response',J),('cond',100*B+H),('both',J+B),('relations',J+2*L),('symmetric',8*J+11*B),('sensitive',J+2*B),('composite',J+B+L)]:
        best=None
        for i,s in enumerate(starts):
            p,c=pam(dist,s)
            if best is None or (c[-1],p)<best:best=(c[-1],p)
        p=best[1];sl=dist[:,p].argmin(1);ids=np.array(p)[sl]
        def score(X):
            raw=(X==X[ids]).mean()
            Y=np.concatenate([X[sl==i]for i in range(32)])
            counts=np.stack([np.stack([np.sum(X[sl==i]==j,axis=0)for j in range(3)])for i in range(32)])
            inverse=counts.max(1).sum()/X.size
            return tuple(round(float(u)*100,2)for u in (raw,inverse))
        print(name,'old',score(P),'cond',score(U),'12',score(T),'pred',score(G))
if __name__=='__main__':check()
