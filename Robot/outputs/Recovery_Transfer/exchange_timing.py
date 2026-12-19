"""When does matching a recorded response matter? Old 57 conflict pairs only.

Apply real histories and score their physical terminal actions. In-between
states are software substitutions under the same recorded input controls.
"""
import sys,json,csv,itertools
from pathlib import Path
import numpy as np
from response_exchange import prepare,read,M

def summary(root):
    names,ids,pairs,y,k,a,x=prepare(Path("twins/results"))
    u,v=pairs.T
    ok=y[u].any(1)&y[v].any(1)&~(y[u].astype(bool)&y[v].astype(bool)).any(1)
    pairs=pairs[ok]
    # Put each complete signal block in canonical intervention order.
    a,x=M.canonical((a,x))
    target=pairs.ravel();donor=pairs[:,::-1].ravel()
    ds=3*target+k[target];sc=3*donor+k[donor]
    assert np.array_equal(a[ds],a[sc])
    allix=(3*target[:,None]+np.arange(3)[None,:]).ravel()
    ix=3*np.arange(len(ds))+k[target]
    t=read('data/dev.npz');tr=np.load('data/dev_y.npz')['y'].astype(float)
    reader=M.Reader().fit(t,tr)
    n=len(pairs)
    groups=sorted(set(ids[i] for i,j in pairs))
    out=[]
    for tag,split in [('action',[(slice(i,i+1),slice(0,10)) for i in range(4)]),
        ('time',[(slice(None),s) for s in (slice(0,3),slice(3,5),slice(5,7),slice(7,10))])]:
        total=np.zeros((16,n),int)
        for state in range(16):
            xx=x[allix].copy()
            for j,(trial,ts) in enumerate(split):
                xx[ix,trial,ts,:]=x[ds if state&(1<<j) else sc,trial,ts,:]
            pred=reader.choose((a[allix],xx))[ix]
            total[state]=y[target,pred].reshape(-1,2).sum(1)
        assert total[0].sum()==25 and total[15].sum()==81
        phi=np.zeros((n,4),int)
        for order in itertools.permutations(range(4)):
            s=0
            for j in order:
                new=s|1<<j
                phi[:,j]+=total[new]-total[s]
                s=new
        assert np.array_equal(phi.sum(1),24*(total[15]-total[0]))
        for g in [None]+groups:
            keep=np.array([g is None or ids[i]==g for i,j in pairs])
            e=total[:,keep]
            sel=phi[keep].sum(0)/24
            row=dict(axis=tag,scene='all' if g is None else g[0],slot='all' if g is None else g[1],
                n=int(keep.sum()),real=int(e[15].sum()),swapped=int(e[0].sum()),
                both_real=int((e[15]==2).sum()),both_swapped=int((e[0]==2).sum()),
                single_restore=[int(e[1<<j].sum()) for j in range(4)],
                contribution_count=np.round(sel,6).tolist(),by_mask=e.sum(1).tolist())
            out.append(row)
            print(tag,g,row['n'],row['real'],row['swapped'],row['single_restore'],row['contribution_count'])
    root.mkdir(parents=True,exist_ok=True)
    (root/'timing.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':summary(Path(sys.argv[1]))
