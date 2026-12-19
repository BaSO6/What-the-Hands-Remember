"""Exact *finite sample*, oracle-within-cell regret for specified memory maps.

This diagnostic cannot establish insufficiency of a continuous measurement. Coarse
cells must share an action and are labelled with the benefit of hindsight. All
labels come from past or development scenes. No prospective cohort is accessed.
"""
import csv,json,itertools
from pathlib import Path
import numpy as np
from action_model import geometry,Reader
from memory import read

def previous():
    meta=[];data=[];ys=[]
    for name in ('legacy','design','tuning'):
        a,x=read('data/'+name+'.npz')
        data.append((a,x))
        y=np.load('data/'+name+'_y.npz')['y'].astype(float)
        ys.append(y)
        meta.extend([(name,i//3,i%3) for i in range(len(y))])
    h=tuple(np.concatenate(w) for w in zip(*data))
    return meta,h,np.concatenate(ys)
def keys(h,code,b):
    a,x,k,r=geometry(h)
    contact=(x[:,:,:,4:6].min(3).max(2)>.2)
    pairs=[tuple([int(t)]) for t in k]
    probe=a[:,1]
    key=np.column_stack([k,probe,np.floor(r/b+.5)]).astype(int)
    if code=='initial_exact':
        key=np.column_stack([key[:,:2],x[:,0,0,8:11]])
    elif code=='geometry':pass
    elif code=='count':key=np.column_stack([key,contact.sum(1)])
    elif code=='binding':key=np.column_stack([key,contact])
    else:raise ValueError(code)
    return key,contact,r

def groups(z,mask):
    bucket={}
    for i in np.flatnonzero(mask):
        bucket.setdefault(tuple(z[i]),[]).append(int(i))
    return bucket

def limits(z,y,mask):
    cells=groups(z,mask)
    oracle=int(y[mask].any(1).sum())
    all_pairs=0;disjoint=0;bound=0;multi=0
    for indices in cells.values():
        Y=y[indices]
        bound+=int(Y.sum(0).max())
        if len(indices)>1:multi+=len(indices)
        sol=Y[Y.any(1)]
        all_pairs+=len(sol)*(len(sol)-1)//2
        disjoint+=int(np.triu(sol@sol.T==0,1).sum())
    return dict(n=int(mask.sum()),cells=len(cells),rows_in_shared_cells=multi,
                oracle=oracle,common_action_ceiling=bound,excess_loss=oracle-bound,
                empirical_loss_pp=round(100*(oracle-bound)/int(mask.sum()),4),
                jointly_solvable_pairs=all_pairs,disjoint_pairs=disjoint)
def main():
    meta,h,y=previous()
    no=~np.take_along_axis(y,h[0],axis=1).any(1)
    rows=[]
    for group,mask in [('all',np.ones(len(y),bool)),('failed',no)]:
        for width in [5,10,20]:
            for code in ['geometry','count','binding']+(['initial_exact'] if width==10 else []):
                z,contact,r=keys(h,code,width)
                rows.append(dict(group=group,bin_mm=width if code!='initial_exact' else '',
                            representation=code,**limits(z,y,mask)))
    with open('development/coarse.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    z,c,r=keys(h,'count',10)
    out=[]
    model=Reader().fit(read('data/dev.npz'),np.load('data/dev_y.npz')['y'].astype(float))
    pred=model.choose(h)
    for bucket in groups(z,no&y.any(1)).values():
        for i,j in itertools.combinations(bucket,2):
            if (y[i]*y[j]).any() or not (c[i]!=c[j]).any():continue
            def detail(t):
                return dict(data=meta[t][0],scene=meta[t][1],slot=meta[t][2],
                    actions=sorted(h[0][t].tolist()),contact=c[t].astype(int).tolist(),
                    ray_mm=round(r[t],4),winners=np.flatnonzero(y[t]).tolist(),
                    model=int(pred[t]),success=int(y[t,pred[t]]))
            out.append(dict(ray_difference_mm=round(abs(r[i]-r[j]),4),a=detail(i),b=detail(j)))
    out.sort(key=lambda u:u['ray_difference_mm'])
    Path('development/coarse_pairs.json').write_text(json.dumps(out,indent=1)+'\n')
    print('Eligible disjoint examples',len(out))
    if out:print(out[0])
if __name__=='__main__':main()
