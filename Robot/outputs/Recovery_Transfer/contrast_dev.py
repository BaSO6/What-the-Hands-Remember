"""Training-only examination of how to expose witnesses and attribution to tree splits."""
import csv,sys
from compact_chart import *
from sklearn.ensemble import ExtraTreesRegressor as ET

def targets(h,y,contrast,attribute,sigma=10.):
    z=window(h,y).astype(float)
    if contrast=='off':C=z
    else:
        j=z.reshape(len(y),-1)
        r=M.geometry(h)[-1]+4-M.POS[chart(h)[:,1]]
        mask=j.any(1)
        kernel=np.exp(-.5*((r[:,None]-r[None,:])/sigma)**2)
        kernel*=mask[:,None]&mask[None,:]&(~np.eye(len(y),dtype=bool))
        if contrast=='witness':
            kernel*=(j@j.T==0)
        elif contrast=='random':kernel=(kernel>0).astype(float)
        elif contrast!='close':raise KeyError(contrast)
        kernel=kernel/np.maximum(1e-10,kernel.sum(1)[:,None])
        C=np.round(z-(kernel@j).reshape(z.shape),6)
    # For each action, one-factor contrasts holding first grip, then position.
    row=C-C.mean(2)[:,:,None]
    col=C-C.mean(1)[:,None,:]
    if attribute=='off':aux=C
    elif attribute=='avg':aux=(row+col)*.5
    elif attribute=='two':aux=np.concatenate((row,col),axis=2)
    elif attribute=='pos':aux=col
    elif attribute=='profile':aux=row
    elif attribute=='plain':return z
    else:raise KeyError(attribute)
    return np.concatenate((z,aux),axis=2)

def model(t,y,X,contrast,attribute,seed,leaf=3):
    u=targets(t,y,contrast,attribute)
    n=3*len(X)
    return ET(n_estimators=66,min_samples_leaf=leaf,max_features=.55,random_state=seed,n_jobs=1).fit(
        X.reshape(n,-1),u.reshape(n,-1))

def decode(Z,indices):
    n=len(indices)
    Q=np.full((n,15),-np.inf)
    Q[np.arange(n)[:,None,None],indices]=Z
    return Q.argmax(1)

def sweep():
    t,y,_=get('dev')
    tags=['legacy','design','tuning'];tests=[get(name) for name in tags]
    h=tuple(np.concatenate([v[j] for v,_,_ in tests]) for j in (0,1))
    ids=window(h);results=[]
    for feat in ('focused','sense','extra','geom_touch'):
        X=components(t,feat)
        T=components(h,feat)
        for contrast in ('off','close','witness'):
            for attribute in ('plain','off','avg','two','pos','profile'):
                if attribute in ('plain','off') and contrast!='off' and attribute=='plain':continue
                if contrast=='off' and attribute=='off':continue
                for seed in (M.SEED,M.SEED+1,M.SEED+2):
                    estimator=model(t,y,X,contrast,attribute,seed)
                    Z=estimator.predict(T.reshape(3*len(T),-1)).reshape(len(T),3,-1)
                    total=Z[:,:,:3]
                    addition=Z[:,:,3:] if Z.shape[2]>3 else None
                    if addition is not None and addition.shape[2]==6:
                        addition=.5*(addition[:,:,:3]+addition[:,:,3:])
                    for strength in ([0.,.25] if addition is not None else [0.]):
                        scores=total if not strength else total+strength*addition
                        z=decode(scores,ids)
                        results.append(dict(feat=feat,contrast=contrast,attribute=attribute,seed=seed,
                            strength=strength,**count(tags,tests,z)))
        print(feat,'computed',flush=True)
    with open('compact/contrast.csv','w',newline='') as f:
        writer=csv.DictWriter(f,list(results[0]),lineterminator='\n');writer.writeheader();writer.writerows(results)
if __name__=='__main__':sweep()
