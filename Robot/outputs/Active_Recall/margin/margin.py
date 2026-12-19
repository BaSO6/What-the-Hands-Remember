"""Read-only sensor transfer, no endpoint access. Use --verify to compare to saved output."""
from pathlib import Path
from itertools import combinations
import sys, math, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'phys'/'sensors.npy'
SHA='e27b0fa1995416e508a8adb435871f03ad3882a4ecfba3f942c7538700e38dc2'
PROTOCOL='3207b1a449c94114c757f31131113099097fd41006e677efb6123a4b27141cc4'
SD=10.; LAM=(10/40)**2
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def put(p,data,verify):
    if verify:assert p.read_bytes()==data,p
    else:
        with p.open('xb')as f:f.write(data)
def putj(p,obj,verify):
    put(p,(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode(),verify)
def kernel(shift):
    gaps=np.linspace(0,2,9)[:,None]+shift-np.arange(3)
    u=np.exp(-0.5*(gaps/.60)**2)
    return u/u.sum(1,keepdims=True)
def sample(X,noise,shift):
    return X@kernel(shift).T + noise
def indices(b):
    return np.array(list(combinations(range(9),b)),int)
def candidates(k,j,est,cov,X,Y):
    ix=indices(k)
    W=np.zeros((len(ix),9),float)
    tab=[]
    for i,s in enumerate(ix):
        H=kernel(0)[s]; c=H[:,j];B=np.delete(H,j,axis=1)
        t=c-B@(np.linalg.pinv(B)@c)
        margin=float(np.linalg.norm(t))
        assert margin>1e-8
        if est=='ols':
            v=t/(t@t)
            assert np.max(np.abs(v@H-np.eye(3)[j]))<1.e-7 and abs(np.linalg.norm(v)*margin-1)<1e-7
        else:v=np.linalg.solve(H.T@H+LAM*np.eye(3),H.T)[j]
        W[i,s]=v
        covs=cov[np.ix_(s,s)]
        tab.append(dict(r=margin,sensitivity=np.linalg.norm(c),variance=np.trace(covs),volume=np.linalg.slogdet(np.eye(k)+covs/SD**2)[1]))
    pred=Y.reshape(-1,9)@W.T
    truth=X.reshape(-1,3)[:,j,None]>0
    for d,u in zip(tab,np.mean((pred>0)==truth,axis=0)):d['dev']=float(u)
    chosen={n:int(np.argmax(np.round([d[n]for d in tab],10)))for n in tab[0]}
    return W,chosen,tab
def make(verify):
    assert digest(SRC)==SHA and digest(ROOT/'protocol.md')==PROTOCOL
    x=np.load(SRC,mmap_mode='r')
    assert x.shape==(256,8,3)
    eps=np.random.Generator(np.random.PCG64(19260401)).normal(size=(256,8,9))*SD
    dev=x[:64];y=sample(dev,eps[:64],0)
    cov=np.cov(y.reshape(-1,9).T)
    plans={};Wmap={}
    for est in ['ols','ridge']:
        for k in [3,4,9]:
            for j in range(3):
                W,chosen,tab=candidates(k,j,est,cov,dev,y)
                name=f'{est}_{k}_{j}'
                Wmap[name]=W
                plans[name]=dict(chosen=chosen,scores=[{k:round(float(x),8)for k,x in d.items()}for d in tab],
                       channels=indices(k).tolist(),weights=W.round(9).tolist())
    putj(ROOT/'design.json',plans,verify)
    # All channel subsets and both estimators are frozen before forming test readings.
    blocks=[];theory={}
    for block,shift in [('matched',0.),('drift',.15)]:
        obs=sample(x[64:],eps[64:],shift).reshape(-1,9)
        for est in ['ols','ridge']:
            for k in [3,4,9]:
                for j in range(3):
                    n=f'{est}_{k}_{j}';W=Wmap[n]
                    score=W@obs.T
                    assert np.min(np.abs(score))>1e-11
                    blocks.append(np.packbits(score>0).tobytes())
                    if block=='matched' and est=='ols':
                        # Only after plans have been frozen. Gaussian sign probability.
                        truth=np.abs(x[64:,:,j].reshape(-1))
                        vals=np.outer(1./(SD*np.sqrt(2)*np.linalg.norm(W,axis=1)),truth)
                        p=np.fromiter((math.erf(float(v))for v in vals.ravel()),float).reshape(vals.shape)
                        theory[n]=(.5+.5*p.mean(1)).round(8).tolist()
    put(ROOT/'predictions.bin',b''.join(blocks),verify)
    putj(ROOT/'gaussian.json',theory,verify)
    paths=['protocol.md','margin.py','design.json','predictions.bin','gaussian.json']
    putj(ROOT/'sealed.json',dict(sensors=SHA,files={f:digest(ROOT/f)for f in paths}),verify)
    print('frozen predictions',digest(ROOT/'sealed.json'))
def data():
    lock=json.loads((ROOT/'sealed.json').read_text())
    assert lock['sensors']==digest(SRC)
    for f,h in lock['files'].items():assert digest(ROOT/f)==h
    plans=json.loads((ROOT/'design.json').read_text())
    v=np.unpackbits(np.fromfile(ROOT/'predictions.bin',dtype=np.uint8));off=0
    data={}
    for block in ['matched','drift']:
        for est in ['ols','ridge']:
            for k in [3,4,9]:
                n=len(indices(k));pred=[]
                for j in range(3):
                    chunk=n*192*8
                    pred.append(v[off:off+chunk].reshape(n,192,8))
                    off+=chunk
                pred=np.stack(pred,axis=-1)
                if k==9:
                    data[block,est,k,'all']=pred
                else:
                    data[block,est,k,'random']=pred
                    for method in ['r','sensitivity','variance','volume','dev']:
                        data[block,est,k,method]=np.stack([pred[plans[f'{est}_{k}_{j}']['chosen'][method],:,:,j]for j in range(3)],axis=-1)[None]
    assert off==len(v)
    return data
if __name__=='__main__':make('--verify'in sys.argv)
