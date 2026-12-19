from pathlib import Path
import sys,json
import numpy as np
D=Path('external/confirm')
rng=np.random.default_rng(92174)
bs=rng.multinomial(120,np.ones(120)/120,10000)/120
def stats(x):
    a=x.reshape(120,-1).mean(1)
    return dict(mean=float(a.mean()),ci=np.percentile(bs@a,[2.5,97.5]).tolist(),total=int(x.size),sum=float(x.sum()))
def one(m,k):
    z=np.full((120,2,2,2),np.nan);raw=np.zeros_like(z)
    for line in (D/(m+k+'.jsonl')).read_text().splitlines():
        r=json.loads(line);i=tuple(r['id']);assert np.isnan(z[i])
        z[i]=r['scores'][0]-r['scores'][1]
        raw[i]={k[0]:1,k[1]:-1}.get(r['raw'].strip(),0)
    assert np.isfinite(z).all()
    sign=np.array([[1,-1],[-1,1]])[None,:,:,None]
    v=z*sign
    y=(np.sign(v)+1)/2
    flip=v[...,0]*v[...,1]<0
    return dict(flip=flip,accuracy=y,front=y[...,0],back=y[...,1],tie=v==0,valid=raw!=0,raw_flip=raw[...,0]*raw[...,1]<0,all_wrong=(v<0).all((1,2,3)),reverse=(np.sign(v.mean(2))+1)/2,query4=(np.sign(v.mean((2,3)))+1)/2)
def test():
    out={}
    for m in ['gemma','qwen','intern']:
        d1=one(m,'12');d2=one(m,'AB')
        r=out[m]=dict(digit={k:stats(x)for k,x in d1.items()},letter={k:stats(x)for k,x in d2.items()},digit_minus_letter={k:stats(x.astype(float)-d2[k].astype(float))for k,x in d1.items()})
        print(m)
        for k in ['digit','letter','digit_minus_letter']:
            print(k, {n:round(v['mean']*100,3)for n,v in r[k].items()},r[k]['flip']['ci'])
    return out
if __name__=='__main__':
    r=test();p=D/'results.json'
    if '--verify'in sys.argv:
        from check_platform import compare
        assert compare(r,json.loads(p.read_text()))<1e-9
    else:
        with p.open('x') as f:json.dump(r,f,indent=1)
