"""Only this decoder reads RGB. Labels from the simulated rig are used on development data only."""
from PIL import Image
import numpy as np, io, json,sys,time,hashlib
from pathlib import Path
from seal import decode
from design import obs
CAMERAS=[(v,d) for v in range(6)for d in ([0]if v<3 else [1,2,0])]
def read(i,k,v,d):
    return (Path('rgb')/('%03d'%i)/('%d_%d_%d.jpg'%(k,v,d))).read_bytes()
def features(blob):
    # Silhouette and luminance traces from the rim and cup body. Center color contrast is robust to table brightness.
    pix=np.asarray(Image.open(io.BytesIO(blob)).convert('RGB'),dtype=np.int16)
    assert pix.shape==(144,288,3)
    neutral=((pix[:,:,0]-pix[:,:,2])<18)&(pix[:,:,1]>54)
    def small(y):return y.reshape(12,12,72,4).mean((1,3))
    return np.stack([small(neutral),small(neutral*pix[:,:,1]/230.)]).astype('float32').ravel()
def current(i,k):
    _,old=decode(MEM[2*i:2*i+2])
    return sum(int(x)<<j for j,x in enumerate(old))^k
def label(i,k,v,d):
    z=current(i,k)
    if v<3:return obs(z,v)
    if d:return obs(z+8*(d==1),v)
    return tuple(2*x-1 for x in obs(z,v))
def train():
    sums={};n={}
    for i in range(48):
        for k in range(8):
            for v,d in CAMERAS:
                key=(v,int(v>=3 and d==0),label(i,k,v,d))
                sums[key]=sums.get(key,0)+features(read(i,k,v,d)).astype(float)
                n[key]=n.get(key,0)+1
    data={}
    for v,d in CAMERAS:
        tag='%s_%s'%(v,int(v>=3 and d==0))
        kk=sorted(r for r in sums if r[:2]==(v,int(v>=3 and d==0)))
        data['labels'+tag]=np.array([key[2] for key in kk],np.int8)
        data['proto'+tag]=np.stack([sums[key]/n[key]for key in kk]).astype('float32')
    return data
def decode_rgb(im,v,model,centered=False):
    tag='%s_%s'%(v,int(v>=3 and centered))
    x=features(im)
    dist=((model['proto'+tag]-x)**2).sum(1)
    j=int(np.argmin(dist))
    return tuple(int(v)for v in model['labels'+tag][j]),float(np.partition(dist,1)[1]-dist[j])
def batch(low,high,model):
    a=np.full((high-low,8,6,3,3),9,np.int8)
    margin=np.zeros((high-low,8,6,3),np.float32);H=hashlib.sha256()
    for i in range(low,high):
        for k in range(8):
            for v,d in CAMERAS:
                blob=read(i,k,v,d);H.update(blob)
                val,j=decode_rgb(blob,v,model,centered=d==0)
                a[i-low,k,v,d,:len(val)]=val
                margin[i-low,k,v,d]=j
    return a,margin,H.hexdigest()
MEM=Path('tables/memory.bin').read_bytes()
if __name__=='__main__':
    p=Path('results/vision.npz')
    if sys.argv[1]=='train':
        model=train()
        a,z,sha=batch(48,64,model)
        for v,d in CAMERAS:
            err=sum(tuple(a[i-48,k,v,d,:len(y)])!=y for i in range(48,64) for k in range(8)for y in [label(i,k,v,d)])
            print('dev',v,d,err,128,'min gap',z[:,:,v,d].min())
        np.savez_compressed(p,**model)
    else:
        model=dict(np.load(p))
        a,z,sha=batch(64,256,model)
        print('held RGB SHA',sha)
        if sys.argv[1]=='verify':
            old=np.load('results/readouts.npz')
            assert np.array_equal(old['a'],a) and str(old['sha'])==sha
        else:np.savez_compressed('results/readouts.npz',a=a,gap=z,sha=sha)
