"""Exploratory controls for differences in the size of actual donor changes."""
from pathlib import Path
import time
import torch
import intervene as k
def arm(r,a,b,seq):
 assert a[2]==b[2]
 src,don=a[0],b[0]
 ix=[torch.tensor(r[g],device=k.dev)+1 for g in ('target','background','random')]
 record=[]
 def edit(j,pair):
    for side,t in enumerate(pair):
        x=t[0];y=don[j][side][0]
        t[1]=y
        e=torch.stack([y[:,ii,:]-x[:,ii,:] for ii in ix])
        norm=e.flatten(1).norm(dim=1);new=e*(norm.amin()/norm.clamp(min=1e-12))[:,None,None,None]
        for i,h in enumerate(ix):
            t[2+i][:,h,:]=y[:,h,:]
            t[5+i][:,h,:]+=new[i]
        t[8,:,1:257,:]=y[:,1:257,:]
        record.append(torch.stack([norm,(t[5:8]-x).flatten(1).norm(dim=1)]))
 z=k.evaluate(src,seq,edit,9,'all')
 norm=torch.stack(record)
 assert torch.allclose(norm[:,1],norm[:,0].amin(dim=1,keepdim=True),rtol=2.e-5,atol=1.e-5)
 return dict(norm=norm.tolist(),donor=k.dist(z,1)[0].mean(1).tolist(),effect=k.dist(z,0)[0].mean(1).tolist())
def main():
 k.load()
 for r in k.read('scenes/manifest.json')['rows']:
    start=time.time();f=Path('results/dose',r['name']+'.json')
    if f.exists():continue
    p=k.read('results/pairs/'+r['name']+'.json')
    xy=k.fetch(r)
    settings=[[k.prefill(x,r['instructions'][g]) for x in xy] for g in (r['choice'],1-r['choice'])]
    for a,b in zip(*settings):
        assert all(torch.equal(u[:,:,1:257],v[:,:,1:257]) for t,s in zip(a[0],b[0]) for u,v in zip(t,s))
    out=[]
    for x,y in settings:
        tv=(x[1].double().softmax(0)-y[1].double().softmax(0)).abs().sum()/2
        results=[]
        for j,(a,b) in enumerate([(x,y),(y,x)]):
            seq=torch.tensor(p['transplant'][j]['paths'],device=k.dev)[:,:6]
            results.append(arm(r,a,b,seq))
        out.append(dict(root_tv=float(tv),results=results))
    k.save(f,dict(name=r['name'],sha=r['sha256'],settings=out))
    print(r['name'],round(time.time()-start,2),flush=True)
if __name__=='__main__':main()
