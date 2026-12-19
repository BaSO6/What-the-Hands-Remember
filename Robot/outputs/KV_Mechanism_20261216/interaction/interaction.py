"""A direct test of cross terms on previously archived pre-intervention samples."""
from pathlib import Path
import numpy as np,torch,sys,time,hashlib
sys.path.insert(0,str(Path.cwd()/'src'))
import protect as lib
import intervene as k
home=Path(__file__).resolve().parent
def masks(i):
 rng=np.random.default_rng(2446100+i)
 rows=[]
 for j in range(12):
    left=rng.permutation(16);right=16+rng.permutation(16)
    base=np.zeros(32,dtype=int);base[left[:8]]=1;base[right[:8]]=1
    for a,b in [(0,0),(1,0),(0,1),(1,1)]:
        x=base.copy()
        if a:x[left[[0,8]]]=[0,1]
        if b:x[right[[0,8]]]=[0,1]
        rows.append(x)
 r=np.stack(rows)
 assert (r.sum(1)==16).all() and (r[:,:16].sum(1)==8).all()
 return r
def score(proj,plans):
 # path x group x width -> choice x path x group
 z=proj[:,:,0][None]+plans[:,None,:]*(proj[:,:,1]-proj[:,:,0])[None]
 return .5*np.square(z).sum(2).mean(1),.5*np.square(z.sum(2)).mean(1)
def make_plans(i,proj):
 panel=masks(i)
 highK=np.r_[np.ones(16,int),np.zeros(16,int)]
 gain=(.5*np.square(proj).mean(0))@np.array([1.,-1.])
 top=np.zeros(32,dtype=int);top[np.argsort(-gain,kind='stable')[:16]]=1
 choice=top.copy();steps=0
 while True:
    u,v=np.where(choice==1)[0],np.where(choice==0)[0]
    order=np.repeat(choice[None],257,0)
    order[np.arange(1,257),np.repeat(u,16)]=0
    order[np.arange(1,257),np.tile(v,16)]=1
    idx=score(proj,order)[1].argmin()
    if not idx:break
    choice=order[idx].copy();steps+=1
    assert steps<=100
 plans=np.vstack((panel,highK,top,choice))
 diag,full=score(proj,plans)
 def second(z):
    a=z[:48].reshape(-1,4)
    return a[:,3]-a[:,2]-a[:,1]+a[:,0]
 contrast=panel.reshape(12,4,32)
 delta=proj[:,:,1]-proj[:,:,0]
 exact=(((contrast[:,1]-contrast[:,0])@delta.T)*((contrast[:,2]-contrast[:,0])@delta.T)).mean(1)
 assert np.allclose(second(diag),0,rtol=0,atol=1e-12)
 assert np.allclose(second(full),exact,rtol=1e-9,atol=1e-12)
 assert (plans.sum(1)==16).all() and full[-1]<=full[-2]+1.e-14
 return dict(proj=proj.tolist(),plans=plans.tolist(),add=diag.tolist(),full=full.tolist(),exact=exact.tolist(),swaps=steps)
def predict(i,kv,z,uid):
 rec=k.read('results/pred/'+uid+'.json')
 assert rec['uid']==uid
 seq=torch.tensor(rec['paths'],device='cuda');greedy=torch.tensor(rec['greedy'],device='cuda')[None]
 assert tuple(seq.shape)==(16,7)
 grad,_=lib.gradients(kv,torch.cat((seq,greedy)))
 x=lib.groups(kv[-1])[0]
 a=[lib.quant(x,b,64,fit=1,check=True)[0]-x for b in [2,3]]
 proj=torch.stack([(grad[:-1]*e).double().sum(-1)for e in a],-1).cpu().numpy()
 pred=make_plans(i,proj)
 gain=.5*(proj[:,:,0]**2-proj[:,:,1]**2).mean(0)
 err=np.max(abs(2*gain-rec['scores']['joint']))
 assert np.allclose(2*gain,rec['scores']['joint'],rtol=1e-6,atol=1e-11),err
 pred.update(uid=uid,prior_error=float(err),support=rec['paths'])
 return pred
def measure(i,kv,z,uid,ref):
 seq=k.trajectory(kv,z,32,11948000+i)
 h0=k.start(kv,seq[:,:6])
 x=lib.groups(kv[-1])[0];codes=[]
 for plan in ref['plans']:
    y,c,j=lib.plan(plan,x)
    assert c==786436 and j==np.flatnonzero(plan).tolist()
    codes.append(y)
 dist=[];B=4
 for i0 in range(0,len(codes),B):
    actual=codes[i0:i0+B]
    tiles=torch.stack([x,x]+actual+[x]*(B-len(actual)))
    pair=lib.restore(tuple(t.expand(B+2,-1,-1,-1)for t in kv[-1]),tiles)
    y=k.layer(31,h0.repeat(B+2,1,1),tuple(t.repeat_interleave(len(seq),0)for t in pair))
    logits=k.finish(y).view(B+2,len(seq),6,-1)
    assert torch.equal(logits[0],logits[1])
    kl,_=k.dist(logits)
    assert kl[1].max()==0 and torch.isfinite(kl).all()
    dist.extend(kl[2:2+len(actual)].tolist())
    del logits,y,kl
 assert np.array(dist).shape==(51,32)
 return dict(uid=uid,eval_paths=seq.tolist(),kl=dist,bytes=c,prediction=k.digest(home/'pred'/(uid+'.json')))
def main():
 k.load()
 data=k.read('scenes/manifest.json')['rows'];assert len(data)==64
 for phase in ['pred','measure']:
    if phase=='measure':
        pred=sorted((home/'pred').glob('*.json'));assert len(pred)==128
        proof=''.join(k.digest(f)+'  pred/'+f.name+'\n' for f in pred)
        mark=home/'pred.sha'
        if mark.exists():assert mark.read_text()==proof
        else:mark.write_text(proof)
    for i,r,j,uid,_,_ in lib.entries(data):
        f=home/phase/(uid+'.json')
        if f.exists():continue
        tic=time.monotonic()
        im=k.fetch(r)[j];kv,z,_=k.prefill(im,r['instructions'][r['choice']])
        rec=predict(i,kv,z,uid) if phase=='pred' else measure(i,kv,z,uid,k.read(home/'pred'/f.name))
        rec.update(index=i,view=j,group=[r['task'],r['choice']],pair=r['name'],scene=r['sha256'])
        k.save(f,rec)
        del kv,z
        print(phase,i,uid,round(time.monotonic()-tic,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
if __name__=='__main__':main()
