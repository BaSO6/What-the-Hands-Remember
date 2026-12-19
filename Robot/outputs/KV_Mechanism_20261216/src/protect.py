"""Pre-intervention scores and equal-byte intervention on held-out paths, last-layer image KV."""
from pathlib import Path
import sys,time
import numpy as np,torch
import intervene as k
from codec import pack,unpack,quant
def groups(pair):
 b,h,n,d=pair[0].shape
 v=torch.stack([t[:,:,1:257,:] for t in pair],1)
 return v.reshape(b,2,h,4,4,4,4,d).permute(0,1,3,5,2,4,6,7).reshape(b,32,-1)
def restore(pair,tiles):
 b,h,n,d=pair[0].shape
 vis=tiles.reshape(b,2,4,4,h,4,4,d).permute(0,1,4,2,5,3,6,7).reshape(b,2,h,256,d)
 return tuple(torch.cat((t[:,:,:1],vis[:,s],t[:,:,257:]),2) for s,t in enumerate(pair))
def gradients(kv,paths):
 x=k.start(kv,paths[:,:6])
 with torch.enable_grad():
    pair=tuple(k.replicate(t,len(paths)).requires_grad_() for t in kv[-1])
    h,att=k.layer(len(kv)-1,x,pair,True)
    ll=k.logscore(k.finish(h),paths)
    grad=torch.autograd.grad(ll.sum(),pair)
 vis=att.detach()[:,:,:,1:257].mean((1,2))
 return groups(grad),vis.reshape(-1,4,4,4,4).sum((2,4)).flatten(1)
def estimate(kv,z,seed):
 seq=k.trajectory(kv,z,16,seed)
 greedy=k.trajectory(kv,z,1,0,greedy=True)
 grad,att=gradients(kv,torch.cat((seq,greedy)))
 x=groups(kv[-1])[0]
 assert all(torch.equal(t,u) for t,u in zip(kv[-1],restore(kv[-1],x[None])))
 errs=[quant(x,b,64,fit=1,check=True)[0]-x for b in [2,3]]
 def proj(e):return (grad*e).double().sum(-1).square()
 f=proj(errs[0])-proj(errs[1])
 gain=errs[0].square()-errs[1].square()
 methods=dict(norm=x.norm(dim=1),variance=x.var(1),mse=gain.mean(1),attention=att[:-1].mean(0).repeat(2),
    greedy=f[-1],diagonal=(grad[:-1].square().mean(0)*gain).double().sum(1),joint=f[:-1].mean(0))
 assert all(t.shape==(32,) and torch.isfinite(t).all() for t in methods.values())
 return dict(scores={m:t.tolist() for m,t in methods.items()},paths=seq.tolist(),greedy=greedy[0].tolist())
def plan(values,x):
 code=torch.zeros(32,dtype=torch.uint8,device=x.device)
 idx=np.argsort(-np.array(values),kind='stable')[:16].tolist()
 code[idx]=1
 buf=pack(code,1)
 mask=unpack(buf,1,code.shape).bool()
 assert buf.numel()==4 and torch.equal(code,mask.byte())
 out=torch.empty_like(x);cost=buf.numel()
 for flag in [False,True]:
    y,c=quant(x[mask==flag],2+int(flag),64,fit=1,check=True)
    cost+=c;out[mask==flag]=y
 assert cost==x.numel()*3//8+4
 return out,cost,idx
def assess(kv,z,scores,seed):
 test=k.trajectory(kv,z,16,seed)
 hidden=k.start(kv,test[:,:6])
 x=groups(kv[-1])[0]
 low,hi=[quant(x,b,64,fit=1,check=True)[0] for b in [2,3]]
 methods={}
 cases=[]
 for key,v in scores.items():
    out,c,idx=plan(v,x)
    methods[key]=dict(bytes=c,top=idx)
    cases.append(out)
 # Check single-group interventions and each multi-group policy on the same rollouts.
 for trial in [low,hi]:
    for j in range(32):
        a=x.clone();a[j]=trial[j];cases.append(a)
 cost=[];tv=[];batch=8
 for i in range(0,len(cases),batch):
    block=cases[i:i+batch];n=len(block)
    tiles=torch.stack([x,x]+block+[x]*(batch-n))
    pair=restore(tuple(t.expand(batch+2,-1,-1,-1) for t in kv[-1]),tiles)
    h=k.layer(len(kv)-1,hidden.repeat(batch+2,1,1),tuple(t.repeat_interleave(len(test),0) for t in pair))
    logits=k.finish(h).view(batch+2,len(test),6,-1)
    assert torch.equal(logits[0],logits[1])
    a,b=k.dist(logits);cost+=a[2:2+n].mean(1).tolist();tv+=b[2:2+n].mean(1).tolist()
    del h,logits,a,b
 assert len(cost)==len(methods)+64
 for j,key in enumerate(methods):
    methods[key].update(kl=cost[j],tv=tv[j])
 return dict(evaluation=test.tolist(),methods=methods,kl2=cost[-64:-32],kl3=cost[-32:],tv2=tv[-64:-32],tv3=tv[-32:])
def entries(rows):
 rng=np.random.default_rng(48763);keys={}
 for t in sorted(set(r['task'] for r in rows)):
    for c in range(2):
        ix=np.array([i for i,r in enumerate(rows) if r['task']==t and r['choice']==c])
        assert len(ix)==8
        mix=rng.permutation(ix)
        while (mix==ix).any():mix=rng.permutation(ix)
        keys.update(dict(zip(ix,mix)))
 for i,r in enumerate(rows):
    for j in (0,1):
        uid=r['name']+str(j)
        yield i*2+j,r,j,uid,rows[keys[i]]['name']+str(j),r['name']+str(1-j)
def main():
 k.load()
 rows=k.read('scenes/manifest.json')['rows'];assert len(rows)==64
 def path(a):return Path('results/pred',a+'.json')
 for phase in ('pred','measure'):
    for idx,r,j,uid,shuf,cross in entries(rows):
        f=Path('results',phase,uid+'.json')
        if f.exists():continue
        start=time.time()
        im=k.fetch(r)[j];kv,z,_=k.prefill(im,r['instructions'][r['choice']])
        if phase=='pred':
            rec=estimate(kv,z,287201+idx)
        else:
            scores=k.read(path(uid))['scores']
            for control,a in [('shuffle',shuf),('other',cross)]:
                scores[control]=k.read(path(a))['scores']['joint']
            rec=assess(kv,z,scores,8711634+idx)
        rec.update(shuffle=shuf,other=cross,uid=uid,sha=r['sha256'])
        k.save(f,rec)
        print(phase,idx,uid,round(time.time()-start,2),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
if __name__=='__main__':main()
