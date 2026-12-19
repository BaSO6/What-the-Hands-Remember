from refit import *
from environment import *
from commit import pack
import sys,time
Z=XDIR
M0=stream(Z/'history.bin')
P=json.loads(Path('results/policies.json').read_text())
counts=json.loads(Path('tables/dev_counts.json').read_text())
H=256;T=4
QS=json.loads((Z/'questions.json').read_text());Q=len(QS)
def posterior(m):
    model=json.loads((Z/'fitted.json').read_text())[m]
    bank0=bank(Z/m/'roles.jsonl')
    A,B=map(np.stack,zip(*(features(bank0,t)for t in QS)))
    def predict(f):
        z=f['size'];s=(B[:,:,:z]if z else A[:,:,None])@np.array(f['coef'])
        return softmax(s,axis=1)
    simple=predict(model['simple']);fit=predict(model['best'])
    hard=np.eye(len(M))[A.argmax(1)]
    return dict(raw=hard,temp=simple,fit=fit,hard_fit=np.eye(len(M))[fit.argmax(1)])
def beliefs():
    # shape history, hypothesis. Pad to three hypothetical states.
    states=[];probs=[]
    for w,o in M0:
        z=conditions(w,o,(0,1,2),'queue',counts)
        assert 1<=len(z)<=3
        states.append([k for k,n in z]+[z[-1][0]]*(3-len(z)))
        probs.append([n for k,n in z]+[0]*(3-len(z)))
    p=np.array(probs,float)
    return np.array(states),p/p.sum(1,keepdims=True)
def acts():
    # For every hypothetical sign pattern, calculate what each rule requires.
    states,p=beliefs()
    abc=np.array([[roles(w,r)for r in M]for w,old in M0])
    signs=np.array([vec(k) for k in range(8)])[states]
    lo=np.take_along_axis(signs[:,None,:,:],abc[:,:,None,:],axis=3)
    a,b,c=lo.transpose(3,0,1,2)
    j=np.stack((np.zeros_like(a),1-a,1-c,2*(a==b)),axis=2)
    slots=np.take_along_axis(abc[:,:,None,None,:],j[...,None],axis=4)[...,0]
    correct=slots*2+np.take_along_axis(signs[:,None,None,:,:],slots[...,None],axis=-1)[...,0]
    return states,p,abc,signs,correct
ST,PR,ABC,SG,FUNC=acts()
# tree ids 0 no query, 1..3 one query, 4..6 query then distinguish the unresolved pair.
def plans(post):
    likelihood=np.einsum('qr,hrtsd->hqtsd',post,np.eye(6)[FUNC],optimize=True)
    score=likelihood*PR[:,None,None,:,None]
    act=np.zeros((H,Q,T,7,3),np.uint8)
    val=np.zeros((H,Q,T,7),float)
    cost=np.zeros((H,7),float)
    paths=np.zeros((H,7,3),np.uint8)
    pooled=score.sum(3)
    val[:,:,:,0]=pooled.max(-1)
    act[:,:,:,0,:]=pooled.argmax(-1)[...,None]
    for j in range(3):
        s=SG[:,:,j];cross=s.min(1)!=s.max(1)
        cost[:,1+j]=cost[:,4+j]=1
        paths[:,j+1]=paths[:,j+4]=j+1
        for v in range(2):
            match=s==v
            W=score*match[:,None,None,:,None]
            A=W.sum(3)
            val[:,:,:,1+j]+=A.max(-1)
            act[:,:,:,1+j,:]+=np.where(match[:,None,None,:],A.argmax(-1)[...,None],0).astype('uint8')
            for i in np.where(cross & ((match&(PR>0)).sum(1)==2))[0]:
                a,b=np.where(match[i]&(PR[i]>0))[0]
                u=int(np.where(SG[i,a]!=SG[i,b])[0][0])
                cost[i,4+j]+=PR[i,a]+PR[i,b]
                paths[i,j+4,match[i]]+=4*(1+u)
        val[:,:,:,4+j]=score.max(-1).sum(3)
        act[:,:,:,4+j,:]=score.argmax(-1)
        val[~cross,:,:,j+1]=val[~cross,:,:,j+4]=-100
        for i in np.where(cross)[0]:
            if PR[i,2]==0:act[i,:,:,4+j,2]=act[i,:,:,4+j,1]
    return val,cost,act,paths
def quote(val,cost,limit,n):
    # Round only for deterministic ties.
    def pick(lam,dev):
        s=slice(0,64)if dev else slice(None)
        return np.round(val[s,:,:,:n]-lam*cost[s,None,None,:n],11).argmax(-1)
    def use(lam):
        pol=pick(lam,True)
        return cost[np.arange(64)[:,None,None],pol].mean()
    if limit is None:return pick(0,False),0.,use(0)
    lo=0.;hi=1.1
    for j in range(40):
        mid=(hi+lo)/2
        if use(mid)>limit:lo=mid
        else:hi=mid
    return pick(hi,False),hi,use(hi)
def book(m,post,ctrl):
    # Use previous frozen prompt and the same posterior support. No new physical observations.
    top=post.argmax(-1);d=P[m]['queue']['book']
    dest=np.empty((H,Q,T,3),np.uint8)
    path=np.zeros_like(dest)
    for h,(w,o)in enumerate(M0):
        for j in set(top):
            perm=ABC[h,j]
            z=conditions(w,o,perm,'queue',counts)
            mat=d[pack(z)]
            selected=top==j
            for u,k in enumerate(ST[h]):
                kk=num(relative(vec(k),perm))
                for t in range(4):
                    r=mat[t][ctrl][kk];a=int(r[0])
                    dest[h,selected,t,u]=perm[a//2]*2+a%2
                    path[h,selected,t,u]=sum((1+int(perm[int(x)]))*4**l for l,x in enumerate(r[1:]))
    return dest,path
def nread(path):
    return ((path>0).astype(int)+(path>=4)+(path>=16))
def policy(m):
    S=posterior(m)
    out={};prices={}
    def put(name,a,p):
        assert a.shape==p.shape==(H,Q,T,3) and a.max()<6
        out[name+'_a']=a;out[name+'_p']=p
    for name in ('raw','hard_fit'):
        for b in ['prompt','risk','ours','shield','short']:
            put(name+'_'+b,*book(m,S[name],b))
    base=float((nread(out['raw_prompt_p'][:64])*PR[:64,None,None,:]).sum(-1).mean())
    limit=.47*base
    prices.update(target=limit,dev_prompt=base)
    for name,post in S.items():
        v,k,a,p=plans(post)
        for suff,cap,count in [('budget',limit,7),('one',limit,4),('free',None,7)]:
            policy,lam,usage=quote(v,k,cap,count)
            h=np.arange(H)[:,None,None]
            action=a[h,np.arange(Q)[None,:,None],np.arange(T)[None,None,:],policy]
            path=p[h,policy]
            assert np.allclose((nread(path)*PR[:,None,None,:]).sum(-1),k[h,policy])
            put(name+'_'+suff,action,path)
            prices[name+'_'+suff]=[float(lam),float(usage)]
        if name=='fit':
            # Same prompt paths as fitted hard. Replace the terminal action by the posterior optimum.
            path=out['hard_fit_prompt_p']
            u=np.einsum('qr,hrtsd->hqtsd',post,np.eye(6)[FUNC],optimize=True)
            res=[]
            for j in range(3):
                consistent=np.ones_like(path,dtype=bool)
                for d in [1,4,16]:
                    x=(path[...,j]//d)%4
                    for i in range(3):consistent&=((x[...,None]!=i+1)|(SG[:,None,None,:,i]==SG[:,None,None,j:j+1,i]))
                res.append((u*PR[:,None,None,:,None]*consistent[...,None]).sum(3).argmax(-1))
            put('fit_prompt',np.stack(res,axis=-1).astype('uint8'),path)
    # Check the policy never anticipates unseen readings.
    for key0 in list(out):
        if not key0.endswith('_p'):continue
        path=out[key0];act=out[key0[:-1]+'a']
        assert np.all(path%4==path[...,0:1]%4)
        for x,y in [(0,1),(0,2),(1,2)]:
            equal=np.ones((H,Q,T),bool)
            for step in [1,4,16]:
                j=(path[...,x]//step)%4
                assert not np.any(equal&(j!=(path[...,y]//step)%4))
                for i in range(3):equal&=((j!=i+1)|(SG[:,x,i,None,None]==SG[:,y,i,None,None]))
            assert not np.any(equal&(act[...,x]!=act[...,y]))
    out.update(S)
    return out,prices
if __name__=='__main__':
    check='--verify'in sys.argv; files=[]
    for m in ['gemma','qwen']:
        out,prices=policy(m)
        p=Z/m/'decisions.npz';f=Z/m/'prices.json'
        if check:
            with np.load(p)as d:
                for k,v in out.items():
                    assert np.allclose(v,d[k],atol=1e-9)if v.dtype.kind=='f'else np.array_equal(v,d[k]),k
        else:
            assert not p.exists()
            np.savez_compressed(p,**out);f.write_text(json.dumps(prices,indent=1))
        print(m,prices['dev_prompt'],prices['target'],prices['fit_budget'])
        files.extend([p,f,Z/m/'roles.jsonl'])
    files.extend([Z/'history.bin',Z/'questions.json',Z/'PROTOCOL.md',Z/'fitted.json',Path('run/explan.py'),Path('run/refit.py'),Path('results/frozen.json'),Z/'phys'/'bank.lock'])
    lock=Z/'lock.json'
    if not check:
        with lock.open('x')as f:json.dump(dict(t=time.time(),hashes={str(p):sha(p)for p in files}),f,indent=1)
    else:
        for p,d in json.loads(lock.read_text())['hashes'].items():assert sha(Path(p))==d
    print(sha(lock))
