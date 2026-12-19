from common import *
def target_residual(pan):
    x=torch.cat([pan.probe[0],pan.ctl[0]])
    h=torch.cat([pan.probe[1],pan.ctl[1]]).requires_grad_()
    s=scores((x,h),None,2)
    y=(s[:32]-s[32:].mean(0))[pan.n,pan.labels]
    # Skip all zero rows of the residual derivatives on other targets.
    r=[]
    for j,val in enumerate(y):
        z=torch.autograd.grad(val,h,retain_graph=True)[0]
        r.append(torch.cat([z[2*j:2*j+2],z[64:]]).flatten(0,1))
    return torch.stack(r),torch.stack([torch.cat([x[2*j:2*j+2],x[64:]]).flatten(0,1) for j in range(32)])
def factors(d,a,dp,T,X):
    # Direct residual gradients, independent of differentiation through LoRA.
    src=[]
    for (x,h),prob in zip((d.k,d.a),dp):
        v=h.detach().requires_grad_(True)
        src.append(torch.autograd.grad(-loss((x,v),None,prob)/2,v)[0].flatten(0,1))
    src=torch.cat(src)
    inp=torch.cat([d.k[0],d.a[0]]).flatten(0,1)
    backward=T@src.T
    forward=(X@a.T)@(inp@a.T).T
    parts=4*backward*forward
    return parts.sum((1,2)),parts.abs().sum((1,2))
def capture(tag):
    pan=data(tag);T,X=target_residual(pan)
    outputs=[];interventions=[];params={};candidates=[];tim=time.time()
    for seed in P['seeds']:
        gf=gradients(pan,seed)
        a=init(seed)[0].detach()
        for i in range(32):
            d=Design(pan,i,1)
            pairs,err=perturbed(pan,i,tag)
            for cycle in (0,1):
                p0,p1=[x.roll((cycle,cycle),(-1,-2)) for x in (d.p0,d.p1)]
                assert torch.equal(p0.sum(0),p1.sum(0))
                g=gradient(pan,d,seed,p1-p0)
                pred=gf@g
                fac,gross=factors(d,a,p1-p0,T,X)
                assert (pred[1]-fac).abs().max()<1e-10
                cos=F.normalize(gf,dim=-1)@F.normalize(g,dim=0)
                for opt in ('adam','sgd'):
                    for rot in ([False,True] if not cycle else [False]):
                        left,right=[stock(d,seed,p,opt,rot,(1,16)) for p in (p0,p1)]
                        first=pan.measure(right[1])-pan.measure(left[1])
                        y=pan.measure(right[16])-pan.measure(left[16])
                        dot=gf@((right[1][1]-left[1][1])@(h4() if rot else torch.eye(4))).flatten()
                        outputs.append(frame(tag,seed,i,cycle=cycle,opt=opt,rot=int(rot),raw=y[0],adjusted=y[1],
                            step1=first[1],step1raw=first[0],grad=pred[1],grad_raw=pred[0],cos=cos[1],
                            update_projection=dot[1],factor=fac,gross=gross,factor_err=(fac-pred[1]).abs()))
                        if cycle==0 and opt=='adam':
                            if i in [0,16]:
                                for label,ab in zip(['N','C'],[left[16],right[16]]):
                                    for n,v in zip(['a','b'],ab):params[f'{seed}_{i}_{int(rot)}_{label}_{n}']=v.contiguous()
                            if rot:continue
                            for mode,pair in pairs.items():
                                v=measure(pair,pan,right[16])-measure(pair,pan,left[16])
                                truth=v[pan.n,pan.labels]
                                if mode=='intact':assert (truth-y[1]).abs().max()<1e-10
                                candidates.append(v.numpy())
                                interventions.append(frame(tag,seed,i,mode=mode,effect=truth,strength=v.abs().mean(1),geometry_error=err))
        print(tag,seed,time.time()-tim,flush=True)
    pd.concat(outputs).to_csv(RES/f'optimizer_{tag}.csv',index=False)
    pd.concat(interventions).to_csv(RES/f'activation_{tag}.csv',index=False)
    np.savez_compressed(RES/f'candidates_{tag}.npz',values=np.array(candidates).reshape(2,32,5,32,16))
    save_file(params,str(RES/f'replay_{tag}.safetensors'))
if __name__=='__main__':
    for tag in sys.argv[1:] or 'ABC':capture(tag)
