from trajectory import *
def path(d,seed,p,freeze=17,reference=None):
    a,b=init(seed)
    ma,va=torch.zeros_like(a),torch.zeros_like(a)
    mb,vb=torch.zeros_like(b),torch.zeros_like(b)
    for s in range(1,17):
        if s>=freeze:
            c,t=logits(d.k,(a,b))
            q,r=reference[s-1]
            m=p.sum(1)
            # Gradient wrt current logits uses the reference probabilities; keep prefix occupancy m.
            obj=.5*((c*(q-m)).sum(-1)+(t*(m[:,None]*r-p)).sum((-1,-2))).mean()
        else:obj=loss(d.k,(a,b),p)
        ga,gb=torch.autograd.grad(obj,(a,b),create_graph=p.requires_grad)
        if s==1:a=a*(1-lr*wd)
        else:a,ma,va=advance(a,ma,va,ga,s)
        b,mb,vb=advance(b,mb,vb,gb,s)
    return probe(d.pan,(a,b))
def run(tag):
    pan=data(tag)
    out=[];start=time.time()
    for seed in P['seeds']:
        for k in range(32):
            d=Design(pan,k,0)
            ref=stock(d,seed,d.p0,steps=range(1,17))
            ref[0]=tuple(v.detach() for v in init(seed))
            points=[tuple(t.softmax(-1) for t in logits(d.k,ref[s])) for s in range(16)]
            n=d.p0[0];c=d.p1[0]
            mid=c.sum(1,keepdim=True)*n/n.sum(1,keepdim=True)
            base=probe(pan,ref[16]);full=probe(pan,stock(d,seed,d.p1)[16])
            a=probe(pan,stock(d,seed,mid[None])[16])
            col=jvp(lambda p:path(d,seed,p),n,mid-n)[1]
            ico=jvp(lambda p:path(d,seed,p),n,c-mid)[1]
            vals={'color':col,'icon':ico,'actual_color':a-base,'actual_icon':full-a,'truth':full-base}
            for period in [1,11]:
                z,f=jvp(lambda p:path(d,seed,p,period,points),n,c-n)
                assert abs(z-base).max()<1e-9
                v=path(d,seed,c,period,points)-base
                vals['fb_freeze'+str(period)]=f
                vals['y_freeze'+str(period)]=v
                vals['neutral_err'+str(period)]=(z-base).abs()
            out.append(frame(tag,seed,k,**vals))
        print('feedback',tag,seed,time.time()-start,flush=True)
    pd.concat(out).to_csv(RES/f'feedback_{tag}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
