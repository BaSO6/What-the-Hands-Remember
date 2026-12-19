from core import *
import pandas as pd,sys
extra=read('design/facts_extra.json')
D.update(extra)
C.update({k:v.double() for k,v in load_file(str(W/'cache_extra.safetensors')).items() if k not in ('head','scale')})
for line in (R/'followup_locked.sha256').read_text().splitlines():
    z,path=line.split('  ');assert sha(R/path)==z
class Design:
    def __init__(self,pan,i,bal):
        self.pan,self.i,self.bal=pan,i,bal
        self.k=pan.pair(i)
        self.a=tuple(v[2*(i//4):2*(i//4)+2] for v in feature('anchor_train'))
        pn,pc=pan.n0[i],pan.n1[i]
        self.p0=torch.stack([pn,pc]) if bal else pn[None]
        self.p1=torch.stack([pc,pn]) if bal else pc[None]
        self.dp=self.p1-self.p0
        if bal: assert torch.equal(self.p1.sum(0),self.p0.sum(0))
    def obj(self,ab,p):
        if not self.bal:return loss(self.k,ab,p[0])
        return (loss(self.k,ab,p[0])+loss(self.a,ab,p[1]))/2
    def predict(self,seed,gf):
        a,b=init(seed)
        p=self.p0.clone().requires_grad_(True)
        dg=torch.autograd.grad(-self.obj((a,b),self.dp),b)[0].flatten()
        cos=F.normalize(gf,dim=-1)@F.normalize(dg,dim=0)
        ma,va=torch.zeros_like(a),torch.zeros_like(a)
        mb,vb=torch.zeros_like(b),torch.zeros_like(b)
        for s in range(1,17):
            ga,gb=torch.autograd.grad(self.obj((a,b),p),(a,b),create_graph=True)
            if s==1:a=a*(1-lr*wd)
            else:a,ma,va=advance(a,ma,va,ga,s)
            b,mb,vb=advance(b,mb,vb,gb,s)
        y=self.pan.measure((a,b))
        z=torch.ones_like(y,requires_grad=True)
        w=torch.autograd.grad((y*z).sum(),p,create_graph=True)[0]
        n=self.p0.sum(2);c=self.p1.sum(2);K0=self.p0/n[:,:,None];K1=self.p1/c[:,:,None]
        v=(K0*w).sum(2)
        first=((c-n)*(v-(v*n).sum(1,keepdim=True))).sum()
        effect=first+(c[:,:,None]*(K1-K0)*(w-v[:,:,None])).sum()
        fb=torch.autograd.grad(effect,z,retain_graph=True)[0]
        direct=torch.autograd.grad((self.dp*w).sum(),z)[0]
        assert torch.isfinite(fb).all() and (fb-direct).abs().max()<1e-9
        return fb,cos
    def fit(self,seed,p):
        a,b=init(seed)
        opt=torch.optim.AdamW([a,b],lr=lr,betas=(b1,b2),eps=eps,weight_decay=wd,foreach=False,fused=False)
        for s in range(16):
            opt.zero_grad(set_to_none=True)
            self.obj((a,b),p).backward()
            opt.step()
        return a.detach(),b.detach()
def masks(panel,i,j):
    a=panel.facts[i];b=panel.facts[j]
    return dict(same_town=int(a['town']==b['town']),same_place=int(a['place']==b['place']),
            same_color=int(a['code']//4==b['code']//4),same_icon=int(a['code']%4==b['code']%4))
def forecast():
    start=time.time()
    rows=[]
    for split in ('dev','new'):
        pan=Panel(split)
        if split=='new':
            save_json('results/extra_trees.json',{r['id']:dict(N=pan.n0[i].tolist(),C=pan.n1[i].tolist()) for i,r in enumerate(pan.facts)})
        for seed in P['seeds']:
            a,b=init(seed)
            know=pan.baselines(seed)['knowledge_cos']
            gf=torch.stack([grad_rows(val,b) for val in pan.measure((a,b))])
            for bal in (0,1):
                if split=='dev' and not bal: continue
                for i in range(32):
                    design=Design(pan,i,bal)
                    fb,cos=design.predict(seed,gf)
                    for m,mode in enumerate(('raw','adjusted')):
                        for j in range(32):
                            rows.append(dict(split=split,seed=seed,bal=bal,k=i,j=j,measure=mode,**masks(pan,i,j),
                                             fb_finite=float(fb[m,j]),data_cos=float(cos[m,j]),
                                             semantic=float(pan.semantic['semantic'][i,j]),knowledge_cos=float(know[i,j])))
                print('pred',split,seed,bal,round(time.time()-start,1),flush=True)
    rowsfile('results/extra_predictions.csv',rows)
    save_json('extra_predictions_locked.json',{str(p.relative_to(R)):sha(p) for p in [R/'followup.py',R/'followup_locked.sha256',RES/'extra_predictions.csv']})
def fit(split):
    for path,z in read('extra_predictions_locked.json').items():assert sha(R/path)==z
    if split=='new':assert read('extra_forecasts_locked.json')['f']==sha(RES/'extra_forecasts.csv')
    rows=[];saved={}
    pan=Panel(split)
    for seed in P['seeds']:
        for bal in (0,1):
            if split=='dev' and not bal:continue
            for i in range(32):
                d=Design(pan,i,bal)
                arms=[]
                for name,p in [('N',d.p0),('C',d.p1)]:
                    ab=d.fit(seed,p);arms.append(pan.measure(ab))
                    for key,u in zip(('A','B'),ab):saved[f'{seed}_{bal}_{i}_{name}_{key}']=u.contiguous()
                delta=arms[1]-arms[0]
                e=1e-8
                fd=(pan.measure(d.fit(seed,d.p0+e*d.dp))-pan.measure(d.fit(seed,d.p0-e*d.dp)))/(2*e)
                for m,mode in enumerate(('raw','adjusted')):
                    for j in range(32):
                        rows.append(dict(split=split,seed=seed,bal=bal,k=i,j=j,measure=mode,y=float(delta[m,j]),fd=float(fd[m,j]),
                                         H_N=float(arms[0][m,j]),H_C=float(arms[1][m,j])))
            print('fit',split,seed,bal,flush=True)
    rowsfile(f'results/extra_observed_{split}.csv',rows)
    save_file(saved,str(RES/f'extra_adapters_{split}.safetensors'))
def calibrate():
    keys=['split','seed','k','j','measure','bal']
    df=pd.read_csv(RES/'extra_predictions.csv')
    new=df[df.split=='new'].copy()
    dev=df[df.split=='dev'].merge(pd.read_csv(RES/'extra_observed_dev.csv'),on=keys,validate='1:1')
    old=pd.read_csv(RES/'calibration.csv').query('step==16 and dose==1')
    params=[]
    new['overlap']=new.same_color+new.same_icon
    dev['overlap']=dev.same_color+dev.same_icon
    new['zero']=0.
    for (seed,mode,bal),sub in new.groupby(['seed','measure','bal']):
        for name in ['semantic','knowledge_cos','data_cos','overlap','fb_finite']:
            if bal:
                d=dev.query('seed==@seed and measure==@mode and k!=j')
                assert len(d)==992
                a,b=np.linalg.lstsq(np.column_stack([np.ones(992),d[name]]),d.y,rcond=None)[0]
            else:
                x=old.query('seed==@seed and measure==@mode and model==@name').iloc[0]
                a,b=x.intercept,x.slope
            params.append(dict(seed=seed,measure=mode,bal=bal,model=name,intercept=a,slope=b))
            new.loc[sub.index,name+'_ols']=a+sub[name]*b
    assert new.notna().all().all()
    new.to_csv(RES/'extra_forecasts.csv',index=False)
    rowsfile('results/extra_calibration.csv',params)
    save_json('extra_forecasts_locked.json',dict(f=sha(RES/'extra_forecasts.csv')))
if __name__=='__main__':
    forecast()
    fit('dev')
    calibrate()
    fit('new')
