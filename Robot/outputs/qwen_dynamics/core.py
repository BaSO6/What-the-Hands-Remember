"""Exact cached final-layer LoRA on Qwen, FP64 from the frozen FP32 boundary onward."""
import os,hashlib,json,csv,time,math
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import load_file,save_file
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)
R=Path(__file__).resolve().parent
W=Path(os.environ.get('WS',R/'features'))
RES=R/'results'
def read(p):return json.loads((R/p).read_text())
def save_json(p,d): (R/p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
def rowsfile(p,rr):
    with (R/p).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rr[0]))
        writer.writeheader();writer.writerows(rr)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=read('design/protocol.json'); D=read('design/facts.json')
for line in (R/'design_locked.sha256').read_text().splitlines():
    z,path=line.split('  ');assert sha(R/path)==z
cfg=P['optimizer'];lr=cfg['lr'];wd=cfg['wd'];eps=cfg['eps'];b1=cfg['beta1'];b2=cfg['beta2']
C={k:v.double() for k,v in load_file(str(W/'cache.safetensors')).items()}
def feature(tag):return (C[tag+'_x'],C[tag+'_h'])
def init(seed):
    rng=torch.Generator().manual_seed(seed)
    a=torch.empty(4,4864).uniform_(-1/math.sqrt(4864),1/math.sqrt(4864),generator=rng)
    return (a.requires_grad_(),torch.zeros(896,4,requires_grad=True))
def logits(pair,ab=None):
    x,h=pair
    if ab is not None:
        a,b=ab
        h=h+2*((x@a.T)@b.T)
    n=h*torch.rsqrt(h.square().mean(dim=-1,keepdim=True)+1e-6)*C['scale']
    z=n@C['head'].T
    return z[:,0,:4],z[:,1:,4:]
def tree(pair):
    c,s=logits(pair)
    return c.softmax(-1)[:,:,None]*s.softmax(-1)
def loss(pair,ab,p):
    c,s=logits(pair,ab)
    return -0.5*((c.log_softmax(-1)[:, :,None]+s.log_softmax(-1))*p).sum((1,2)).mean()
def contrast(l):
    return (l-l.mean(-1,keepdim=True))*(4/3.)
def scores(pair,ab,templates):
    c,s=logits(pair,ab)
    allcodes=(contrast(c)[:,:,None]+contrast(s))*.5
    return allcodes.reshape(-1,templates,16).mean(1)
def grad_rows(y,b):
    return torch.stack([torch.autograd.grad(v,b,retain_graph=True)[0].flatten() for v in y])
class Panel:
    def __init__(self,split):
        self.split=split; self.facts=D[split]
        self.labels=torch.tensor([v['code'] for v in self.facts])
        self.n=torch.arange(len(self.facts))
        self.n0=tree(feature(split+'_teacher_N'))
        self.n1=tree(feature(split+'_teacher_C'))
        self.ctl=feature('control_probe')
        self.probe=feature(split+'_probe')
        self.know=feature(split+'_knowledge')
        self.train=feature(split+'_train')
        self.semantic={k:C[split+'_'+k]@C[split+'_'+k].T for k in ['semantic','question']}
    def pair(self,i):return tuple(z[2*i:2*i+2] for z in self.train)
    def measure(self,ab):
        true=scores(self.probe,ab,2)[self.n,self.labels]
        ctrl=scores(self.ctl,ab,2).mean(0)[self.labels]
        return torch.stack((true,true-ctrl))
    def baselines(self,seed):
        a,b=init(seed)
        q=scores(self.know,(a,b),1)[self.n,self.labels]
        g=grad_rows(q,b)
        f=self.measure((a,b))
        gf=torch.stack([grad_rows(val,b) for val in f])
        dg=torch.stack([torch.autograd.grad(-loss(self.pair(i),(a,b),self.n1[i]-self.n0[i]),b)[0].flatten() for i in self.n])
        gn=F.normalize(g,dim=1)
        return {'knowledge_cos':gn@gn.T,'data_cos':F.normalize(dg,dim=1)@F.normalize(gf,dim=2).transpose(1,2),
                'projection':dg@gf.transpose(1,2)}
def advance(theta,m,v,g,s):
    m=b1*m+(1-b1)*g
    v=b2*v+(1-b2)*g.square()
    new=theta*(1-lr*wd)-lr*(m/(1-b1**s))/(torch.sqrt(v/(1-b2**s))+eps)
    return new,m,v
def neutral_path(panel,i,seed,p):
    a,b=init(seed)
    ma,va=torch.zeros_like(a),torch.zeros_like(a)
    mb,vb=torch.zeros_like(b),torch.zeros_like(b)
    pair=panel.pair(i)
    for s in range(1,17):
        ga,gb=torch.autograd.grad(loss(pair,(a,b),p),(a,b),create_graph=True)
        # B0=0 makes g_A identically zero at step 1 for every p. Exact decoupled decay.
        if s==1:
            assert ga.detach().abs().max()==0
            a=a*(1-lr*wd)
        else:a,ma,va=advance(a,ma,va,ga,s)
        b,mb,vb=advance(b,mb,vb,gb,s)
        if s in P['budgets']:yield s,panel.measure((a,b))
def predictions(panel,i,seed):
    pn=panel.n0[i];pc=panel.n1[i]
    n=pn.sum(1);u=pn/n[:,None]
    p=pn.clone().requires_grad_(True)
    data={}
    for step,scores_out in neutral_path(panel,i,seed,p):
        # A dummy linear combination of all probes gives their weighted leaf influence.
        # Differentiate each pairing w.r.t. the combination coefficients for all rows at once.
        coef=torch.ones_like(scores_out,requires_grad=True)
        w=torch.autograd.grad((scores_out*coef).sum(),p,create_graph=True,retain_graph=True)[0]
        assert torch.isfinite(w).all()
        v=(u*w).sum(1)
        A1=v-(n@v)
        A2=w-v[:,None]
        def readvec(obj):
            y=torch.autograd.grad(obj,coef,retain_graph=True)[0].detach()
            assert torch.isfinite(y).all()
            return y
        dp=pc-pn
        direct=readvec((dp*w).sum())
        color=readvec(((pc.sum(1)-n)*A1).sum())
        symbol=readvec((pc.sum(1)[:,None]*(pc/pc.sum(1)[:,None]-u)*A2).sum())
        err=(color+symbol-direct).abs().max().item()
        assert err<1e-9
        for dose in P['mix']:
            p1=pn+dose*dp
            c=p1.sum(1)
            local2=readvec((n[:,None]*(p1/c[:,None]-u)*A2).sum())
            data[step,dose]=dict(fb_local=color*dose+local2,fb_finite=(color+symbol)*dose,fb_color=color*dose,
                                 fb_symbol=symbol*dose,direct=direct*dose,neutral=scores_out.detach())
    return data
def train_endpoint(panel,i,seed,p,record=False):
    # Standalone endpoint implementation. Stock torch.optim.AdamW, no higher-order graph.
    assert float(p.min())>0 and abs(float(p.sum())-1)<1e-12
    a,b=init(seed)
    optimizer=torch.optim.AdamW([a,b],lr=lr,weight_decay=wd,eps=eps,betas=(b1,b2),foreach=False,fused=False)
    X=panel.pair(i);vals={};states={}
    for s in range(1,17):
        optimizer.zero_grad(set_to_none=True)
        z0,z1=logits(X,(a,b))
        lc=F.cross_entropy(z0,p.sum(1).expand(2,4))
        li=F.cross_entropy(z1.reshape(8,4),p.repeat(2,1),reduction='sum')/2
        obj=(lc+li)*.5
        obj.backward();optimizer.step()
        if s in P['budgets']:
            with torch.no_grad():
                vals[s]=panel.measure((a,b))
                if record:states[s]=(a.detach().clone(),b.detach().clone())
    return vals,states
