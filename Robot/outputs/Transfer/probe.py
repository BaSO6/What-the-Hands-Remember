"""Measure how protecting Y changes the Y proxy itself and the isolated physical error."""
from pathlib import Path
import numpy as np,torch
import measures as M
import stress as S
from packet import raw,capacity,BITS,COST
D=Path(__file__).resolve().parent
W=Path('work')
def diagnostic():
    single={(r['stage'],r['world'],r['method']):float(r['ed']) for r in M.read(D/'results/single.csv') if r['step']=='y'}
    a=np.load(D/'fit/attention.npz')['fisher'].reshape(4,6,32)
    cond=a[:,0,:];cond=cond/cond.sum(1,keepdims=True)
    h=torch.tensor(cond.T.copy(),dtype=torch.float64)
    def risk(t):return .5*t.mean(1)+.5*t.max(1).values
    rows=[];summ=[]
    for stage in ['dev','fresh']:
        for f in sorted((D/stage/'stress').glob('*.npz')):
            w=f.stem
            source=W/('g7/beam' if stage=='dev' else 'g8/panel')/(w+'_L31.pt')
            x=torch.stack(torch.load(source,map_location='cpu',weights_only=True)['prompt']).reshape(64,-1,128)
            n=x.shape[1]
            center,info=S.prepare_center(x)
            _,kt,att=S.components(x,info)
            vt=att[:,:,:,None]*torch.from_numpy(info[1].reshape(64,n,-1)[32:])[:,None,:,:]
            costs=torch.cat([risk(c[:,::6]*h[:,:,None,None]) for c in (kt,vt)]).numpy().reshape(64*n,-1)
            _,q=S.bank(n);q=q[:,::6].double()
            def read(z):
                K,V=z.double().chunk(2,dim=0)
                return (q@K.transpose(1,2)).softmax(-1)@V
            old=read(x)
            for k in ['fisher','transfer','equal','root']:
                y=(W/('g8' if k=='fisher' else 'g9')/stage/'stress'/w/(k+'.bin')).read_bytes()
                assert len(y)==capacity(n)
                choice=np.frombuffer(y,dtype='uint8',count=n*64,offset=119296)
                loc=costs[np.arange(n*64),choice].sum()
                diff=read(S.restore(y))-old
                full=risk(diff.square().sum(-1)*h).sum().item()
                rows.append(dict(stage=stage,world=w,method=k,proxy=loc,read=full,y_only=single[stage,w,k]))
        u=[r for r in rows if r['stage']==stage]
        for k in ['transfer','equal','root']:
            for metric in ['proxy','read','y_only']:
                x,b=[np.array([r[metric] for r in u if r['method']==m]) for m in (k,'fisher')]
                entry=dict(stage=stage,method=k,metric=metric,avg=x.mean(),ref=b.mean(),ratio=x.mean()/b.mean(),wins=sum(x<b),n=len(x))
                summ.append(entry);print(stage,k,metric,round(entry['ratio'],5),int(entry['wins']),len(x))
    M.save(D/'results/y_probe.csv',rows)
    M.save(D/'results/y_summary.csv',summ)
if __name__=='__main__':diagnostic()
