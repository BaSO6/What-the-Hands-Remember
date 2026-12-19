"""Locked paired test plus descriptive cross-factor contrasts and allocation diagnostics."""
from pathlib import Path
import json,csv,hashlib,numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve().parent
base=p.parent
def read(f):return json.loads(f.read_bytes())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(name,rows):
    with (p/(name+'.csv')).open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return 0.
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
def delta(y):
    x=y[:48].reshape(12,4)
    return x[:,3]-x[:,1]-x[:,2]+x[:,0]
def analyze():
    for tag in ['pred','measure']:
        lines=(p/(tag+'.sha')).read_text().splitlines();assert len(lines)==128
        for line in lines:
            h,f=line.split();assert digest(p/f)==h
    frames=[];grid=[];pairs=read(base/'scenes/manifest.json')['rows']
    for r in pairs:
        for view in [0,1]:
            uid=r['name']+str(view);f=uid+'.json'
            a=read(p/'pred'/f);b=read(p/'measure'/f)
            prior=read(base/'results/pred'/f)
            assert a['uid']==b['uid']==uid and a['support']==prior['paths'] and a['index']==b['index']==len(frames)
            assert b['prediction']==digest(p/'pred'/f) and b['bytes']==786436 and a['scene']==b['scene']==r['sha256']
            assert len(b['eval_paths'])==32 and len(a['support'])==16
            paths=np.array(b['kl']);proj=np.array(a['proj']);mask=np.array(a['plans'])
            assert paths.shape==(51,32) and (paths>=0).all() and (mask.sum(1)==16).all() and (mask[:48,:16].sum(1)==8).all()
            assert (mask[48,:16]==1).all() and (mask[48,16:]==0).all()
            y=paths.mean(1);u=proj[:,:,0];d=proj[:,:,1]-u
            f0=.5*np.square(u.sum(1)[:,None]+np.einsum('ig,jg->ij',d,mask)).mean(0)
            d0=.5*(np.square(u).sum()+np.einsum('g,jg->j',np.sum((np.square(proj[:,:,1])-np.square(u)),axis=0),mask))/16
            assert np.allclose(f0,a['full'],atol=1.e-12,rtol=1.e-10)and np.allclose(d0,a['add'],atol=1.e-12,rtol=1.e-10)
            R=mask[:48].reshape(12,4,32)
            assert np.all(R[:,3]==R[:,1]+R[:,2]-R[:,0])
            assert ((R[:,0]!=R[:,1]).sum(1)==2).all() and ((R[:,2]!=R[:,0]).sum(1)==2).all()
            assert (R[:,1,16:]==R[:,0,16:]).all()and (R[:,2,:16]==R[:,0,:16]).all()
            truth=delta(y);pred=delta(f0)
            assert np.allclose(delta(d0),0,atol=1e-12) and np.allclose(pred,a['exact'],atol=1e-12,rtol=1e-9)
            for j in range(12):
                grid.append(dict(uid=uid,square=j,pred=pred[j],measured=truth[j],agree=int(pred[j]*truth[j]>0),tied=int(pred[j]*truth[j]==0),**dict(zip(['E00','E10','E01','E11'],y[4*j:4*j+4]))))
            x=y[:48];ad=corr(d0[:48],x);fg=corr(f0[:48],x)
            frame=dict(uid=uid,pair=r['name'],task=r['task'],choice=r['choice'],view=view,rho_add=ad,rho_full=fg,rho_gain=fg-ad,
                sign_agree=np.mean(pred*truth>0),sign_tie=np.mean(pred*truth==0),mae=np.mean(abs(pred-truth)),zero_mae=np.mean(abs(truth)),mae_gain=np.mean(abs(truth)-abs(pred-truth)),
                add_regret=x[d0[:48].argmin()]-x.min(),full_regret=x[f0[:48].argmin()]-x.min(),all_K=y[48],free_add=y[49],free_full=y[50],free_gain=y[49]-y[50],vsK=y[48]-y[50],
                selected_K_add=mask[49,:16].sum(),selected_K_full=mask[50,:16].sum(),swaps=a['swaps'],mae_packet_add=np.mean(abs(d0[:48]-x)),mae_packet_full=np.mean(abs(f0[:48]-x)))
            frames.append(frame)
    assert len(frames)==128
    save('frames',frames);save('factorial',grid)
    strata={}
    for j,r in enumerate(pairs):strata.setdefault((r['task'],r['choice']),[]).append(j)
    assert len(strata)==8 and all(len(z)==8 for z in strata.values())
    rng=np.random.default_rng(20261222)
    ix=np.concatenate([rng.choice(ls,size=(10000,8),replace=True) for key,ls in sorted(strata.items())],1)
    def collapse(key):return np.array([f[key]for f in frames]).reshape(64,2).mean(1)
    rows=[]
    for key in list(frame)[5:]:
        x=collapse(key);lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
        rows.append(dict(metric=key,mean=x.mean(),lo=lo,hi=hi,positive=sum(x>0),zero=sum(x==0),negative=sum(x<0)))
    for key,x,y in [('relative_mae','mae','zero_mae'),('relative_regret','full_regret','add_regret'),('relative_to_K','free_full','all_K')]:
        a,b=collapse(x),collapse(y);lo,hi=np.quantile(a[ix].mean(1)/b[ix].mean(1),[.025,.975])
        rows.append(dict(metric=key,mean=a.mean()/b.mean(),lo=lo,hi=hi,positive='',zero='',negative=''))
    save('intervals',rows)
    strata_table=[dict(task=k[0],choice=k[1],**{j:collapse(j)[v].mean()for j in list(frame)[5:]})for k,v in sorted(strata.items())]
    save('strata',strata_table)
    predicted=np.array([x['pred']for x in grid]);measured=np.array([x['measured']for x in grid])
    report=dict(frames=128,pairs=64,packets=128*51,contrasts=len(grid),sign_hits=sum(t['agree']for t in grid),ties=sum(t['tied']for t in grid),slope_zero=float(np.sum(predicted*measured)/np.sum(predicted**2)),rho_pooled=corr(predicted,measured),primary=rows[2])
    (p/'summary.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()))
    print(report)
if __name__=='__main__':analyze()
