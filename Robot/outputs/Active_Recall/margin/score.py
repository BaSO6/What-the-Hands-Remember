"""Score binary signs. Add --physics only after release of ../phys/endpoints.npy."""
from margin import *
import io,csv
def summary(physical,verify):
    arrays=data()
    truth=np.load(SRC)[64:]>0
    labels=None
    if physical:
        labels=np.load(ROOT.parent/'phys'/'endpoints.npy')
        assert labels.shape==(256,8,6,3)
        labels=labels[64:]
    plans=json.loads((ROOT/'design.json').read_text())
    theory=json.loads((ROOT/'gaussian.json').read_text())
    rng=np.random.Generator(np.random.PCG64(202612190))
    boot=rng.multinomial(192,np.ones(192)/192,size=10000)/192
    def pct(x):return float(round(100*x,4))
    def stats(d):return [pct(x)for x in np.percentile(boot@d,[2.5,97.5])]
    rec=[];details={}
    for (block,est,k,m),p in arrays.items():
        h=np.arange(192)[None,:,None,None]
        b=np.arange(8)[None,None,:,None]
        j=np.arange(3)[None,None,None,:]
        s=labels[h,b,2*j+p,j] if physical else (p==truth[None])
        score=s.mean(0)
        q=dict(condition=block,estimator=est,channels=k,selection=m,accuracy_pct=pct(score.mean()),
               slot0_pct=pct(score[:,:,0].mean()),slot1_pct=pct(score[:,:,1].mean()),slot2_pct=pct(score[:,:,2].mean()))
        if not physical and block=='matched' and est=='ols':
            th=[]
            for slot in range(3):
                key=f'{est}_{k}_{slot}';vals=theory[key]
                if m=='all':th.append(vals[0])
                elif m=='random':th.append(np.mean(vals))
                else:th.append(vals[plans[key]['chosen'][m]])
            q['theory_pct']=pct(np.mean(th))
        else:q['theory_pct']=''
        if k<9:
            pm=arrays[block,est,k,'r']
            sm=labels[h,b,2*j+pm,j] if physical else (pm==truth[None])
            diff=sm[0].astype(float)-score
            lo,hi=stats(diff.mean((1,2)))
            q.update(margin_minus_control_pp=pct(diff.mean()),low=lo,high=hi,
                     gain=round(float(np.maximum(diff,0).sum()),4),harm=round(float(np.maximum(-diff,0).sum()),4))
        rec.append(q)
        if block=='matched' and m not in ('random','all'):
            for j0 in range(3):
                n=f'{est}_{k}_{j0}';p0=plans[n];i=p0['chosen'][m]
                details[n+'_'+m]=dict(set=p0['channels'][i],**p0['scores'][i])
    f=io.StringIO();w=csv.DictWriter(f,list(rec[0]),lineterminator='\n')
    w.writeheader();w.writerows(rec)
    out=ROOT/('physical.csv' if physical else 'direction.csv')
    put(out,f.getvalue().encode(),verify)
    if not physical:putj(ROOT/'selected.json',details,verify)
    print('checked',out.name,digest(out))
    for block in ['matched','drift']:
        for est in ['ols','ridge']:
            for k in [3,4]:
                a={r['selection']:r['accuracy_pct']for r in rec if (r['condition'],r['estimator'],r['channels'])==(block,est,k)}
                print(block,est,k,a)
    return rec
if __name__=='__main__':summary('--physics'in sys.argv,'--verify'in sys.argv)
