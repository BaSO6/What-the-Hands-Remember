import json,hashlib,sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
def read(f):return json.loads(Path(f).read_text())
def dump(f,p):Path(f).write_text(json.dumps(p,indent=2,allow_nan=False))
meta=read('scenes/manifest.json')
rows=meta['rows'];assert len(rows)==64 and len(set(r['name'] for r in rows))==64
task=np.array([r['task'] for r in rows])
rng=np.random.default_rng(84091)
bs=np.concatenate([rng.choice(np.flatnonzero(task==t),(10000,16)) for t in sorted(set(task))],1)
def stats(x):
 v=np.array(x,dtype=float);assert v.shape==(64,) and np.isfinite(v).all()
 return dict(mean=v.mean(),ci=np.percentile(v[bs].mean(-1),[2.5,97.5]).tolist(),median=np.median(v),pos=int((v>0).sum()),task=[v[task==t].mean() for t in sorted(set(task))])
def gain(x,y):
 x,y=map(np.array,(x,y))
 return dict(absolute=stats(x-y),relative=1-y.mean()/x.mean(),ci=np.percentile(1-y[bs].mean(1)/x[bs].mean(1),[2.5,97.5]).tolist())
def savecsv(f,data):
 with open(f,'w') as handle:
    w=csv.DictWriter(handle,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def pairs():
 data=[read('results/pairs/'+r['name']+'.json') for r in rows]
 assert all(d['name']==r['name'] and d['sha']==r['sha256']==hashlib.sha256(Path('scenes',r['name']+'.npz').read_bytes()).hexdigest() for r,d in zip(rows,data))
 summary=dict(removed=meta['reject'],n=len(data),visual_error=float(np.max([r['noise']['max_abs'] for r in data])),teacher_error=float(np.max([r['native_check'] for r in data])),root_tv=stats([r['noise']['root_tv'] for r in data]),x_changed=int(sum(s['transplant'][0]['src_x']!=s['transplant'][0]['dst_x'] for s in data)))
 assert summary['visual_error']==0 and summary['teacher_error']<1e-4
 detail=[dict(name=r['name'],task=r['task'],choice=r['choice'],seed=r['seed']) for r in rows]
 for depth in ('all','last'):
    a=np.array([[x['kl'] for x in r['noise'][depth]] for r in data])
    assert a.shape==(64,2,3,4,2)
    for sel,m in [('own',np.stack((a[:,0,:,:,0],a[:,1,:,:,1]),1)),('shared',a.mean(-1))]:
        p=m.mean(-1)
        def report(p):
            aa,ab,ba,bb=p[:,0,0],p[:,0,1],p[:,1,0],p[:,1,1]
            log=lambda t:np.log(t+1e-14)
            contrast=(log(aa)+log(bb)-log(ba)-log(ab))/2
            strict=(aa>ab)&(bb>ba);rev=(aa<ab)&(bb<ba)
            mean_target=(aa+bb)/2;mean_off=(ab+ba)/2;mean_bg=p[:,:,2].mean(1)
            return dict(log_contrast=stats(contrast),target=stats(mean_target),other=stats(mean_off),background=stats(mean_bg),target_minus_other=stats(mean_target-mean_off),target_minus_background=stats(mean_target-mean_bg),strict=int(strict.sum()),reverse=int(rev.sum()),net=stats(strict.astype(float)-rev),one_sided=int((aa>ab).sum()+(bb>ba).sum()))
        col='goal_'+depth+'_'+sel
        summary[col]=report(p)
        summary[col]['directions']=[report(m[...,2*i:2*i+2].mean(-1))['log_contrast'] for i in [0,1]]
        for d,t in zip(detail,p):
            for i,u in enumerate(t.flatten()):d[col+'_'+['AA','AB','Abg','BA','BB','Bbg'][i]]=u
    arms=data[0]['transplant'][0]['arms']
    assert all(t['arms']==arms and t[depth]['base_diff']==0 for r in data for t in r['transplant'])
    for metric in ['kl','tv','energy']:
        v=np.array([[w[depth][metric] for w in r['transplant']] for r in data])
        if metric=='energy':
            summary['energy_'+depth]={k:stats(t) for k,t in zip(arms[3:],v.mean(1).T)};continue
        assert (v[:,:,0]==v[:,:,1]).all() and (v[:,:,2]==0).all()
        if depth=='all':assert (v[:,:,-1]==0).all()
        m=dict(zip(arms,v.mean(1).T))
        w=dict(source=stats(m['source']))
        for name in arms[3:]:
            w[name]=gain(m['source'],m[name])
            if name!='target':w['target_vs_'+name]=stats(m[name]-m['target'])
        w['directions']=[stats(v[:,i,0]-v[:,i,3]) for i in range(2)]
        col='move_'+depth+'_'+metric
        summary[col]=w
        for i,d in enumerate(detail):
            for key,t in m.items():d[col+'_'+key]=t[i]
 savecsv('results/pairs.csv',detail)
 dump('results/pairs.json',summary)
def quant():
 ids=[r['name']+str(i) for r in rows for i in [0,1]]
 p={uid:read('results/pred/'+uid+'.json') for uid in ids}
 q={uid:read('results/measure/'+uid+'.json') for uid in ids}
 assert sorted([w['shuffle'] for w in q.values()])==sorted(ids)
 methods=list(q[ids[0]]['methods'])
 result={};record=[]
 for j,uid in enumerate(ids):
    a,b=p[uid],q[uid];r=rows[j//2]
    assert a['uid']==b['uid']==uid and a['sha']==b['sha']==r['sha256']
    assert len(a['paths'])==len(b['evaluation'])==16
    alt=b['shuffle'];o=rows[ids.index(alt)//2]
    assert uid[:-1]!=alt[:-1] and r['task']==o['task'] and r['choice']==o['choice'] and alt[-1]==uid[-1]
    assert b['other']==ids[j^1]
    actual=np.array(b['kl2'])-np.array(b['kl3'])
    assert len(actual)==32 and np.std(actual)>0
    for m in methods:
        score=np.array(p[b[m]]['scores']['joint'] if m in ('other','shuffle') else a['scores'][m])
        idx=np.argsort(-score,kind='stable')[:16]
        d=b['methods'][m];assert d['bytes']==786436 and idx.tolist()==d['top']
        rho=np.corrcoef(rankdata(score),rankdata(actual))[0,1]
        record.append(dict(uid=uid,method=m,kl=d['kl'],tv=d['tv'],rho=rho,overlap=len(set(d['top'])&set(b['methods']['joint']['top']))))
 def vector(m,key):return np.array([t[key] for t in record if t['method']==m]).reshape(64,2).mean(1)
 for m in methods:
    result[m]={k:stats(vector(m,k)) for k in ['kl','tv','rho','overlap']}
    result[m]['vs_joint']=gain(vector(m,'kl'),vector('joint','kl'))
    result[m]['rho_joint_advantage']=stats(vector('joint','rho')-vector(m,'rho'))
 savecsv('results/quant.csv',record)
 dump('results/quant.json',result)
if __name__=='__main__':
 if 'quant' not in sys.argv:pairs()
 if 'pairs' not in sys.argv:quant()
