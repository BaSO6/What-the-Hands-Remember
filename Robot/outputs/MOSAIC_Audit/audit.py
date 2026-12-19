"""Offline only. Re-read signed contrasts, archived predictions, and physical outcomes."""
from pathlib import Path
from zipfile import ZipFile
import csv, json, hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
RAW=ROOT/'outputs/KV_Mechanism_20261216/interaction'
def sha(x): return hashlib.sha256(x).hexdigest()
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def contrasts(v):  # ... x [00,10,01,11] -> ... x [K,V] x [background 0,1]
    return v[... ,[[1,3],[2,3]]]-v[... ,[[0,2],[0,1]]]
def switch(d):return (d[...,0]*d[...,1]<0)
def choose_gain(decision, test): # realized KL saved vs leaving current plan unchanged
    return (-1.0*(decision<0)*test).mean(-1)
def separate_gain(train,test): # compared with best fixed direction as estimated on train
    return choose_gain(train,test)-choose_gain(train.mean(-1,keepdims=True),test)
def local_min(v):return (v[...,1]>v[...,0])&(v[...,2]>v[...,0])&(v[...,3]<v[...,0])
def target():
    base=RAW.parent
    inputs=read(base/'results/pairs.csv')
    logs=[json.loads((base/'results/pairs'/ (r['name']+'.json')).read_bytes())['noise'] for r in inputs]
    assert max(np.max(a['max_abs']) for a in logs)==0 and len(inputs)==64
    rows=[];results={}
    task=np.array([r['task'] for r in inputs]);rng=np.random.default_rng(181226)
    bs=np.concatenate([rng.choice(np.flatnonzero(task==t),(20000,16)) for t in sorted(set(task))],1)
    for depth in ('all','last'):
        raw=np.array([[q['kl'] for q in x[depth]] for x in logs])
        assert raw.shape==(64,2,3,4,2)
        # First dimension of each 2x2 table is the request. Second is the perturbed object.
        for sel,z in [('own',np.stack((raw[:,0,:2,:,0],raw[:,1,:2,:,1]),1)),('shared',raw[:,:,:2].mean(-1))]:
            e=z.mean(-1)
            ref=np.array([[float(r[f'goal_{depth}_{sel}_{lab}']) for lab in ['AA','AB','BA','BB']] for r in inputs])
            assert np.allclose(e.reshape(64,4),ref,atol=1e-14,rtol=0.)
            a,b=(z[...,k:k+2].mean(-1) for k in (0,2))
            def delta(t):return t[:,:,1]-t[:,:,0]
            d=delta(e);da,db=delta(a),delta(b)
            shared=e.mean(1).min(1);given=e.min(-1).mean(-1)
            same=switch(da)&switch(db)&(da[:,0]*db[:,0]>0)
            cross=.5*(separate_gain(da,db)+separate_gain(db,da))
            results[depth+'_'+sel]=dict(n=64,disjoint=int(switch(d).sum()),repeat=int(same.sum()),
              repeat_target_more_sensitive=int((same&(da[:,0]<0)).sum()),
              blind=shared.mean(),given=given.mean(),empirical_gap=(shared-given).mean(),cross_gain=cross.mean(),
              cross_ci=np.quantile(cross[bs].mean(-1),[.025,.975]).tolist())
            for i,r in enumerate(inputs):
                rows.append(dict(name=r['name'],task=r['task'],depth=depth,paths=sel,AA=e[i,0,0],AB=e[i,0,1],BA=e[i,1,0],BB=e[i,1,1],
                   flip=int(switch(d)[i]),both_directions=int(same[i]),target_more_sensitive=int(d[i,0]<0<d[i,1]),
                   gap=shared[i]-given[i],cross_gain=cross[i]))
    save('target.csv',rows);return results
def kv():
    for sub in ['pred','measure']:
        lines=(RAW/(sub+'.sha')).read_text().splitlines();assert len(lines)==128
        for line in lines:
            h,file=line.split();assert sha((RAW/file).read_bytes())==h
    rows=[];fr=[];obs=[];pred=[];grp=[]
    for path in sorted((RAW/'measure').glob('*.json')):
        b=json.loads(path.read_bytes());a0=(RAW/'pred'/path.name).read_bytes();a=json.loads(a0)
        assert sha(a0)==b['prediction'] and b['bytes']==786436 and a['uid']==b['uid']==path.stem
        m=np.array(a['plans'])[:48].reshape(12,4,32)
        assert np.all(m[:,:,:16].sum(-1)==8) and np.all(m[:,:,16:].sum(-1)==8)
        assert np.all(m[:,3]==m[:,1]+m[:,2]-m[:,0])
        assert np.all(m[:,1,16:]==m[:,0,16:]) and np.all(m[:,2,:16]==m[:,0,:16])
        assert np.all(abs(m[:,1:3]-m[:,:1]).sum(-1)==2)
        y=np.array(b['kl'])[:48].reshape(12,4,32);assert np.isfinite(y).all()
        obs.append(y);pred.append(np.array([a['add'][:48],a['full'][:48]]).reshape(2,12,4))
        grp.append((path.stem,b['pair'],tuple(b['group'])))
    obs=np.array(obs);pred=np.array(pred)
    Y=obs.mean(-1);L=obs[...,:16].mean(-1);R=obs[...,16:].mean(-1)
    truth=contrasts(Y);left=contrasts(L);right=contrasts(R)
    add,full=(contrasts(pred[:,i]) for i in range(2))
    assert np.allclose(add[...,0],add[...,1],rtol=0,atol=1e-12)
    # Compare on the same two contexts. Split labels use only the opposite half for evaluation.
    flip=switch(truth);stable=switch(left)&switch(right)&(left[...,0]*right[...,0]>0)
    assert not (stable&~flip).any()
    gap=separate_gain(truth,truth)
    assert np.allclose(gap,np.where(flip,abs(truth).min(-1)/2.,0.))
    cross=(separate_gain(left,right)+separate_gain(right,left))/2
    extra=choose_gain(full,truth)-choose_gain(add,truth)
    partner=separate_gain(full,truth)
    trap=local_min(Y);repeat=local_min(L)&local_min(R)
    by={(r['uid'],int(r['square'])):r for r in read(RAW/'factorial.csv')}
    assert len(by)==1536
    for i,(uid,pair,group) in enumerate(grp):
        for j in range(12):
            record=by[uid,j]
            assert np.allclose([float(record[x]) for x in ('E00','E10','E01','E11')],Y[i,j],atol=1e-14,rtol=0.)
            r=dict(uid=uid,pair=pair,task=group[0],choice=group[1],square=j,local_trap=int(trap[i,j]),trap_both_halves=int(repeat[i,j]))
            for k,axis in enumerate('KV'):
                for tag,d in [('D',truth),('half1',left),('half2',right),('pred',full)]:
                    for context in (0,1):r[f'{axis}_{tag}{context}']=d[i,j,k,context]
                for tag,val in [('flip',flip),('replicated',stable),('empirical_gap',gap),('cross_fit_gain',cross),('full_vs_add',extra),('full_vs_pooled',partner)]:
                    r[axis+'_'+tag]=float(val[i,j,k])
            rows.append(r)
        unif=Y[i].reshape(-1);p0,p1=pred[i].reshape(2,48).argmin(-1)
        fr.append(dict(uid=uid,pair=pair,task=group[0],choice=group[1],flip=int(flip[i].any(1).sum()),replicated=int(stable[i].any(1).sum()),
            cross_fit_gain=cross[i].mean(),full_vs_add=extra[i].mean(),full_vs_pooled=partner[i].mean(),
            regret_add=unif[p0]-unif.min(),regret_full=unif[p1]-unif.min()))
    save('squares.csv',rows);save('frames.csv',fr)
    pairs={}
    for i,(_,p,g) in enumerate(grp):pairs.setdefault(g,{}).setdefault(p,[]).append(i)
    idx=np.array([list(z.values()) for z in pairs.values()])
    assert idx.shape==(8,8,2)
    rng=np.random.default_rng(181226);reps=rng.integers(8,size=(20000,8,8))
    def cluster(v):
        u=v.reshape(128,-1).mean(-1)[idx].mean(-1)
        boots=u[np.arange(8)[:,None],reps].mean((1,2))
        return dict(mean=float(u.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),positive_strata=int((u.mean(1)>0).sum()))
    def inspect(v):
        return dict(K=int(v[:,:,0].sum()),V=int(v[:,:,1].sum()),any=int(v.any(2).sum()),both=int(v.all(2).sum()),
                    pairs=int(v[idx].any((2,3,4)).sum()),rate=cluster(v.any(2)))
    red=np.array([r['regret_add']-r['regret_full'] for r in fr])
    return dict(sha256_checks=256,frames=128,pairs=64,n=1536,flips=inspect(flip),replicated=inspect(stable),
        directly_predicted_flips=int(switch(full).sum()),predicted_same_direction=int((switch(full)&flip&(full[...,0]*truth[...,0]>0)).sum()),
        trap_at_00=int(trap.sum()),trap_both_halves=int(repeat.sum()),empirical_gap=cluster(gap),
        split_estimated_gain=cluster(cross),pred_full_vs_add=cluster(extra),pred_full_vs_own_context_average=cluster(partner),
        regret_48_add=float(np.mean([r['regret_add'] for r in fr])),regret_48_full=float(np.mean([r['regret_full'] for r in fr])),gain_48=cluster(red))
def logit():
    p=ROOT/'outputs/ACL_KV_20261215/next_results/branch_factor_logits.csv'
    data={}
    for r in read(p):data.setdefault((r['uid'],r['path']),{})[int(r['mask'])]=float(r['gap'])
    rows=[];counts={}
    for (uid,tag),d in data.items():
        assert set(d)==set(range(16))
        for k in range(4):
            vals=[d[x+(1<<k)]-d[x] for x in range(16) if not x&(1<<k)]
            rows.append(dict(uid=uid,path=tag,bit=k,minimum=min(vals),maximum=max(vals),flip=int(min(vals)<0<max(vals))))
    for tag in sorted(set(r['path'] for r in rows)):
        s=[r for r in rows if r['path']==tag];assert len(s)==56
        counts[tag]=dict(axes=sum(r['flip'] for r in s),cases=len({r['uid'] for r in s if r['flip']}))
    save('logit_swaps.csv',rows);return dict(by_path=counts,sha256=sha(p.read_bytes()))
def gct():
    p=ROOT.parent/'具身/gct_feedback_results_20261119.zip'
    with ZipFile(p) as z:
        f,=[n for n in z.namelist() if n.endswith('terminal_fixed6/RESULTS.json')]
        raw=z.read(f)
    data=json.loads(raw)['worlds'];assert len(data)==32
    rows=[];bins={}
    for w in data:
        for r in w['rows']:
            if not r['edited']:continue
            x={int(a['horizon']):a['closed_mm'] for a in r['comparison']}
            t=r['terminal_closed'];assert t in [-1,0,1]
            name='positive' if x[12]>.5 else ('negative' if x[12]<-.5 else 'middle')
            group=bins.setdefault(name,{'rescued':0,'unchanged':0,'harmed':0})
            group[{1:'rescued',0:'unchanged',-1:'harmed'}[t]]+=1
            rows.append(dict(episode=w['episode'],arm=r['arm'],cut=w['cut'],progress3=x[3],progress6=x[6],progress12=x[12],
                            group12=name,terminal_closed=t,terminal_fixed=r['terminal_fixed']))
    assert len(rows)==76
    save('feedback.csv',rows)
    return dict(sha256_json=sha(raw),n_worlds=32,edits=len(rows),by_progress=bins)
if __name__=='__main__':
    summary=dict(kv=kv(),target=target(),logit=logit(),feedback=gct())
    txt=json.dumps(summary,indent=2,ensure_ascii=False)+'\n'
    (OUT/'audit.json').write_text(txt);print(txt)
