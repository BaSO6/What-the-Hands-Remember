from pathlib import Path
from collections import Counter
import hashlib,sys,json,csv
import numpy as np
D=Path('external')
def cluster(x,ds):
    x=x.reshape(len(x),-1).mean(1)
    return x.reshape(10,20).mean(1) if ds=='libero' else x
def stats(m,ds):
    entries=[json.loads(x)for x in (D/f'{m}_{ds}.jsonl').read_text().splitlines()]
    n=200 if ds=='libero' else 120
    assert len(entries)==n*12
    z=np.full((n,2,2,3),np.nan);raw=np.zeros_like(z);first=Counter()
    for r in entries:
        k=tuple(r['id']);assert np.isnan(z[k])
        z[k]=r['scores'][0]-r['scores'][1]
        w=r['raw'].strip()
        first[w]+=1
        raw[k]={'1':1,'2':-1}.get(w,0)
    assert np.isfinite(z).all()
    boot=np.random.default_rng(779625)
    k=10 if ds=='libero'else n
    bs=boot.multinomial(k,np.ones(k)/k,10000)/k
    def describe(x):
        vals=cluster(x,ds)
        return dict(mean=float(vals.mean()),CI=np.percentile(bs@vals,[2.5,97.5]).tolist(),total=int(x.size),sum=float(x.sum()))
    target=np.array([[1,-1],[-1,1]])[None,:,:,None]
    correct=z*target
    score=lambda a:0.5+0.5*np.sign(a)
    main=correct[:,:,:,:2]
    flip=(main[...,0]*main[...,1]<0)
    ok=(main!=0).all(-1)
    rawflip=(raw[...,0]*raw[...,1]<0)
    change=(main[:,0]*main[:,1]>0)
    inv=(main<0).all(axis=1)
    bad=(main<0).all(axis=(1,2,3))
    never=(main>0).all(axis=(1,2,3))
    tied=(main==0).any(axis=(1,2,3))
    metrics=dict(flip=flip,neither_tied=ok,raw_flip=rawflip,valid_both=(raw[...,:2]!=0).all(-1),
         raw_valid=(raw[...,:2]!=0),raw_correct=raw[...,:2]*target>0,
         acc=score(main),acc_no_extra=score(correct[...,2]),no_extra_minus_with=score(correct[...,2])-score(main).mean(-1),
         tie=(main==0),reverse_both_questions=inv,changed_with_question=change,all_eight_wrong=bad,all_eight_right=never,any_of_eight_tied=tied,
         clean_both_swaps_wrong=(correct[...,2]<0).all(axis=(1,2)),raw_all_wrong=(raw[...,:2]*target<0).all(axis=(1,2,3)))
    # Compare interventions by signed margins in a common orientation.
    for name,axes in [('reverse',2),('inverse',1),('position',3),('query4',(2,3)),('contrast4',(1,2)),('position_inverse4',(1,3)),('aggregate8',(1,2,3))]:
        values=main.mean(axes)
        metrics[name]=score(values)
        metrics[name+'_ties']=values==0
        metrics[name+'_gain']=score(values)-score(main).mean(axes)
    metrics['contrast4_minus_query4']=metrics['contrast4'].mean(1)-metrics['query4'].mean(1)
    metrics['contrast4_minus_position_inverse4']=metrics['contrast4'].mean(1)-metrics['position_inverse4'].mean(1)
    # sensitivity to a deterministic choice on ties, always mapped to the same displayed candidate
    for sign in [1,-1]:
        force=np.where(z[...,:2]==0,sign,np.sign(z[...,:2]))
        metrics['forced'+str(sign)]=force[...,0]!=force[...,1]
    r={k:describe(v)for k,v in metrics.items()}
    r.update(first=first.most_common(12),stable_wrong_ids=np.flatnonzero(bad).tolist(),flip_by_cluster=cluster(flip,ds).tolist(),complete=int(n))
    return r
def main():
    results={}
    for m in ['gemma','qwen','intern']:
        results[m]={}
        for ds in ['libero','flickr']:
            p=D/f'{m}_{ds}.jsonl'
            if not p.exists()or sum(1 for x in p.open())!=(2400 if ds=='libero'else 1440):
                assert '--partial'in sys.argv
                continue
            a=stats(m,ds);results[m][ds]=a
            print(m,ds)
            for k in ['flip','tie','raw_valid','raw_correct','raw_flip','valid_both','acc','acc_no_extra','reverse_both_questions','all_eight_wrong','all_eight_right','reverse','inverse','query4','contrast4','contrast4_minus_query4','aggregate8']:
                v=a[k];print(k,round(v['mean']*100,3),[round(x*100,3)for x in v['CI']],v['sum'],v['total'])
            print('unrestricted',a['first'][:3])
    p=D/'analysis.json'
    if '--partial'in sys.argv:return
    if '--verify'in sys.argv:
        from check_platform import compare
        assert compare(json.loads(p.read_text()),json.loads(json.dumps(results)))<1e-9
    else:
        with p.open('x')as out:json.dump(results,out,indent=1)
        with (D/'analysis.csv').open('w')as f:
            w=csv.writer(f);w.writerow(['model','data','metric','fraction','low','high','sum','n'])
            for m,o in results.items():
                for ds,fields in o.items():
                    for k,v in fields.items():
                        if isinstance(v,dict):w.writerow([m,ds,k,v['mean'],*v['CI'],v['sum'],v['total']])
if __name__=='__main__':main()
