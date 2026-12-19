"""Timing and exclusion diagnostics on already evaluated scenes only.

Fit on the original 60 scenes for each information intervention. The mask 'new'
excludes all four tried commands for EVERY example, no matter how they ended.
No outcome is passed to test-time decision code. These are post-hoc comparisons.
"""
from pathlib import Path
import argparse, json, csv
import numpy as np
from memory import read, digest
from action_model import Reader, geometry, POS

TAGS=('legacy','indigo','ochre')
MASKS={'no_I':None,'frame0':(0,), 'first_1200':range(3),'first_1450':range(4),
       'first_1570':range(5),'first_1750':range(6),'first_1950':range(7),
       'first_2180':range(8),'first_2400':range(9),'last_only':(0,9),
       'last3':(0,7,8,9),'close_end':(0,3,4,9),'full':range(10)}

def trim(h,times):
    if times is None:
        return h
    a,x=h
    ix=np.maximum.accumulate([i if i in times else 0 for i in range(10)])
    return a,x[:,:,ix,:]

def score(alg,h):
    def run_chunk(z):
        direct, (main,_,_)=alg.scores(z)
        return np.stack((main,direct),0)
    return np.concatenate([run_chunk(tuple(a[i:i+600] for a in h))
                      for i in range(0,len(h[0]),600)],1)

def predict(hist,models):
    out={}
    for tag,h in hist.items():
        r=geometry(h)[-1]
        z=-np.abs(r[:,None]+10-POS[None,:])
        slow=np.zeros((len(r),15))-1.e6
        slow[:,10:15]=z
        out[tag]={'nearest':slow}
    for name,times in MASKS.items():
        target=trim(models[0],times)
        alg=Reader(I=times is not None).fit(target,models[1])
        for tag,h in hist.items():
            vals=score(alg,trim(h,times))
            out[tag][name]=vals[0]
            out[tag]['flat_'+name]=vals[1]
        print(name,flush=True)
    result={}
    for tag,cols in out.items():
        a=hist[tag][0]
        keep=~(a[:,:,None]==np.arange(15)[None,None,:]).any(1)
        assert keep.sum()==11*len(a)
        p={}
        for mode,m in [('all',np.ones_like(keep)),('new',keep)]:
            p[mode]={k:np.where(m,q,-np.inf).argmax(1) for k,q in cols.items()}
        for k,v in p['new'].items():assert keep[np.arange(len(a)),v].all()
        result[tag]=p
        if tag in TAGS:
            path='predictions_dev' if tag=='legacy' else 'predictions'
            with np.load(path+'/'+tag+'.npz') as pred:
                for k,key in [('no_I','W1I0A1'),('full','W1I1A1'),('nearest','nearest'),('flat_full','flat160')]:
                    assert np.array_equal(pred[key],p['all'][k]),(tag,key)
    return result

def summarize(tags,hist,p):
    def cat(key,mode):return np.concatenate([p[t][mode][key] for t in tags])
    a=np.concatenate([hist[t][0] for t in tags])
    y=np.concatenate([np.load(f'data/{t}_y.npz')['y'].astype(bool) for t in tags])
    original=np.concatenate([np.load(('predictions_dev/' if t=='legacy' else 'predictions/')+t+'.npz')['original'] for t in tags])
    i=np.arange(len(y))
    old=y[i,original]
    failed=~np.take_along_axis(y,a,axis=1).any(1)
    full=cat('full','all');w=y[i,full]
    masks={'all':np.ones(len(y),bool),'failed':failed,'prior':~failed,
           'baseline_missed':failed&y.any(1)&~old}
    if tags==['legacy']:assert masks['baseline_missed'].sum()==31
    rows=[];choices={}
    for mode in ('all','new'):
        for k in p[tags[0]][mode]:
            b=cat(k,mode);s=y[i,b];repeat=(a==b[:,None]).any(1)
            choices[k+'_'+mode]=b.astype('u1')
            for subset,mask in masks.items():
                ct=lambda flag:int((mask&flag).sum())
                rows.append(dict(sample='legacy' if tags==['legacy'] else 'first',subset=subset,
                    decoder=k,allowed=mode,n=int(mask.sum()),hits=ct(s),baseline=ct(old),full=ct(w),
                    picked_tried=ct(repeat),repeated_win=ct(repeat&s),different=ct(b!=full),
                    full_gain=ct(w&~s),full_harm=ct(~w&s),baseline_gain=ct(s&~old),baseline_harm=ct(~s&old),
                    choice_sha256=digest(choices[k+'_'+mode].tobytes())))
    return rows,choices

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    hist={tag:read(f'data/{tag}.npz') for tag in TAGS}
    final=predict(hist,(read('data/dev.npz'),np.load('data/dev_y.npz')['y'].astype(float)))
    rows=[]
    for tags,name in [(['legacy'],'legacy'),(['indigo','ochre'],'first')]:
        r,c=summarize(tags,hist,final)
        rows.extend(r)
        with (folder/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['block','scene','slot',*c])
            ix=0
            for tag in tags:
                for j in range(len(hist[tag][0])):
                    w.writerow([tag,j//3,j%3,*[v[ix] for v in c.values()]])
                    ix+=1
    with (folder/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for r in rows:
        if r['sample']=='first' and r['subset']=='failed' and not r['decoder'].startswith('flat_'):
            print(r['decoder'],r['allowed'],r['hits'],r['picked_tried'],r['full_gain'],r['full_harm'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('validation/phase'))
    main(p.parse_args().out)
