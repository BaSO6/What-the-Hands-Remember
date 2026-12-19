"""How much of the history benefit is just detecting roughly successful attempts?

Exploratory on the first, already released, evaluation. The flags are the same
as the ones used in action_model.inputs. Never derive them from success labels.
"""
from pathlib import Path
import argparse,csv,json
import numpy as np
import action_model as M
from memory import read,digest

def flags(h):
    a,x=M.canonical(h)
    close=x[:,:,9,4:6].min(-1)>.2
    lifted=(1000*(x[:,:,0,9]-x[:,:,9,9]))>80
    return a,close&lifted

def encode(h):
    # Three independent initially visible objects in the canonical slot order.
    a,x=M.canonical(h)
    v,ok=flags(h)
    assert (x[:,:,0,8:11]==x[:,0:1,0,8:11]).all()
    assert np.array_equal(v,a)
    z=b'SUP1\x01'+bytes(a[:,1].tolist())+x[:,0,0,8:11].astype('<f2').tobytes()+np.packbits(ok).tobytes()
    assert len(z)==28
    return z

def decode(b):
    assert len(b)==28 and b[:5]==b'SUP1\x01'
    off=np.frombuffer(b,'u1',offset=5,count=3).astype(int)
    a=np.stack((off*0,off,off+5,off+10),1)
    x=np.zeros((3,4,10,11))
    x[:,:,0,8:11]=np.frombuffer(b,'<f2',offset=8,count=9).reshape(3,1,3)
    ok=np.unpackbits(np.frombuffer(b,'u1',offset=26),count=12).reshape(3,4).astype(bool)
    return a,x,ok

def decide(tag,model):
    h=read('data/'+tag+'.npz')
    blobs=[encode(tuple(q[i:i+3] for q in h)) for i in range(0,len(h[0]),3)]
    a,x,s=map(np.concatenate,zip(*(decode(b) for b in blobs)))
    n=len(a);i=np.arange(n)
    v,ok=flags(h)
    assert np.array_equal(a,v) and np.array_equal(s,ok)
    q=(a,x)
    geom=M.geometry(q)[-1]
    # Prefer the slow profile, then 17 mm, then 24 mm. Break within-profile ties geometrically.
    # In all unrestricted cases a slow action exists at each position.
    slow=-abs(geom[:,None]+10-M.D)-1.e4*(2-M.G)
    ranks={'nearest':slow,'no_I':model.scores(q)[1][0]}
    seen=np.zeros((n,15),bool);mark=np.zeros_like(seen)
    seen[i[:,None],a]=True;mark[i[:,None],a]=s
    assert np.all(seen.sum(1)==4)
    # The remaining two readers here are full-memory controls only.
    p=dict(np.load(('predictions_dev/' if tag=='legacy' else 'predictions/')+tag+'.npz'))
    ranks.update(original=p['base_scores'],full=p['primary_scores'])
    for k,key in [('nearest','nearest'),('no_I','W1I0A1'),('original','original'),('full','W1I1A1')]:
        assert np.array_equal(ranks[k].argmax(1),p[key])
    masks={'free':np.ones_like(seen),'untried':~seen,'avoid':~seen|mark,
           'prefer':np.where(mark.any(1)[:,None],mark,~seen)}
    choices={k+'_'+m:np.where(z,t,-np.inf).argmax(1) for k,t in ranks.items() for m,z in masks.items()}
    return a,s,choices,digest(b''.join(blobs))

def audit(tags,records,dest,label):
    a=np.concatenate([records[t][0] for t in tags])
    s=np.concatenate([records[t][1] for t in tags])
    y=np.concatenate([np.load('data/'+t+'_y.npz')['y'] for t in tags]).astype(bool)
    tried=np.take_along_axis(y,a,axis=1)
    missed=~tried.any(1)
    pos=s.any(1)
    report={'bits':{'total':s.size,'TP':int((s&tried).sum()),'FP':int((s&~tried).sum()),
        'TN':int((~s&~tried).sum()),'FN':int((~s&tried).sum())},
        'objects':{'n':len(a),'TP':int((pos&~missed).sum()),'FP':int((pos&missed).sum()),
        'TN':int((~pos&missed).sum()),'FN':int((~pos&~missed).sum())},
        'hashes':{t:records[t][-1] for t in tags}}
    choices={k:np.concatenate([records[t][2][k] for t in tags]) for k in records[tags[0]][2]}
    i=np.arange(len(y))
    actual=y[i,choices['full_free']]
    baseline=y[i,choices['original_free']]
    table=[]
    for cohort,mask in [('all',np.ones(len(a),bool)),('failed',missed),('prior',~missed),
                        ('original_misses',missed&y.any(1)&~baseline)]:
        for name,b in choices.items():
            z=y[i,b]
            ct=lambda x:int((mask&x).sum())
            r=dict(sample=label,cohort=cohort,method=name,n=int(mask.sum()),wins=ct(z),
                  full_gain=ct(actual&~z),full_harm=ct(~actual&z),baseline_gain=ct(z&~baseline),
                  baseline_harm=ct(~z&baseline),repeat=ct((b[:,None]==a).any(1)))
            table.append(r)
    with (dest/(label+'_flags.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['block','scene','slot','tried','support',*choices])
        ix=0
        for tag in tags:
            for row in range(len(records[tag][0])):
                w.writerow([tag,row//3,row%3,' '.join(map(str,a[ix])),''.join(map(str,s[ix].astype(int))),
                            *[b[ix] for b in choices.values()]])
                ix+=1
    return report,table

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    train=read('data/dev.npz');train_y=np.load('data/dev_y.npz')['y'].astype(float)
    m=M.Reader(I=False).fit(train,train_y)
    records={t:decide(t,m) for t in ['legacy','indigo','ochre']}
    result={};rows=[]
    for tags,label in [(['legacy'],'legacy'),(['indigo','ochre'],'first')]:
        result[label],r=audit(tags,records,dest,label);rows.extend(r)
    with (dest/'flags.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (dest/'flags.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    for key in records['legacy'][2]:
        print(key,*[r['wins'] for r in rows if r['method']==key and (r['sample']=='first' or r['cohort']=='original_misses')])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('validation/phase'))
    run(p.parse_args().out)
