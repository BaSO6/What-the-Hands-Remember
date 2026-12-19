"""Counterfactual exchanges. Inputs read by the trained policies are limited to
the original 27,254-byte histories. All physical values remain in the scorer.
"""
from pathlib import Path
import numpy as np
from itertools import permutations
from collections import Counter
import sys,json,csv,argparse
from memory import read,digest,unpack
from controlled_pairs import targets,FACTORS
import baseline as B
from action_model import Reader,geometry,POS

def load_raw(folder):
    table=[];archive={}
    names=('dy','dx','yaw','mass','mu')
    assert FACTORS==names
    old=list(csv.DictReader(open('development/old_parameters_diagnostic.csv')))
    old={(int(x['scene']),int(x['slot'])):x for x in old if x['split']=='legacy'}
    oldy=np.load('data/legacy_y.npz')['y']
    oldhash=np.load('branches/legacy.npz')['hashes']
    oldmem=np.load('data/legacy.npz')['sha256']
    for i in range(320):
        f=folder/f'{i:04}.json'
        t=json.loads(f.read_text())
        p,side,mask=i//64,i//32%2,i%32
        pair=targets()[p];k=pair[2]
        assert [t[j] for j in ('ix','pair','side','mask','scene','slot')]==[i,p,side,mask,pair[side],k]
        b=f.with_suffix('.bin').read_bytes()
        assert digest(b)==t['sha']
        if t['sha'] in archive:assert b==archive[t['sha']].tobytes()
        else:archive[t['sha']]=np.frombuffer(b,'u1')
        assert t['parameters']==[float(old[pair[(mask>>j)&1],k][key]) for j,key in enumerate(names)]
        if mask==31*side:
            base=pair[side]
            assert oldmem[base].decode()==t['sha'] and np.array_equal(oldy[base*3+k],t['labels'])
            for a in range(15):
                assert t['hashes'][a]==[h.tobytes().hex() for h in oldhash[base*3+k,a]]
        table.append(t)
    return table,archive

def predict(table,archive):
    trial=[row for z in table for row in unpack(archive[z['sha']].tobytes())]
    h=tuple(np.stack(v).astype(k) for v,k in zip(zip(*trial),(int,float)))
    t=read('data/dev.npz'); y=np.load('data/dev_y.npz')['y'].astype(float)
    ix=np.arange(len(table))*3+np.array([z['slot'] for z in table])
    X=B.features(h)
    base=B.fit(B.features(t),y);base.n_jobs=1
    primary=Reader().fit(t,y)
    q,(score,_,_)=primary.scores(h)
    actions=dict(original=B.predict(X,base).argmax(1),full=score.argmax(1),flat160=q.argmax(1),
            nearest=10+abs(geometry(h)[-1][:,None]+10-POS).argmin(1))
    for key,which in [('no_W','W'),('no_A','A'),('no_I','I')]:
        actions[key]=Reader(**{which:False}).fit(t,y).choose(h)
    actions={k:v[ix] for k,v in actions.items()}
    legacy=np.load('predictions_dev/legacy.npz')
    tags={'original':'original','full':'W1I1A1','flat160':'flat160','nearest':'nearest',
          'no_W':'W0I1A1','no_A':'W1I1A0','no_I':'W1I0A1'}
    for j,z in enumerate(table):
        if z['mask']==31*z['side']:
            for method,k in tags.items():
                assert legacy[k][z['scene']*3+z['slot']]==actions[method][j]
    signature=[digest(a.tobytes()+x.tobytes()) for a,x in [trial[j] for j in ix]]
    return actions,signature

def csvfile(dest,rows):
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def estimate(table,archive,out):
    actions,sig=predict(table,archive)
    Y=np.array([t['labels'] for t in table]).astype(bool)
    rows=[];pairs=[];edges=[];totals=Counter()
    for i,t in enumerate(table):
        rows.append(dict(ix=i,scene=t['scene'],slot=t['slot'],pair=t['pair'],side=t['side'],
            mask=t['mask'],solves=' '.join(map(str,np.flatnonzero(Y[i]))),archive=t['sha'],
            **{k:a[i] for k,a in actions.items()}))
    for p,(left,right,k) in enumerate(targets()):
        A=Y[p*64];B=Y[p*64+63]
        assert A.any() and B.any() and not (A&B).any()
        delta=Y[:,B].mean(1)-Y[:,A].mean(1)
        assert delta[p*64]==-1 and delta[p*64+63]==1
        for side in (0,1):
            c=p*64+side*32
            phi=np.zeros(5)
            for order in permutations(range(5)):
                a=c
                for j in order:
                    b=a+(1<<j)
                    phi[j]+=delta[b]-delta[a]
                    a=b
            phi/=120.
            assert abs(phi.sum()-delta[c+31]+delta[c])<1e-8
            pairs.append(dict(left=left,right=right,slot=k,recipient=(left,right)[side],
                all_A=round(delta[c],6),all_B=round(delta[c+31],6),**dict(zip(FACTORS,np.round(phi,6)))))
            for j,factor in enumerate(FACTORS):
                step=1<<j
                for mask in range(32):
                    if mask&step:continue
                    u=c+mask;v=u+step
                    assert sum(a!=b for a,b in zip(table[u]['parameters'],table[v]['parameters']))==1
                    opposite=bool(Y[u].any() and Y[v].any() and not (Y[u]&Y[v]).any())
                    identical=table[u]['sha']==table[v]['sha']
                    if sig[u]==sig[v]:assert all(vec[u]==vec[v] for vec in actions.values())
                    d=dict(left=left,right=right,recipient=(left,right)[side],factor=factor,u=u,v=v,
                           different_set=int(not np.array_equal(Y[u],Y[v])),
                           solvability_changed=int(Y[u].any()!=Y[v].any()),disjoint=int(opposite),
                           same_archive=int(identical),same_target_fp16=int(sig[u]==sig[v]),
                           delta=round(delta[v]-delta[u],6))
                    for tag,a in actions.items():
                        d[tag+'_switch']=int(a[u]!=a[v])
                        d[tag+'_both']=int(Y[u,a[u]] and Y[v,a[v]])
                    edges.append(d)
    assert len(edges)==800 and len(pairs)==10
    result=dict(n=320,distinct_archives=len(archive),originals=10,
        opposite_endpoints_recreated=sum(x['all_A']==-1 and x['all_B']==1 for x in pairs),
        total_flips={},reader_wins={t:int(Y[np.arange(320),u].sum()) for t,u in actions.items()},
        oracle=int(Y.any(1).sum()))
    for key in FACTORS:
        e=[x for x in edges if x['factor']==key]
        assert len(e)==160
        w=[x for x in e if x['disjoint']]
        result['total_flips'][key]=dict(n=len(e),set_changed=sum(x['different_set'] for x in e),
           phi_mean=round(float(np.mean([x[key] for x in pairs])),6),
           phi_abs_mean=round(float(np.mean([abs(x[key]) for x in pairs])),6),
           solvability_changed=sum(x['solvability_changed'] for x in e),
           disjoint=len(w),disjoint_same_archive=sum(x['same_archive'] for x in w),
           disjoint_same_target=sum(x['same_target_fp16'] for x in w),
           disjoint_switches={tag:sum(x[tag+'_switch'] for x in w) for tag in actions},
           disjoint_solve_both={tag:sum(x[tag+'_both'] for x in w) for tag in actions})
    csvfile(out/'worlds.csv',rows);csvfile(out/'attribution.csv',pairs);csvfile(out/'changes.csv',edges)
    (out/'report.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(result['reader_wins'],result['opposite_endpoints_recreated'])
    for k,v in result['total_flips'].items():
        print(k,v['set_changed'],v['disjoint'],v['disjoint_same_archive'],v['phi_mean'],v['disjoint_solve_both'])

if __name__=='__main__':
    config=argparse.ArgumentParser()
    config.add_argument('--raw',type=Path)
    config.add_argument('--input',type=Path,default=Path('crossover/measured'))
    config.add_argument('--output',type=Path,default=Path('crossover/analysis'))
    args=config.parse_args()
    if args.raw:
        table,archive=load_raw(args.raw)
        args.input.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.input/'archives.npz',**archive)
        (args.input/'worlds.json').write_text(json.dumps(table,sort_keys=True)+'\n')
    with np.load(args.input/'archives.npz') as z:
        archive=dict(z)
    assert all(k==digest(v.tobytes()) for k,v in archive.items())
    table=json.loads((args.input/'worlds.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    estimate(table,archive,args.output)
