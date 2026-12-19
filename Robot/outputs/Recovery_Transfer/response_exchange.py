"""Exploratory sensor replacement using only the old material intervention grid.

Use all 1,395 unordered same-subject pairs. Pair directions are scored together.
Each bridge replaces the decodable target response from an actual recorded
history. Endpoint scores use fully real histories. Interior channel mixtures
are functional interventions in a reader, not new physical worlds.
"""
from pathlib import Path
import itertools,csv,json,sys
import numpy as np
import action_model as M
from memory import read,unpack,digest

GROUPS=('finger_force','aperture','image_track')
COLS=(slice(4,6),slice(3,4),slice(8,11))

def prepare(root):
    worlds=json.loads((root/'worlds.json').read_text())
    names=sorted(worlds)
    labels=np.array([worlds[name]['outcomes'] for name in names],int)
    slots=np.array([worlds[name]['slot'] for name in names])
    ids=[(worlds[name]['scene'],worlds[name]['slot']) for name in names]
    pairs=np.array([(u,v) for u,v in itertools.combinations(range(len(ids)),2) if ids[u]==ids[v]])
    assert len(names)==310 and pairs.shape==(1395,2)
    h=[]
    with np.load(root/'archives.npz') as z:
        for name in names:
            sha=worlds[name]['sha'];b=z[sha].tobytes()
            assert digest(b)==sha
            h.extend(unpack(b))
    a,x=(np.stack(v).astype(tp) for v,tp in zip(zip(*h),(int,float)))
    u,v=(pairs*3+slots[pairs]).T
    assert np.array_equal(a[u],a[v])
    assert np.array_equal(x[u,:,0,8:],x[v,:,0,8:]),'initial vision differs'
    return names,ids,pairs,labels,slots,a,x

def mixed_predictions(root):
    names,ids,pairs,y,k,a,x=prepare(root)
    t=read('data/dev.npz');zy=np.load('data/dev_y.npz')['y'].astype(float)
    full=M.Reader().fit(t,zy)
    index=np.arange(310)*3+k
    base=full.scores((a,x))
    endpoint={'primary':base[1][0][index].argmax(1),'flat160':base[0][index].argmax(1)}
    choices=list(csv.DictReader((root/'decisions.csv').open()))
    for key,act in endpoint.items():
        assert [r['id'] for r in choices]==names
        assert list(act)==[int(r[key]) for r in choices]
    results={s:np.zeros((8,len(pairs),2),int) for s in endpoint}
    for key,q in results.items():q[0]=endpoint[key][pairs[:,::-1]];q[7]=endpoint[key][pairs]
    for start in range(0,len(pairs),150):
        ij=pairs[start:start+150]
        targets=ij.ravel()
        donors=ij[:,::-1].ravel()
        # Keep complete rows in their natural slot order for feature construction.
        # Other slots and channel groups unused by the reader stay fixed.
        allidx=(3*targets[:,None]+np.arange(3)[None,:]).ravel()
        idx=np.arange(len(targets))*3+k[targets]
        dst=3*targets+k[targets];src=3*donors+k[donors]
        for code in range(8):
            xx=x[allidx].copy()
            for j,col in enumerate(COLS):
                xx[idx,:,:,col]=x[dst if code&(1<<j) else src,:,:,col]
            X,Z=M.inputs((a[allidx],xx),True)
            direct=M.score_direct(full.main,X[idx])
            tang=M.score_edges(full.edge,Z[idx],True)
            pred=M.aggregate(direct,tang,True)[0].argmax(1)
            for key,act in [('primary',pred),('flat160',direct.argmax(1))]:
                q=results[key][code,start:start+len(ij)]
                if code in [0,7]:assert np.array_equal(q,act.reshape(-1,2))
                q[:]=act.reshape(-1,2)
    return names,ids,pairs,y,results

def summarize(root,store):
    names,ids,ij,y,results=mixed_predictions(root)
    u,v=ij.T
    changed=(y[u]!=y[v]).any(1)
    solvable=y[u].any(1)&y[v].any(1)
    disjoint=solvable&~(y[u].astype(bool)&y[v].astype(bool)).any(1)
    assert int(disjoint.sum())==57
    report={};rows=[]
    for key,actions in results.items():
        end=y[ij,actions]
        g=end.sum(2)
        assert g.shape==(8,len(ij))
        credit=np.zeros((len(ij),3),int)
        for path in itertools.permutations(range(3)):
            s=0
            for j in path:
                h=s|(1<<j)
                credit[:,j]+=g[h]-g[s]
                s=h
        assert np.array_equal(credit.sum(1),6*(g[-1]-g[0]))
        q=report[key]={}
        for label,m in [('all',np.ones(len(ij),bool)),('different',changed),('disjoint',disjoint),('same_set',~changed)]:
            improved=g[7,m]>g[0,m];harmed=g[7,m]<g[0,m]
            distinct=sorted(set(ids[k] for k in u[m]))
            mm=[m&np.array([ids[k]==t for k in u]) for t in distinct]
            q[label]=dict(pairs=int(m.sum()),subjects=len(distinct),decisions=2*int(m.sum()),
                correct_real=int(g[7,m].sum()),correct_swapped=int(g[0,m].sum()),
                rescued_pairs=int(improved.sum()),harmed_pairs=int(harmed.sum()),unchanged_pairs=int((~improved&~harmed).sum()),
                solve_both_real=int((g[7,m]==2).sum()),solve_both_swapped=int((g[0,m]==2).sum()),
                net_pp=round(float((g[7,m]-g[0,m]).mean()*50),6),
                subject_balanced_pp=round(float(np.mean([(g[7,x]-g[0,x]).mean()*50 for x in mm])),6),
                attributions_decisions=dict(zip(GROUPS,np.round(credit[m].sum(0)/6.,6))),
                recover_one_channel=[int(g[1<<j,m].sum()) for j in range(3)],
                drop_one_channel=[int(g[7-(1<<j),m].sum()) for j in range(3)])
        assert q['same_set']['net_pp']==0.
        for i,(a,b) in enumerate(ij):
            rows.append(dict(reader=key,scene=ids[a][0],slot=ids[a][1],a=names[a],b=names[b],disjoint=int(disjoint[i]),
                successes_per_mask=' '.join(map(str,g[:,i])),chosen_per_mask=' '.join(str(l)+'/'+str(r) for l,r in actions[:,i]),
                **dict(zip(GROUPS,np.round(credit[i]/6.,6)))))
    store.mkdir(exist_ok=True,parents=True)
    with (store/'exchanges.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (store/'exchanges.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    for key in report:print(key,report[key]['disjoint'])
if __name__=='__main__':summarize(Path('twins/results'),Path(sys.argv[1]))
