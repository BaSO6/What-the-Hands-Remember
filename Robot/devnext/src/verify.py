"""Independent audit from saved 7-vectors and simulator labels. No fitting."""
import json, pathlib, csv, itertools, numpy as np, pandas as pd
from collections import Counter
P=pathlib.Path
root=P("results")
names=['NOOP','X_POS','X_NEG','Y_POS','Y_NEG','Z_POS','Z_NEG']
W=json.loads(P('input/WORLD_MATRIX.json').read_text())
Y=np.array([[int(w['outcomes'][a]['success']) for a in names] for w in W])
world=np.array([w['world'][-6:] for w in W])
task=np.array([w['task'] for w in W])
clock=np.array([w['trigger_tick'] for w in W])
U=(Y-Y[:,[0]])*(1+Y[:,[0]])
assert len(set(world))==40 and Y[:,0].sum()==26 and Y.max(1).sum()==34
assert ((U>0).sum(),(U<0).sum())==(26,44)
inp=np.load("input/inputs.npz")
assert (clock==inp['clock']).all() and (task==inp['task']).all()
f=np.load(root/'history/frozen.npz')
seeds=['1729','2718','3141']
nfold=0
for scope in ('all','no02'):
    valid=(task!=2) if scope=='no02' else np.ones(40,bool)
    for j in set(task[valid]):
        for s in seeds:
            tag=f'{scope}_{j}_{s}'
            assert np.array_equal(f[tag+'_tr'],np.flatnonzero(valid & (task!=j)))
            te=np.flatnonzero(valid & (task==j))
            assert np.array_equal(f[tag+'_te'],te)
            assert not f[tag+'_current'][te,24:34].any()
            order=f[tag+'_order']
            assert (order[:,-1]==7).all() and (np.sort(order,axis=1)==np.arange(8)).all()
            nfold+=1
pair=pd.read_csv(root/'history/pairs.csv');NN=pair[pair.chosen==1]
assert len(set(NN.left)|set(NN.right))==40
for r in pair.itertuples():
    a,b=U[world==r.left][0],U[world==r.right][0]
    assert sum((a[i]-a[j])*(b[i]-b[j])<0 for i,j in itertools.combinations(range(1,7),2))==r.strict_reversals
    assert sum((a==max(a))&(b==max(b)))==r.joint_best
stats={'fold_seed_checks':nfold,'pairs_verified':len(pair),'matched_reversals':int(sum(NN.strict_reversals>0)),'matched_disjoint':int(sum(NN.joint_best==0)),'all_disjoint':int(sum(pair.joint_best==0))}
for name,col in [('history','model'),('projection','method'),('ablation','variant'),('transfer','variant')]:
    h=root/name
    d=dict(np.load(h/'predictions.npz'))
    w=pd.read_csv(h/'worlds.csv',dtype={'seed':str})
    keys=['scope',col]+([] if name=='history' else ['rank'])+['seed','menu']
    groups=dict(tuple(w.groupby(keys)))
    n=0;count=0;total=0
    for m in csv.DictReader((h/'metrics.csv').open()):
        ix=np.flatnonzero(task!=2) if m['scope']=='no02' else np.arange(40)
        suffix='_'+m['rank'] if 'rank' in m else ''
        def prob(seed):return d[m['scope']+'_'+seed+'_'+m[col]+suffix][ix]
        v=np.mean([prob(s) for s in seeds],axis=0) if m['seed']=='ensemble' else prob(m['seed'])
        assert np.isfinite(v).all()
        margin=(v-v[:,[0]]).round(10)
        if m['menu']=='z':margin[:,1:6]=-np.inf
        k=np.argmax(margin,axis=1)
        y=Y[ix,k];a=Y[ix,0];u=U[ix,k]
        best=U[ix].max(1) if m['menu']=='full' else np.maximum(U[ix,6],0)
        good=(a<y).astype(int);bad=(a>y).astype(int)
        for field,arr in [('base',a),('success',y),('R',good),('H',bad),('delta',y-a),('U',u),('regret',best-u),('act',k!=0)]:
            assert int(m[field])==arr.sum(),(field,m)
        assert abs(float(m['rate'])-y.mean())<1e-10 and int(m['n'])==len(ix)
        i,j=np.triu_indices(6,k=1);i+=1;j+=1
        v1=np.sign(v[:,i]-v[:,j]);v2=np.sign(U[ix][:,i]-U[ix][:,j])
        nonzero=(v2!=0).sum(1);right=((v2!=0)*(v1*v2+1)*.5).sum(1);z=nonzero>0
        assert int(m['strict_pairs'])==nonzero.sum() and int(m['pair_worlds'])==z.sum()
        assert abs(float(m['pair_macro'])-(right[z]/nonzero[z]).mean())<1e-10
        assert abs(float(m['pair_acc'])-right.sum()/nonzero.sum())<1e-10
        n+=1;total+=len(ix)
        if not m[col].startswith('random'):
            g=groups.pop(tuple(int(m[l]) if l=='rank' else m[l] for l in keys))
            assert (g.world==world[ix]).all() and (g.choice==np.array(names)[k]).all()
            assert np.allclose(g[names].to_numpy(),v,rtol=0,atol=1e-12)
            assert (g.R==good).all() and (g.H==bad).all() and (g.U==u).all() and (g.regret==best-u).all()
            assert (g.success==y).all() and (g.base==a).all()
            count+=len(ix)
    assert not groups and count==len(w)
    stats[name]=dict(metric_rows=n,world_evaluations=total,csv_rows=count)
    if name=='history':continue
    w=w[(w.menu=='full')&(w.seed!='ensemble')&(w['rank']==4)]
    left,right=('Global','Conditional') if name=='projection' else ('original','removeConditional')
    q=w[w[col]==left].merge(w[w[col]==right],on=['scope','world','task','seed'],validate='one_to_one')
    q['change']=np.select([q.choice_x==q.choice_y,q.choice_x=='NOOP',q.choice_y=='NOOP'],['same','start','cancel'],'switch')
    q['dU']=q.U_y-q.U_x
    q['dY']=q.success_y-q.success_x
    q['wins']=(q.dY>0).astype(int);q['losses']=(q.dY<0).astype(int)
    t=q.groupby(['scope','seed','change']).agg(n=('world','size'),dU=('dU','sum'),dY=('dY','sum'),wins=('wins','sum'),losses=('losses','sum'))
    t.to_csv(h/'rank4_switches.csv')
    print(name,t.groupby(['scope','change']).sum().loc['all'].to_string())
(root/'verification.json').write_text(json.dumps(stats,indent=2))
print(stats)
