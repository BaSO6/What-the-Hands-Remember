from base import *
import pandas as pd
def run():
 tab=pd.concat([pd.read_csv(O/(k+'.csv'),float_precision='round_trip') for k in ['A1','A2','A3']],ignore_index=True)
 assert np.isfinite(tab[list(A)]).all().all()
 assert not tab.duplicated(['method','scope','seed','world']).any()
 p=np.array([int(k[:2]) for k in tab.world]);q=np.array([list(A).index(v) for v in tab.choice]);b=np.array([list(A).index(v) for v in tab.ref])
 assert np.array_equal(T[p],tab.task) and np.array_equal(G[p,q],tab.U)
 assert np.array_equal(tab.Y,Y[p,q]) and np.array_equal(tab.Yb,Y[p,b]) and np.array_equal(tab.dU,G[p,q]-G[p,b])
 assert np.array_equal(tab.R,(tab.Y>tab.Y0).astype(int)) and np.array_equal(tab.H,(tab.Y<tab.Y0).astype(int))
 assert np.array_equal(tab.regret,G[p].max(1)-tab.U)
 cost={r['world'][-6:]:{v['candidate']:v for v in r['branches']} for r in read(I/'costs.json')}
 tab['policy_calls']=[cost[k][l]['policy_calls'] for k,l in zip(tab.world,tab.choice)]
 tab['physical_steps']=tab.policy_calls+10
 assert all((cost[w][k]['success'],cost[w][k]['utility'])==(Y[i,j],G[i,j]) for i,w in enumerate([str(w)[-6:] for w in a['world']]) for j,k in enumerate(A))
 tab['tick']=a['clock'][p];tab['oracle_best_U']=G[p].max(1)
 tab['hit']=(tab.regret==0).astype(int)
 tab['rescuable']=(tab.oracle_best_U>0).astype(int)
 tab['rank_correct']=0.;tab['strict']=0
 for j,k in itertools.combinations(range(1,7),2):
  r=G[p,j]-G[p,k];d=tab['rank_'+A[j]]-tab['rank_'+A[k]]
  tab['rank_correct']+=(r*d>0)*1.+.5*((d==0)&(r!=0));tab['strict']+=(r!=0).astype(int)
 notrank=tab.kind.isin(['reference_action','policy'])
 tab.loc[notrank,['rank_correct','strict']]=np.nan
 tab['gate_margin']=tab[['gate_'+k for k in A[1:]]].max(axis=1)-tab.gate_NOOP
 tab.loc[tab.method.str.match(r'A1\.r4\.(GRU1z|GRU8z|JointZ|BCEz)\.') | tab.method.str.endswith('.z'),'gate_margin']=tab.gate_Z_NEG-tab.gate_NOOP
 tab.loc[notrank | tab.kind.eq('increment'),'gate_margin']=np.nan
 tab['seed_role']=tab.seed.map({0:'deterministic',9999:'ensemble'}).fillna('fit')
 tab['seed_role']=np.where(tab.method.str.startswith('A2.') & (tab.method.str.contains('BCEz|NOOP')),'deterministic_copy',tab.seed_role)
 tab.sort_values(['scope','method','seed','task','world']).to_csv('PER_WORLD_PREDICTIONS.csv',index=False)
 keys=['scope','method','seed'];cols=['Y0','Y','R','H','U','regret','active','hit','policy_calls','physical_steps','dY','dU','rescuable','strict','rank_correct']
 def group(keys):
  t=tab.groupby(keys);x=t[cols].sum().reset_index();x['n']=t.size().values
  x['delta']=x.Y-x.Y0;x['success_rate']=x.Y/x.n;x['delta_pp']=x.delta*100/x.n;x['pair_accuracy']=x.rank_correct/x.strict
  x['rescue_rate']=x.R/(x.n-x.Y0);x['harm_rate']=x.H/x.Y0
  return x
 met=group(keys);per=group(keys+['task'])
 assert (met.n==np.where(met.scope=='all',40,36)).all()
 assert (met.U==met.R-2*met.H).all() and (met.delta==met.R-met.H).all()
 per.to_csv(O/'BY_TASK.csv',index=False)
 met.to_csv('ALL_METHOD_COMPARISON.csv',index=False)
 avg=met[met.seed!=9999].drop(columns=['seed']).groupby(['scope','method']).mean().reset_index()
 avg.to_csv(O/'SEED_MEANS.csv',index=False)
 # Paired changes relative to references; additionally contrast both rankings with gate fixed.
 z=tab[['scope','method','seed','task','world','ref','choice','change','reference','dY','dU']].copy()
 z['comparison']='declared'
 extra=[]
 for sc in ['all','no02']:
  for sd in seeds:
   b1=tab[(tab.scope==sc)&(tab.seed==sd)]
   for src,dst in [(f'A1.r4.{i}0',f'A1.r4.{i}1') for i in ('A0','A1','GRU1z.','GRU8z.','BCEz.','JointZ.','Joint.')]+[('A3.r4.Cond','A3.r4.Dual'),('A3.r4.Cond','A3.r4.GlobalCond'),('A3.r4.SelfRead','A3.r4.CrossRead')]:
    y=b1[b1.method==src].sort_values('world');w=b1[b1.method==dst].sort_values('world')
    assert len(y)>0 and np.array_equal(y.world,w.world)
    if src.startswith('A1'):assert np.array_equal(y.active,w.active)
    u=w[['scope','method','seed','task','world','choice']].copy();u['reference']=src;u['ref']=y.choice.values
    u['dY']=w.Y.values-y.Y.values;u['dU']=w.U.values-y.U.values
    u['change']=np.select([u.choice==u.ref,u.choice=='NOOP',u.ref=='NOOP'],['same','cancel','start'],'switch')
    u['comparison']='fixed_gate' if src.startswith('A1') else 'capacity'
    extra.append(u)
 p1=pd.concat([z]+extra);p1['gains']=(p1.dY>0).astype(int);p1['losses']=(p1.dY<0).astype(int)
 p1.groupby(['comparison','scope','method','seed','reference','change']).agg(n=('world','size'),wins=('gains','sum'),losses=('losses','sum'),delta=('dY','sum'),utility_delta=('dU','sum')).reset_index().to_csv('GATE_RANKING_DECOMPOSITION.csv',index=False)
 p1[p1.comparison!='declared'].to_csv(O/'contrasts.csv',index=False)
 # Exploratory paired bootstrap of task means, averaging seeds inside each task.
 rng=np.random.default_rng(20261212);ci=[]
 for sc,e,ix in scopes():
  z=per[(per.scope==sc)&(per.seed!=9999)].groupby(['method','task'])[['Y','U']].mean()
  index=rng.integers(len(ix)//4,size=(30000,len(ix)//4))
  for src,dst in [('A1.r4.A00','A1.r4.A01'),('A1.r4.A10','A1.r4.A11'),('A3.r4.Cond','A3.r4.Dual'),('A3.r4.Cond','A3.r4.GlobalCond'),('A2.ref.BCEz','A2.Current.BCEz.full'),('B.NOOP','A2.Current.BCEz.full'),('B.NOOP','B.GRU8.z'),('A2.ref.GRU8z','A2.Current.GRU8z.full')]:
   q=z.loc[dst]-z.loc[src]
   draws=q.to_numpy()[index].sum(1)
   lo,hi=np.quantile(draws,[.025,.975],axis=0)
   ci.append(dict(scope=sc,src=src,dst=dst,dU=q.U.sum(),U_lo=lo[1],U_hi=hi[1],dY=q.Y.sum(),Y_lo=lo[0],Y_hi=hi[0],delta_pp=q.Y.sum()*100/len(ix),pp_lo=lo[0]*100/len(ix),pp_hi=hi[0]*100/len(ix),n_tasks=len(index[0]),n_worlds=len(ix)))
 csvout(O/'paired_bootstrap.csv',ci)
 print('world rows',len(tab),'metric rows',len(met),'per task',len(per))
 assert set(tab.query("method=='A2.Current.BCEz.full' and scope=='all' and dU!=0").world)=={'24_t04','22_t02'}
 for sc in ('all','no02'):
  print(met[(met.scope==sc)&met.method.isin(['A1.r4.A01','A1.r4.A00','A2.Current.BCEz.full','A3.r4.Dual'])][['method','seed','Y','R','H','U','active']].to_string(index=False))
if __name__=='__main__':run()
