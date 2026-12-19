from base import *
def run():
 start=time.perf_counter()
 pred=dict(np.load(I/'projection.npz'));gru=dict(np.load(I/'gru.npz'));linear=dict(np.load(I/'linear.npz'))
 frozen=np.load(I/'frozen.npz')
 meta={x['id']:x for x in read(I/'splits.json')}
 for sc,t,e,tr,te in folds():
  m=meta[f'{sc}-task-{t}']
  assert np.array_equal(m['test'],a['world'][te]) and np.array_equal(m['train'],a['world'][tr])
  for sd in seeds:
   tag=f'{sc}_{t}_{sd}_'
   assert np.array_equal(frozen[tag+'tr'],tr) and np.array_equal(frozen[tag+'te'],te)
 out=[];probs=[];main=[]
 for sc,e,ix in scopes():
  zero=np.zeros(len(ix),int);z=np.zeros((len(ix),7))
  record(out,sc,'B.NOOP',0,ix,z,zero,zero,'NOOP','policy')
  for ac in range(1,7):record(out,sc,'B.'+A[ac],0,ix,z,zero+ac,zero,'NOOP','policy')
  for typ in ['Current','History']:
   for i in ix:
    for j,ac in enumerate(A):
     row=dict(scope=sc,world=a['world'][i][-6:],task=T[i],input=typ,candidate=ac)
     for k in ['S','W','D','J','p0','r','h','R','H','pe']:
      v=linear[f'{sc}|task|{typ}|{k}'];row[k]=v[i,0 if k=='p0' else j]
     probs.append(row)
   for goal in ['S','W','D','J']:
    v=linear[f'{sc}|task|{typ}|{goal}'][ix]
    for menu in ['full','z']:
     record(out,sc,f'A4.{typ}.{goal}.{menu}',0,ix,v,choice(v,menu),zero,'NOOP',{'S':'p_success','W':'weighted_success'}.get(goal,'utility'))
  for L in [1,8]:
   vv=[gru[f'{sc}|task|GRU{L}s{sd}|W'][ix] for sd in seeds]
   for sd,v in zip(seeds+[9999],vv+[np.mean(vv,0)]):
    for menu in ['z','full']:
     c=choice(v,menu)
     record(out,sc,f'B.GRU{L}.{menu}',sd,ix,v,c,zero,'NOOP','weighted_success')
     if sc=='all' and menu=='z' and L==8:print('B8',sd,summary(Y[ix],c))
  for sd in seeds:
   ext={f'GRU{L}z':(gru[f'{sc}|task|GRU{L}s{sd}|W'][ix],'z') for L in [1,8]}
   ext.update(BCEz=(linear[sc+'|task|Current|S'][ix],'z'),JointZ=(linear[sc+'|task|History|J'][ix],'z'),Joint=(linear[sc+'|task|History|J'][ix],'full'))
   for r in [1,2,4,8,16,24]:
    s=[pred[f'{sc}_{sd}_{model}_{r}'][ix] for model in ['Global','Conditional']]
    bg=choice(s[0],n=10)
    gates={'0':(s[0],'full'),'1':(s[1],'full')}
    if r==4:gates.update(ext)
    for gn,(g,menu) in gates.items():
     q=choice(g,menu,10 if gn in ('0','1') else 12)
     for j,rank in enumerate(s):
      cand=np.round(rank[:,1:]-rank[:,[0]],10).argmax(1)+1
      c=np.where(q>0,cand,0)
      if gn==str(j):assert np.array_equal(c,q)
      nm='A'+gn+str(j) if gn in ('0','1') else gn+'.'+str(j)
      name=f'A1.r{r}.{nm}'
      record(out,sc,name,sd,ix,rank,c,bg if gn in ('0','1') else q,'A00' if gn in ('0','1') else gn,'rank_utility',g,rank)
      if r==4:main.append(dict(scope=sc,name=nm,sd=sd,**summary(Y[ix],c),**transition(Y[ix],bg if gn in ('0','1') else q,c)))
 csvout(O/'A1.csv',out);csvout(O/'A1_main.csv',main);csvout(O/'A4_probabilities.csv',probs)
 for r in main:
  if r['scope']=='all' and r['name'] in ['A00','A01','A10','A11']:print(*(r[k] for k in ['name','sd','success','R','H','U','act','switch_dU','add_dU','cancel_dU']))
 write(O/'a1_cost.json',dict(seconds=time.perf_counter()-start))
if __name__=='__main__':run()
