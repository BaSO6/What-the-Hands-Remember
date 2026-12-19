"""Join held predictions to E1 labels. Never fit a classifier in this step."""
import itertools
from follow import *
def stats(y,c,w):
    d=summary(y,c)
    for k in ['policy_calls','physical_steps','policy_seconds']:
        d[k]=sum(row['costs'][A[j]][k] for row,j in zip(w,c))
        d['d_'+k]=d[k]-sum(row['costs']['NOOP'][k] for row in w)
    return d
def run(out):
    out.mkdir(exist_ok=False)
    a,y,ws=data();task=a['task'];ids=a['world'];p={}
    for path in ['v1b/oof.npz','gru/oof.npz','follow/pool_oof.npz','follow/nested_oof.npz']:
        v=dict(np.load(ROOT/path,allow_pickle=False));assert not set(p)&set(v);p.update(v)
    for sc,sp,L in itertools.product(['all','no02'],['world','task'],[1,8]):
        p[f'{sc}|{sp}|GRU{L}mean|W']=np.mean([p[f'{sc}|{sp}|GRU{L}s{seed}|W'] for seed in (1729,2718,3141)],axis=0)
    summaries=[];taskrows=[];allrows=[];changes=[];probs=[];focus=[];quality=[];sensitivity=[]
    for sc,sp in itertools.product(['all','no02'],['world','task']):
        ix=np.where(task!=2)[0] if sc=='no02' else np.arange(40)
        n=len(ix);tt=task[ix];Y=y[ix];wo=[ws[j] for j in ix];tag={'scope':sc,'split':sp}
        z=Y[:,0];nb=np.array([s[-6:] for s in ids[ix]])
        ds=np.zeros(40,int);emp=ds.copy();fold=ds.copy()
        for s,h,u,tr,te in splits(a):
            if (s,h)!=(sc,sp):continue
            ds[te]=proposal(y[tr],task[tr]);fold[te]=int(u)
            matches=tr[task[tr]==task[te[0]]]
            if len(matches):emp[te]=((1+y[matches,:1])*y[matches]).sum(0).argmax()
        d=ds[ix];assert np.all(d>0)
        decisions={str(name):np.full(n,j,int) for j,name in enumerate(A)}
        decisions['Task_3world_U']=emp[ix]
        for feature in dict.fromkeys(k.split('|')[2] for k in p if k.startswith(sc+'|'+sp+'|')):
            q={k.split('|')[-1]:v[ix] for k,v in p.items() if k.startswith(f'{sc}|{sp}|{feature}|')}
            assert all(np.isfinite(v).all() for v in q.values())
            if 'p0' in q:
                decisions[feature+'_risk_z']=np.where(q['p0'][:,0]<.5,6,0)
                decisions[feature+'_risk_trainDir']=np.where(q['p0'][:,0]<.5,d,0)
                assert np.allclose(q['pe'],q['p0']+q['R']-q['H'])
                assert np.allclose(q['J'],q['R']-2*q['H'])
                assert np.allclose(q['R']+q['H']+q['p0']-q['H']+1-q['p0']-q['R'],1)
                for cost in [1,1.5,2,3]:
                    c=pick(q['R']-cost*q['H'],'full')
                    if cost==1:assert np.array_equal(c,pick(q['pe'],'full'))
                    sensitivity.append(dict(**tag,feature=feature,penalty=cost,**summary(Y,c),actual_objective=float(((1+(cost-1)*z)*(Y[np.arange(n),c]-z)).sum())))
            for g in GOALS+['Nested']:
                if g not in q:continue
                s=q[g]
                for mode in (['full'] if g=='Nested' else ['full','z','trainDir']):
                    b,gain=margin(s,mode,d)
                    c=np.where(gain>0,b,0)
                    if mode!='trainDir':assert np.array_equal(c,pick(s,mode))
                    decisions[f'{feature}_{g}_{mode}']=c
            for label,truth in [('S',Y),('pe',Y),('p0',Y[:,[0]]),('R',(1-Y[:,[0]])*Y),('H',Y[:,[0]]*(1-Y))]:
                if label not in q:continue
                u=q[label];assert (u>=0).all() and (u<=1).all()
                if label!='p0':u=u[:,1:];truth=truth[:,1:]
                v=np.clip(u,1e-12,1-1e-12)
                quality.append(dict(**tag,feature=feature,target=label,brier=np.mean((u-truth)**2),logloss=-np.mean(truth*np.log(v)+(1-truth)*np.log1p(-v)),mean_prediction=u.mean(),realized=truth.mean()))
            for i,j in enumerate(ix):
                for k,cand in enumerate(A):
                    row=dict(**tag,feature=feature,fold=fold[j],world=ids[j],task=tt[i],tick=a['clock'][j],candidate=cand)
                    for key in ['S','W','D','p0','r','h','R','H','pe','J','Jind','Nested']:
                        row[key]=q[key][i,0 if key=='p0' else k] if key in q else ''
                    if 'p0' in q:row.update(P00=1-row['p0']-row['R'],P01=row['R'],P10=row['H'],P11=row['p0']-row['H'])
                    else:row.update(P00='',P01='',P10='',P11='')
                    probs.append(row)
        for goal in ['S','W','D','J']:
            for gate in ['Current','History']:
                act=decisions[f'{gate}_{goal}_full']>0
                for rank in ['Current','History','z']:
                    j=np.full(n,6) if rank=='z' else np.argmax(np.round(p[f'{sc}|{sp}|{rank}|{goal}'][ix,1:],12),axis=1)+1
                    decisions[f'cross_{goal}_gate{gate}_rank{rank}']=np.where(act,j,0)
        for name,c in decisions.items():
            ev=Y[np.arange(n),c];r=(1-z)*ev;h=z*(1-ev)
            hdr=dict(**tag,method=name)
            summaries.append(dict(**hdr,**stats(Y,c,wo),t02_R=r[tt==2].sum(),t02_H=h[tt==2].sum(),outside02_U=(r-2*h)[tt!=2].sum()))
            for t in np.unique(tt):
                ok=tt==t;taskrows.append(dict(**hdr,task=t,**summary(Y[ok],c[ok])))
            for i,j in enumerate(ix):
                row=dict(**hdr,world=ids[j],task=tt[i],trigger=a['clock'][j],fold=fold[j],train_proposal=A[d[i]],choice=A[c[i]],base=z[i],success=ev[i],R=r[i],H=h[i],U=r[i]-2*h[i],delta=ev[i]-z[i],policy_calls=ws[j]['costs'][A[c[i]]]['policy_calls'],physical_steps=ws[j]['costs'][A[c[i]]]['physical_steps'])
                allrows.append(row)
            refs=['NOOP','Z_NEG','Current_S_z','Current_J_full','History_J_full']
            if name.endswith('_full') and name[:-4]+'z' in decisions:refs.append(name[:-4]+'z')
            if name.startswith('History'):refs.append(name.replace('History','Current',1))
            if name.startswith('GRU8'):refs.append(name.replace('GRU8','GRU1',1))
            for ref in dict.fromkeys(refs):
                if ref not in decisions: continue
                changes.append(dict(**hdr,reference=ref,**transition(Y,decisions[ref],c)))
        for i,j in enumerate(ix):
            item=dict(**tag,world=nb[i],task=tt[i],clock=a['clock'][j],base=z[i],
                      winning=' '.join(A[np.where(Y[i]==1)[0]]),trainDir=A[d[i]])
            for n0 in ['Current_S_z','Current_S_full','History_J_full','History_J_z','Current_J_full','GRU1s1729_W_z','GRU8s1729_W_z','GRU8s2718_W_z','GRU8s3141_W_z','GRU8s1729_W_full','Nested_fixedZ_Nested_full','Nested_trainDir_Nested_full']:
                if n0 not in decisions:
                    item[n0]=item[n0+'_U']='';continue
                k=decisions[n0][i];item[n0]=A[k];item[n0+'_U']=(Y[i,k]-z[i])*(1+z[i])
            for f in ['Current','History']:
                for goal in ['S','p0','R','H','pe','J']:
                    for k,v in enumerate(p[f'{sc}|{sp}|{f}|{goal}'][j]):item[f+'_'+goal+('_'+A[k] if goal!='p0' else '')]=v
            for f in ['GRU1s1729','GRU8s1729']:
                for k,v in enumerate(p[f'{sc}|{sp}|{f}|W'][j]):item[f+'_W_'+A[k]]=v
            focus.append(item)
    for file,rows in [('metrics',summaries),('tasks',taskrows),('worlds',allrows),('transitions',changes),('probabilities',probs),('focus',focus),('calibration',quality),('lambda',sensitivity)]:
        csvout(out/(file+'.csv'),rows);print(file,len(rows))
    z=y[:,0];R=(1-z[:,None])*y[:,1:];H=z[:,None]*(1-y[:,1:])
    rows=[]
    for k in range(7):
        for sub in itertools.combinations(range(1,7),k):
            rows.append(dict(n=k,menu=' '.join(A[list(sub)]) if k else 'NOOP',rescue=np.sum((1-z)*np.max(y[:,[0,*sub]],axis=1)),harm_opportunity=np.sum(z*(1-np.min(y[:,[0,*sub]],axis=1)))))
    csvout(out/'hindsight_menu.csv',rows)
    taskpost=np.zeros(40,int)
    for t in np.unique(task):
        idx=task==t;taskpost[idx]=np.sum((1+y[idx,:1])*y[idx],axis=0).argmax()
    write(out/'diagnostics.json',dict(posthoc_task=summary(y,taskpost),posthoc_menu=summary(y,y.argmax(1)),branch_R=R.sum(),branch_H=H.sum(),branch_same=240-R.sum()-H.sum(),support={k:[int(b.any(1).sum()),len(set(task[b.any(1)]))] for k,b in [('R',R),('H',H),('FF',(1-z[:,None])*(1-y[:,1:])),('SS',z[:,None]*y[:,1:])]}))
if __name__=='__main__':run(Path(sys.argv[1]))
