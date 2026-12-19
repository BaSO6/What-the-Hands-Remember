from pathlib import Path
import sys, json, numpy as np
import measures as M
D=Path(__file__).resolve().parent
def compare(states,primary,other,metric):
    lookup={(r['world'],r['method']):float(r[metric]) for r in states}
    names=sorted({w for w,k in lookup})
    x,y=[np.array([lookup[w,k] for w in names]) for k in [primary,other]]
    task=np.array([int(w[-2:]) for w in names]);tt=np.unique(task)
    diff=x-y;u=np.array([diff[task==t].mean() for t in tt])
    ids=np.random.default_rng(12013).integers(len(tt),size=(20000,len(tt)))
    lo,hi=np.quantile(u[ids].mean(1),[.025,.975])
    drop=np.max((diff.sum()-diff)/max(len(diff)-1,1))
    stable=bool(diff.mean()<0 and sum(diff<0)>len(diff)/2 and sum(u<0)>len(tt)/2 and drop<0)
    return dict(method=primary,baseline=other,metric=metric,n=len(names),average=x.mean(),reference=y.mean(),
                reduction=1-x.mean()/y.mean() if y.mean()>0 else None,wins=sum(diff<0),ties=sum(diff==0),losses=sum(diff>0),
                task_wins=sum(u<0),task_ties=sum(u==0),task_losses=sum(u>0),task_delta=u.mean(),lo=lo,hi=hi,worst_after_drop=drop,stable=stable)
def score(stage,trial,write=False,quiet=False):
    M.here=D/stage
    folder=M.here/trial
    times=[];states=[]
    for f in sorted(folder.glob('*.npz')):
        if not (M.here/'physics'/f.stem/'proof.json').exists():continue
        z=np.load(f)
        methods=[k[:-5] for k in z.files if k.endswith('_cond') and k!='raw_cond']
        a,b=M.evalone(f,'total',methods)
        times+=a;states+=b
    if not states:return
    dest=D/'results'/stage/trial
    means=[];pairs=[];tasks=[];strata=[]
    all_tasks=sorted(set(r['task'] for r in states))
    if not quiet:print(stage,trial,len(states)//len(methods))
    groups={r['world']:int(r['win']) for r in M.read(D/'results/old_split.csv')}
    def summarize(entries):
        return {k:np.mean([r[k] for r in entries]) for k in list(entries[0])[3:]}
    for m in methods:
        rows=[r for r in states if r['method']==m]
        means.append(dict(method=m,**summarize(rows)))
        for t in all_tasks:
            g=[r for r in rows if r['task']==t]
            tasks.append(dict(task=t,method=m,n=len(g),**summarize(g)))
        if stage=='dev' and write:
            for i in (1,0):
                g=[r for r in rows if groups[r['world']]==i]
                strata.append(dict(previous_win=i,method=m,n=len(g),**summarize(g)))
        message=[]
        for k in methods:
            if k==m:continue
            for h in (['position','mean_mm','rotation','tv','contact','greedy_mm'] if write else ['position']):
                if not write and k not in ['out_fisher','fisher','smooth']:continue
                r=compare(states,m,k,h);pairs.append(r)
                if h=='position' and k in ['out_fisher','fisher','smooth']:
                    message.append('%s %d/%dt %s'%(k,r['wins'],r['task_wins'],('ok' if r['stable'] else '-')))
        r=means[-1]
        if not quiet:print('%11s %.7f %.6f %.6f %.6f %.7f %2d'%(m,r['position'],r['rotation'],r['mean_mm'],r['tv'],r['contact'],round(r['greedy']*len(rows))),*message)
    if write:
        for name,rows in [('times',times),('states',states),('tasks',tasks),('pairs',pairs),('means',means),('strata',strata)]:
            if rows:M.save(dest/(name+'.csv'),rows)
    return states
if __name__=='__main__':score(sys.argv[1],sys.argv[2],'--write' in sys.argv)
