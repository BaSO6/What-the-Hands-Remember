"""Exact same-task shuffle of the assigned ACTIONS, preserving per-task counts.
Descriptive counterfactual, not a randomization-test p-value."""
from core import *
import itertools,collections
def dist(y,c,t):
    prev={(0,0):1.}
    for task in np.unique(t):
        ix=t==task;labels=y[ix];z=labels[:,0]
        assert ix.sum()==4
        ct=collections.Counter()
        for choice in itertools.permutations(c[ix]):
            e=labels[np.arange(4),choice]
            ct[(int(e@(1-z)),int((1-e)@z))]+=1
        now=collections.defaultdict(float)
        for (r1,h1),a in prev.items():
            for (r2,h2),b in ct.items():now[r1+r2,h1+h2]+=a*(b/24.)
        prev=now
    assert abs(sum(prev.values())-1)<1e-10
    return prev
if __name__=='__main__':
    a,y,w=data();groups=collections.defaultdict(list);rec=[]
    for row in csv.DictReader((ROOT/'result/worlds.csv').open()):
        if row['split']=='task':groups[row['scope'],row['method']].append(row)
    for (sc,m),rows in groups.items():
        ix=np.where(a['task']!=2)[0] if sc=='no02' else np.arange(40)
        assert list(a['world'][ix])==[e['world'] for e in rows]
        c=np.array([list(A).index(e['choice']) for e in rows]);s=summary(y[ix],c)
        d=dist(y[ix],c,a['task'][ix]);R=sum(r*p for (r,h),p in d.items());H=sum(h*p for (r,h),p in d.items())
        rec.append(dict(scope=sc,method=m,**s,shuffle_R=R,shuffle_H=H,shuffle_U=R-2*H,shuffle_success=s['base']+R-H,observed_minus_shuffle_U=s['U']-R+2*H,shuffle_fraction_as_high_U=sum(p for (r,h),p in d.items() if r-2*h>=s['U'])))
    csvout(ROOT/'result/action_shuffle.csv',rec)
