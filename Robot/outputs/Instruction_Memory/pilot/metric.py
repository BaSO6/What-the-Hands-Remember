"""Cross-family disagreement minus within-family disagreement. Standard library only.
Use one row per independent wording. Average repeated stochastic rollouts first by
computing the statistic per matched seed, then averaging matched seed values.
"""
from pathlib import Path
import csv,sys,math,itertools,random,collections,statistics as st,json
def cross(b,t):
    if min(len(b),len(t))<2: raise ValueError('need >=2 wordings per family')
    x=st.mean(abs(i-j)for i in b for j in t)
    def within(v): return st.mean(abs(i-j)for i,j in itertools.combinations(v,2))
    w=(within(b)+within(t))/2
    return x,w,x-w
def analyze(path):
    g=collections.defaultdict(dict)
    with path.open() as fp:
        for r in csv.DictReader(fp):
            key=tuple(r[k] for k in ('scene','history','target','arm'))+(r.get('seed','0'),)
            lab=r['family'],r['template']
            if lab in g[key] or lab[0] not in ('B','T') or r['success'] not in ('0','1'):
                raise ValueError('duplicate, missing or invalid response')
            g[key][lab]=int(r['success'])
    arms=sorted({k[3] for k in g})
    detail=[];acc=collections.defaultdict(list)
    for (scene,h,goal,a,seed),q in sorted(g.items()):
        for arm in arms:
            if (scene,h,goal,arm,seed) not in g or g[scene,h,goal,arm,seed].keys()!=q.keys():
                raise ValueError('unpaired data')
        b,t=([y for (family,_),y in q.items() if family==v] for v in ('B','T'))
        x,w,d=cross(b,t)
        detail.append(dict(scene=scene,history=h,target=goal,arm=a,seed=seed,cross=x,within=w,D=d,
           B=st.mean(b),T=st.mean(t),success=(st.mean(b)+st.mean(t))/2))
        acc[scene,a].append(d)
    scenes=sorted(set(s for s,_ in acc))
    summary={a:st.mean(st.mean(acc[s,a])for s in scenes)for a in arms}
    if {'short','long'}<=set(arms):
        by=[st.mean(acc[s,'short'])-st.mean(acc[s,'long']) for s in scenes]
        rng=random.Random(20261218)
        reps=sorted(st.mean(rng.choices(by,k=len(by))) for _ in range(20000))
        summary.update(short_minus_long=st.mean(by),descriptive_interval=[reps[500],reps[19499]])
    dest=path.with_name(path.stem+'_paired.csv')
    with dest.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=detail[0]);w.writeheader();w.writerows(detail)
    path.with_name(path.stem+'_paired.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(path.name,summary)
if __name__=='__main__':
    assert cross([1,1],[0,0])==(1,0,1) and cross([1,1],[1,1])==(0,0,0)
    for f in sys.argv[1:] or sorted((Path(__file__).parent/'reference').glob('*_scores.csv')):analyze(Path(f))
