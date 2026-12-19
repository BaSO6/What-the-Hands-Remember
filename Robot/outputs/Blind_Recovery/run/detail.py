from evaluate import *
def cost(m):
    ans={}
    for p in sorted((Path('results')/m).glob('*.jsonl')):
        rows=list(map(json.loads,p.read_text().splitlines()))
        ans[p.stem]=dict(n=len(rows),tokens=sum(x['ntok'] for x in rows),compute_seconds=round(sum(x['sec_per_item']for x in rows),2))
    return ans
def cross(info,y,pairs):
    h=info['scene'];r=info['rule']
    v=np.array([y[k]-y[l]for k,l in pairs])
    rng=np.random.default_rng(4049)
    out=[]
    for _ in range(100):
        def sample(x):
            m=int(x.max())+1
            return rng.multinomial(m,np.ones(m)/m,100)[:,x]
        w=sample(h)*sample(r)
        out.append((w@v.T)/w.sum(1,keepdims=True))
    ci=np.percentile(np.concatenate(out),[2.5,97.5],axis=0)
    return {a+'-'+b:np.round(100*c,3).tolist()for (a,b),c in zip(pairs,ci.T)}
def detail():
    summary=json.loads(Path('results/summary.json').read_text())
    endpoints,raw=prep()
    res={'cost':{m:cost(m)for m in ('gemma','qwen')}}
    for panel in ['main','new']:
        for m in ['gemma','qwen']:
            key=panel+'_'+m
            I,a,y,rr=extract(panel,m,endpoints,raw)
            best=summary[key]['best_prompt']
            pairs=[('inverse12',best),('inverse12','parse12'),('inverse12','verify12'),('response_parse12','rank_parse12'),
             ('response_inverse12','rank_inverse12'),('response_perfect','rank_perfect'),('response_inverse12','response_parse12')]
            cy=cross(I,y,pairs)
            def coverage(k):
                return dict(all_correct=int(sum(np.all(y[k][I['scene']==j])for j in range(192))),rule_styles_3=int(sum(np.all(rr[k][rr['rule']==j])for j in range(max(rr['rule'])+1))))
            q={'cross':cy,'coverage':{b:coverage(b)for b in ['parse12','verify12','inverse12']}}
            for b in ['parse12','verify12','inverse12']:
                z=(a[b]==I['correct'])
                q[b]={'unreachable':int((I['reachable']==0).sum()),
                      'bad_action_reachable':int(((I['reachable']==1)&(~z)).sum()),'correct_but_missed':int((z&(y[b]==0)).sum())}
            if panel=='main':
                q['different_targets']=int(sum(len(set(I['target'][I['scene']==j]))>=2 for j in range(192)))
                q['same_world_best_fixed']=int(sum(max(sum(endpoints[j,d,t] for t in I['target'][I['scene']==j]) for d in range(6))for j in range(192)))
                q['out8']=int(sum(1-v for v in rr['in8']))
            res[key]=q
    return res
if __name__=='__main__':
    out=detail();p=Path('results/detail.json')
    if '--verify'in sys.argv:
        assert json.loads(p.read_text())==out
    else:p.write_text(json.dumps(out,indent=2))
    print('crossed bootstrap & costs checked')
