"""No access to the public physical data, annotation key or physical outcome files."""
from signal_model import *
from seal import stream
import time
AA=np.array(A)
def getmem():
    full=stream(Path('results/test.bin'))
    assert sha(Path('results/test.bin'))==json.loads(Path('results/test.lock').read_text())['sealed']
    mem={'full':[(W.index(w),s)for w,s in full]}
    for name,P in tab('compression')['prototypes'].items():
        file=Path(f'results/{name}.bin')
        assert sha(file)==json.loads(Path('results/compact.lock').read_text())['records'][name]
        mem[name]=[(P[b>>3],[(b>>j)&1 for j in range(3)])for b in file.read_bytes()]
    return mem
def first(z):return int(np.argmax(z))
def act(j,sg):return int(2*j+sg[j])
def choose(s,z,ans=AA):
    return first(np.bincount(ans[:,s],weights=soft(z),minlength=3))
def permute_votes(t,ss,cases,w):
    result=[]
    for s in ss[:2]:
        for labels in permutations(AB):
            z=scores(cases[direct(w,t,s,''.join(labels))])
            result.append([z[AB.index(l)]for l in labels])
    return norm(result)
def each(m):
    root=Path('results')/m
    def load(f):return bank(root/(f+'.jsonl'))
    S=tab('selection')[m]['order'];s=S[0];ps=parsers(m)
    cases,pr,devpr,checks=map(load,['cases','probes','dev_direct','check'])
    ll={(r['q'],r['c']):r['score']for r in map(json.loads,(root/'likelihood.jsonl').read_text().splitlines())}
    X=norm([[scores(devpr[direct(w,r['text'],s)])for w in D['probes']]for r in dev()])
    # A separate ablation synthesizes the calibration for time-exclusion -> gap-selection by additive composition.
    excluded=[j for j,(a,k,b,l)in enumerate(R)if (a,b)==(0,2)]
    keep=[i for i in range(33)if i not in excluded]
    X2=X.copy()
    for j in excluded:
        a,k,b,l=R[j];f=fields(R[j])
        X2[j]=sum(X[[i for i in keep if fields(R[i])[d]==f[d]]].mean(0) for d in [0,1])-X[keep].mean(0)
    mem=getmem()
    T={r['id']:r['text']for r in tab('questions')}
    all_rules={};analysis={};ranks={}
    for idx,t in T.items():
        e=parse_evidence(ps,t,2);e6=parse_evidence(ps,t,6);short=shortlist(ps,t)
        u=np.full(33,-np.inf);fw=u.copy()
        for j in short:
            u[j]=ll[t,j]
            no,yes=scores(checks[forward(j,t)])
            fw[j]=yes-no
        tests=dict(parse2=parse_evidence(ps,t,1),parse4=e,parse12=e6,verify12=fw,inverse12=u)
        for key,ids in [('w8',D['probe_ids']),('w12',D['designs']['12']['probe_ids']),('random8',tab('random8'))]:
            z=norm([scores(pr[direct(W[i],t,s)])for i in ids])
            tests[key]=z[np.arange(len(ids)),AA[:,ids]].mean(1)
            if key=='w8':
                for f,ref in [('anchor',X),('omitted',X2)]:
                    tests[f]=-np.mean((ref-z)**2,axis=(1,2))
                tests['mixed12']=norm(e)+.5*norm(tests[key])+.5*norm(tests['anchor'])
                tests['randommix12']=None
        tests['randommix12']=norm(e)+norm(tests['random8'])
        tests['wmix12']=norm(e)+norm(tests['w8'])
        all_rules[idx]={k:first(v)for k,v in tests.items()}
        analysis[idx]=dict(short=short,inverse=[float(u[i])for i in short],verify=[float(fw[i])for i in short],
                      truecode=tests['w8'].tolist(),anchor=tests['anchor'].tolist(),parse12=e6.tolist())
        ranks[idx]=u,e6
    out=[]
    for h,idx in tab('episodes'):
        t=T[idx];wi,sig=mem['full'][h];v=permute_votes(t,S,cases,W[wi])
        rules=all_rules[idx];a={k:act(AA[r,wi],sig)for k,r in rules.items()}
        for n in [1,6,12]:a['direct'+str(n)]=act(first(v[:n].mean(0)),sig)
        for key,seq in mem.items():
            i,ss=seq[h]
            for b in ['parse12','inverse12','verify12','mixed12','parse2','parse4']:
                a[key+'_'+b]=act(AA[rules[b],i],ss)
            for b,z in zip(['inverseMass','parseMass'],ranks[idx]):
                a[key+'_'+b]=act(choose(i,z),ss)
        for b in ['inverse12','parse12']:
            j=AA[rules[b],wi]
            a['noSign_'+b]=act(j,[0]*3)
            a['noTime_'+b]=act(AA[rules[b],wi%36],sig)
        out.append(dict(scene=h,id=idx,actions=a))
    return dict(rows=out,rules=all_rules,signals=analysis)
def decide():
    return {m:each(m)for m in ('gemma','qwen')}
def save(data,name,sources,verify=False):
    f=Path('results/'+name+'.json')
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    lock=f.with_suffix('.lock')
    if verify:
        assert text==f.read_text() and sha(f)==json.loads(lock.read_text())['hash']
        print('verified decisions',name,sha(f));return
    with f.open('x')as o:o.write(text)
    with lock.open('x')as o:json.dump(dict(t=time.time(),hash=sha(f),inputs={str(p):sha(p)for p in sorted(set(sources))}),o,indent=2)
    print(name,sha(f))
def inputs():
    return [p for pattern in ['run/*.py','results/*/*.jsonl','tables/*.json','results/*.bin','protocol.md']for p in Path('.').glob(pattern) if 'held_language'not in str(p)]
if __name__=='__main__':
    import sys
    save(decide(),'decisions',inputs(),'--verify'in sys.argv)
