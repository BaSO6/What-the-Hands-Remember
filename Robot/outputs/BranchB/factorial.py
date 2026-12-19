"""Downstream replay. Higher success is better. Bootstrap samples groups, not individual sentences."""
from score import *
def z(v):
    return (v-v.mean(-1,keepdims=True))/np.maximum(v.std(-1,keepdims=True),1e-8)
def mcr(X):
    x=np.asarray(X,np.float64)
    x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
    def rate(a):
        a=a.reshape(-1,144)
        return np.linalg.slogdet(np.eye(144)+(144/(len(a)*.5**2))*a.T@a)[1]/2
    return float(rate(x)-np.mean([rate(x[:,i])for i in range(3)]))
def geom(s):
    a=[]
    for g in range(N):
        for im in load(g,s)[0]:
            a.append([np.asarray(im.crop((192*k,0,192*(k+1),108)).resize((8,6),Image.Resampling.BOX)).reshape(-1) for k in range(3)])
    b=np.array(a)
    sizes=[v['bytes'] for v in read(M/'stats.json')[s]]
    assert max(sizes)<=128*1024
    return dict(delta=mcr(b),shifted=mcr(b.copy()),effective=float(np.mean(sizes)),max_bytes=max(sizes),allocated=131072)
def diff(y,b,num=1):
    out=stat(y-b,num=num)
    return dict(**out,saves=int((y>b).sum()),harms=int((y<b).sum()))
def factorial(m):
    choices={};costs={};matrix={};y={};ctrl={}
    detail={}
    def add(key,s,b,score,shift=0):
        actual,slot,_=eval_choice(score,shift)
        y[key]=actual
        r=metric(score,shift)
        r.update(calls=int(sum(u['calls'] for u in b)),tokens=int(sum(u['tokens']for u in b)),mem=s)
        r['both']=float(actual.reshape(N,4,2).min(-1).mean())
        r['flip']=float((np.diff(actual.reshape(N,4,2),axis=2)!=0).mean())
        r['ci']=stat(actual)['ci']
        choices[key]=r
        matrix[key]=slot.tolist()
        assert r['calls']<=8*8*N+8*N
    for s in ['U','L','W']:
        d,dc=read_scores(m,'p2',s)
        f,fc=read_scores(m,'p2',s,'F')
        v,vc=read_scores(m,'p2',s,'I')
        d0,d0c=read_scores(m,'p2',s,'D',True)
        v0,v0c=read_scores(m,'p2',s,'I',True)
        detail[s]=[dc,fc,vc,d0c,v0c]
        add(s+'-direct',s,[dc],d)
        add(s+'-prompt2',s,[fc],f)
        add(s+'-ensemble',s,[dc,fc],z(d)+z(f))
        if s=='L':continue
        for i,a in product(range(2),repeat=2):
            key=f'{s}{i}{a}'
            b=[dc]+[vc]*i+[d0c]*a+[v0c]*(a*i)
            u=z(d-a*.5*d0)+i*z(v-a*.5*v0)
            add(key,s,b,u)
            if i==a==1:
                add(s+'-wrongA',s,b,z(d-.5*np.roll(d0,1,-1))+z(v-.5*np.roll(v0,1,-1)))
                add(s+'-wrongLink',s,b,u,1)
    ref='W11';full=y[ref]
    controls=[s+'-'+t for s in ['U','L','W']for t in ['direct','prompt2','ensemble']]
    tests={k:diff(full,y[k],2*len(controls))for k in controls}
    baseline=max(controls,key=lambda k:y[k].sum())
    simple=max([k for k in controls if k[0]!='W'],key=lambda k:y[k].sum())
    equal=max([k for k in controls if k.endswith('ensemble')],key=lambda k:y[k].sum())
    abl={l:diff(full,y[k])for l,k in [('W','U11'),('I','W01'),('A','W10'),('wrongA','W-wrongA'),('wrongLink','W-wrongLink')]}
    labels='WIA'
    def x(bits):return y[('W' if bits[0]else'U')+str(bits[1])+str(bits[2])]
    shap={};total=0
    for j,l in enumerate(labels):
        phi=0
        for bits in product([0,1],repeat=3):
            if bits[j]:continue
            b=list(bits);b[j]=1
            phi=phi+(x(b)-x(bits))/(6 if sum(bits)==1 else 3)
        total=total+phi
        shap[l]=stat(phi)
    assert np.allclose(total,full-y['U00'])
    effects={}
    for n in (1,2,3):
        for subset in combinations(range(3),n):
            val=0
            for bits in product([0,1],repeat=3):
                val=val+x(bits)*np.prod([2*bits[j]-1 for j in subset])/(2**(3-n))
            effects[''.join(labels[j]for j in subset)]=stat(val)
    result=dict(best=baseline,simple=simple,equalcalls=equal,
         meets_point_and_ci=all(v['avg']>=.05 and v['ci'][0]>0 for v in tests.values()),
         meets_adjusted=all(v['avg']>=.05 and v['lower']>0 for v in tests.values()),
         lower_at_least_five=all(v['ci'][0]>=.05 for v in tests.values()),
         methods=choices,tests=tests,ablation=abl,shapley=shap,effects=effects,components=detail)
    print(m,'best',baseline,'full',choices[ref]['success_count'],'best count',choices[baseline]['success_count'],tests[baseline], 'gates',result['meets_point_and_ci'])
    print('ablation',[(k,round(v['avg']*100,3),v['saves'],v['harms'])for k,v in abl.items()])
    return result,matrix
def p2():
    check(R/'p1.lock');check(R/'analysis.lock');check_actions()
    res={'geometry':{s:geom(s) for s in ['W','U','L']}};details={}
    for m in models:res[m],details[m]=factorial(m)
    p=R/'decisions.json'
    if p.exists():assert read(p)==details
    else:p.write_text(json.dumps(details))
    res['exploratory']=not (all(read(R/'p0.json')[m]['passed'] and read(R/'p1.json')[m]['both_regimes_pass'] for m in models))
    res['both_meet']=all(res[m]['meets_point_and_ci'] for m in models)
    save('p2',res,[p,R/'p1.lock',R/'analysis.lock']+[file(m,'p2')for m in models])
if __name__=='__main__':p2()
