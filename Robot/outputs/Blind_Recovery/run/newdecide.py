from decide import *
from newrules import *
def neweach(m):
    root=Path('results')/m
    def load(f):return bank(root/('new_'+f+'.jsonl'))
    S=tab('selection')[m]['order'];s=S[0]
    cases,pr,ps,checks=map(load,['cases','w','parse','check'])
    ll={(r['q'],r['c']):r['score']for r in map(json.loads,(root/'new_ll.jsonl').read_text().splitlines())}
    mem=getmem();N,L=plan();menu=N['menu'];K=actions(menu)
    all_rules={};analysis={};free={}
    for ix,t in L.items():
        zz=[]
        for k in range(3):
            z=[]
            for j in range(4):
                q,perm=field(t,j,k)
                z.append(norm(scores(ps[q]))[np.argsort(perm)])
            zz.append(z)
        z=np.mean(zz,axis=0)
        ext=[0,2,3,5,6,8]
        free[ix]=[ext[first(x)]for x in z]
        def scr(r):
            x,y,u,v=[ext.index(b)for b in r]
            return max(z[0,x]+z[1,y],z[0,y]+z[1,x])+z[2,u]+z[3,v]
        u=[ll[t,i]for i in range(12)]
        fw=[]
        for i in range(12):
            no,yes0=scores(checks[yes(i,t)])
            fw.append(yes0-no)
        tests=dict(parse12=list(map(scr,menu)),inverse12=u,verify12=fw)
        for key in ['witness','random']:
            ids=N[key]
            g=norm([scores(pr[direct(W[i],t,s)])for i in ids])
            tests[key]=g[np.arange(len(ids)),K[:,ids]].mean(1).tolist()
        all_rules[ix]={k:first(v)for k,v in tests.items()}
        analysis[ix]=tests
    out=[]
    for h,ix in N['episodes']:
        t=L[ix];wi,sig=mem['full'][h];v=permute_votes(t,S,cases,W[wi])
        rules=all_rules[ix];a={k:act(K[r,wi],sig)for k,r in rules.items()}
        a['free12']=act(answer(W[wi],free[ix]),sig)
        for n in [1,6,12]:a['direct'+str(n)]=act(first(v[:n].mean(0)),sig)
        for key,seq in mem.items():
            i,ss=seq[h]
            for b in ['parse12','inverse12','verify12']:
                a[key+'_'+b]=act(K[rules[b],i],ss)
            a[key+'_free12']=act(answer(W[i],free[ix]),ss)
        out.append(dict(scene=h,id=ix,actions=a))
    return dict(rows=out,rules=all_rules,signals=analysis,unconstrained=free)
if __name__=='__main__':
    import sys
    save({m:neweach(m)for m in ('gemma','qwen')},'new_decisions',inputs()+[Path('novel_protocol.md')],'--verify'in sys.argv)
