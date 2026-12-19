from run_online import *
from bank import scores
PATH=Path('matched')
def selected(m):
    rng=np.random.default_rng(421076)
    data=np.load(R/'results'/(m+'.npz'))['data']
    for j in range(96):
        idx=set(32*np.arange(8)+rng.integers(0,32,8))
        ix,ts,qs,ks,ds,prob=experiment(j)
        B=Belief()
        for l in range(256):
            i=ix[l];t=int(ts[l])
            order,bits=decode(mem[2*i:2*i+2]);abc=perm(order,T[m]['fit'][qs[l]])
            old=sum(int(x)<<n for n,x in enumerate(bits))
            q=B.predict()[BITS^old]
            if l in idx:yield j,l,abc,t,q
            path=data[j,0,l,3:]
            dest,tr,w=execute(path,abc,t,lambda v:tuple(int(x)for x in a[i,ks[l],v,ds[l]]if x!=9))
            assert dest==data[j,0,l,0]
            B.observe(old,w)
def message(abc,t,q,flip):
    world=list(ROOT)[::1-2*flip];order=list(range(5))[::1-2*flip]
    table=[]
    for i in world:
        vals=[''.join('LMR'[n+1]for n in obs(i,v))if v>=3 else 'LR'[obs(i,v)[0]]for v in order]
        act=action(i,abc,t)
        table.append(' '.join([f'{q[i%8]/2:.8f}',*vals,'->',str(1+act//2)+'LR'[act%2]]))
    q2=q.tolist()*2
    stats=[]
    for tag,v in enumerate(order):
        stop=acc=gini=0.
        for g in split(ROOT,v).values():
            z=Counter()
            for i in g:z[action(i,abc,t)]+=q2[i]/2
            total=sum(z.values())
            stop+=total*(len(z)==1);acc+=max(z.values());gini+=total-sum(a*a for a in z.values())/total
        stats.append(f'{"ABCDE"[tag]} {stop:.6f} {acc:.6f} {gini:.6f}')
    return 'Choose a robot camera to minimize the expected TOTAL number of RGB frames. The correct cup and direction must be certain. Each row below gives a predicted probability, readings that the five cameras would give, and the required action. Use the probabilities. Every frame costs one, and you can choose the next camera after seeing the first. Rows with the same reading stay indistinguishable. You may stop once all remaining actions agree. Seek a high probability of finishing after one view, and ensure any unresolved group is cheap to resolve.\nprob A B C D E -> action\n'+'\n'.join(table)+'\nCamera, probability of finishing now (higher better), immediate accuracy (higher better), residual Gini disagreement (lower better)\n'+'\n'.join(stats)+'\nPick the first camera. Output only A B C D or E.'
def texts(m):return [message(abc,t,q,flip) for _,_,abc,t,q in selected(m)for flip in range(2)]
if __name__=='__main__':
    for m in T:
        t=texts(m);p=PATH/(m+'.json');assert len(t)==1536
        if '--verify'in sys.argv:assert json.loads(p.read_text())==t
        else:p.write_text(json.dumps(t))
        print(m,sha(p),len(set(t)))
