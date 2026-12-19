"""Score a precommitted observation tree on the full Cartesian product. CPU only."""
from commit import *
import csv
from reader import L,menu
DATA=json.loads(Path('results/policies.json').read_text())
COUNT=json.loads(Path('tables/dev_counts.json').read_text())
LABEL={r['text']:r for r in json.loads(Path('tables/key.json').read_text())}
TRUE=[LABEL[t]['rule']for t in L]
def canon(r):return tuple(sorted(r[:2])+list(r[2:]))
IX=np.array([list(map(canon,menu())).index(canon(r))for r in TRUE])
assert list(np.bincount(IX))==[2]*24
SENSE=np.load('phys/sensors.npy')>0
E=np.load('phys/endpoints.npy')
assert E.shape==(256,8,6,3)
SS=np.arange(64,256)[:,None,None,None];mm=np.arange(8)[None,None,None,:];TT=np.arange(4)[None,None,:,None]
SIGS=np.array([vec(i)for i in range(8)])
DIST={e:np.array([mixture(w,old,e)for w,old in MEM[64:]])[:,None,None,:]for e in ['queue','iid','mirror','drift']}
def order(rules):return np.array([[roles(w,r)for r in rules]for w,s in MEM[64:]])
def worlds(abc):
    a=abc[:,:,None,:,None]
    Y=np.arange(64,256)[:,None,None,None,None]
    return np.sum(SENSE[Y,np.arange(8)[None,None,None,None,:],a]*(1<<np.arange(3)[None,None,None,:,None]),axis=3)
def assign(abc,pos):
    return np.take_along_axis(abc[:,:,None,None,:],pos[...,None],axis=4)[...,0]
def ground():
    a=order(TRUE)
    now=worlds(a)
    cup=assign(a,np.array([[target(t,vec(k))for k in range(8)]for t in range(4)])[TT,now])
    correct=2*cup+SENSE[SS,mm,cup]
    return cup,correct
GOAL,IDEAL=ground()
def rules(m,k):
    if k=='oracle':return TRUE
    z=json.loads(Path('results/'+m+'/decoded.json').read_text())
    return [r[k]for r in z]
def tree(wires):
    # Compile all possible readings into a nested tree. Only the selected bit
    # is examined at each step, including when the assumed support is wrong.
    def walk(candidates,p):
        words=[wires[i]for i in candidates]
        if len(words[0])==p+1:
            assert len(set(words))==1
            return words[0]
        k=int(words[0][1+p]);assert all(int(w[1+p])==k for w in words)
        return (k,*(walk([i for i in candidates if vec(i)[k]==b],p+1)for b in (0,1)))
    return walk(list(range(8)),0)
def ask(tree0,read):
    while type(tree0)!=str:
        j=tree0[0];tree0=tree0[1+int(read(j))]
    return tree0
@lru_cache(None)
def lut(m,env,name):
    rec=DATA[m][env]['book']
    acts=[];nc=[];first=[];path=[]
    for key0 in rec:
        T=[];C=[];F=[];R=[]
        for ts in rec[key0]:
            plan=tree(ts[name])
            # Vectorized table is a cache of evaluating this causal tree for every possible sensor output.
            ws=[ask(plan,lambda j:vec(i)[j])for i in range(8)]
            assert ws==ts[name]
            T.append([int(x[0])for x in ws]);C.append([len(x)-1 for x in ws]);F.append([int(x[1])if len(x)>1 else 3 for x in ws])
            R.append([sum((int(c)+1)*4**k for k,c in enumerate(x[1:]))for x in ws])
        acts.append(T);nc.append(C);first.append(F);path.append(R)
    return tuple(map(np.array,(acts,nc,first,path)))
@lru_cache(None)
def setup(m,env,reader):
    rec=DATA[m][env]['book'];ids={k:i for i,k in enumerate(rec)}
    abc=order(rules(m,reader));now=worlds(abc)
    mapping=np.array([[ids[pack(conditions(w,old,row,env,COUNT))]for row in a]for (w,old),a in zip(MEM[64:],abc)])[:,:,None,None]
    return abc,now,mapping
def calc(m,env,reader,name,save=False):
    problem='queue'if env=='drift'else env
    abc,now,tags=setup(m,problem,reader)
    raw,n,j,path=[arr[tags,TT,now]for arr in lut(m,problem,name)]
    act=2*assign(abc,raw//2)+raw%2
    y=E[SS,mm,act,GOAL]
    wt=DIST[env]
    def group(x):return (x*wt).sum(axis=-1)
    if save:return y,n,j,path,act,abc
    return group(y),group(n),group(n>0),group(act==IDEAL),[(wt*(j==i)).sum()/GOAL[:,:,:,0].size for i in range(4)]
def byrule(v):
    return np.stack([v[:,IX==r].mean((1,2))for r in range(24)],axis=1)
def bootstrap():
    rng=np.random.default_rng(1929610)
    return [rng.multinomial(k,np.ones(k)/k,10000)/k for k in (192,24)]
H,U=bootstrap()
def interval(x):
    return [round(float(z),5) for z in np.percentile(x,[2.5,97.5])]
def boot(a):
    x=byrule(a)
    return np.stack([H@x.mean(1),U@x.mean(0),((H@x)*U).sum(1)])
def comp(ours,b):
    y,n,r,c,_=ours;v,k,p,t,_=b
    diff=y-v
    a,b0=boot(n),boot(k)
    ratio=np.divide(a,b0,out=np.ones_like(b0),where=b0>0)
    return dict(gain_pp=100*diff.mean(),save=100*(1-n.mean()/k.mean())if k.mean()>0 else None,
      scene_rule_both=[dict(success_pp=interval(d),save=interval((1-q)*100),double_minus_base=interval(2*aa-bb))for d,q,aa,bb in zip(boot(diff)*100,ratio,a,b0)],
      pass_mean=bool(k.mean()>0 and 2*n.mean()<=k.mean()+1e-12 and diff.mean()>=-1e-12))
def summarize(z):
    y,n,r,c,f=z
    return dict(success=y.mean(),reads=n.mean(),revisit=r.mean(),action=c.mean(),first=f,
                per_task=[[a.mean()for a in row]for row in zip(*[v.transpose(2,0,1)for v in [y,n,r,c]])])
def main():
    branch={}
    rows=[]
    methods=BASE+USER
    for m in ['gemma','qwen']:
        lang={}
        for r in ['oracle','inverse','field','count','hard']:
            q=rules(m,r);lang[r]=sum(canon(x)==canon(u)for x,u in zip(q,TRUE))
        for env in ['queue','iid','mirror','drift']:
            result={};tests={}
            base=calc(m,env,'inverse','ours')
            for r in ['inverse','field','hard','count','oracle']:
                for nm in (methods if r=='inverse' else ['ours','full','map','prompt']):
                    z=calc(m,env,r,nm)
                    item=summarize(z)
                    result[r+'_'+nm]=item
                    rows.append([m,env,r,nm,*[item[c]for c in ['success','reads','revisit','action']],*item['first']])
                    if r=='inverse' and nm in ['full','relevant','short','static','risk','prompt','shield','variance','exact','rem','first','cut','entropy','raw','table','blend','shapley','voi']:
                        tests[nm]=comp(base,z)
            if env!='drift':
                for nm in ['ours','shield','risk','exact','full','short','relevant','static','variance','rem']:
                    assert np.array_equal(calc(m,env,'inverse',nm,True)[4][np.broadcast_to(DIST[env]>0,GOAL.shape)],calc(m,env,'inverse','full',True)[4][np.broadcast_to(DIST[env]>0,GOAL.shape)])
            k=m+'_'+env
            branch[k]=dict(lang=lang,results=result,compare=tests)
            print(k,'success / reads / P(any)',{nm:tuple(round(result['inverse_'+nm][f],4)for f in ['success','reads','revisit'])for nm in ['map','full','short','risk','prompt','uncal','shield','exact','ours']})
            print('prompt',tests['prompt']['save'],tests['prompt']['scene_rule_both'][-1])
    file=Path('results/score.json')
    from check_platform import compare
    if '--verify' in sys.argv:
        assert compare(json.loads(file.read_text()),branch)<1e-10
    else:
        file.write_text(json.dumps(branch,indent=1))
        with open('results/score.csv','w')as f:
            w=csv.writer(f);w.writerow('model environment language policy success reads any_read correct_action first_A first_B first_C stop'.split());w.writerows(rows)
    print('results',sha(file))
if __name__=='__main__':main()
