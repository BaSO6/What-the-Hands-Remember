from policies import *
from reader import read
from collections import Counter
import sys,time
USER=['ours','rem','primitive','cut','shapley','voi','first','fixed','entropy','exact']
BASE=['map','full','relevant','short','static','risk','variance','raw','table','blend','uncal','prompt','shield']
ENVS=['queue','iid','mirror']
def pack(z):return ','.join(f'{i}.{n}'for i,n in z)
def unpack(s):return tuple(tuple(map(int,x.split('.')))for x in s.split(','))
def roots(counts,env):
    return sorted(set(conditions([[0,1,2]],vec(k),perm,env,counts)for perm in permutations(range(3))for k in range(8)))
def development(pred,counts,env):
    dev=Counter()
    for w,old in MEM[:64]:
        for p in pred:
            abc=roles(w,p['inverse'])
            z=conditions(w,old,abc,env,counts)
            for t in range(4):dev[z,t]+=1
    return dev
def key(s):return ''.join(map(str,s))
def node(policy,z,t,get,cfg):
    moves=[]
    for i in range(8):
        # Prepare a full contingency policy for any possible sequence of readings.
        seen=[]
        def ask(j):
            assert j not in seen
            seen.append(j)
            return vec(i)[j]
        a,trace=execute(policy,z,t,get,cfg,ask)
        assert 0<=a<6 and trace==tuple(seen)
        moves.append(str(a)+key(trace))
    # Causal audit: if two worlds give identical acquired bits then the entire
    # path must be identical, even for unsupported observation strings.
    for i,u in enumerate(moves):
        for j,v in enumerate(moves):
            if all(vec(i)[int(d)]==vec(j)[int(d)]for d in u[1:]):assert u==v
    return moves
def freeze(m):
    counts=json.loads(Path('tables/dev_counts.json').read_text())
    r=read(m);base=Path('results')/m
    assert r==json.loads((base/'decoded.json').read_text())
    get=scorer(m)
    out={}
    for e in ENVS:
        params=calibrate_prompt(get,development(r,counts,e))
        cfg={v['style']:v for v in params}
        cfg['prompt']=min(params,key=lambda r:r['dev_cost'])
        print(m,e,[(k,round(v['dev_cost'],4),round(v['threshold'],3))for k,v in cfg.items()])
        book={}
        for z in roots(counts,e):
            book[pack(z)]=[{p:node(p,z,t,get,cfg)for p in USER+BASE}for t in range(4)]
        out[e]=dict(prompt=cfg,book=book)
    return out
def commit(check=False):
    p=Path('results/policies.json');lock=Path('results/frozen.json')
    data=json.dumps({m:freeze(m)for m in ['gemma','qwen']},sort_keys=True,separators=(',',':'))
    if check:
        assert data==p.read_text()
        for k,v in json.loads(lock.read_text())['files'].items():assert sha(Path(k))==v,k
    else:
        with p.open('x')as o:o.write(data)
        files=[p,Path('results/history.bin'),Path('phys/bank.lock'),Path('PROTOCOL.md')]+[p0 for g in ['run/*.py','tables/*.json','results/*/*.json*'] for p0 in Path('.').glob(g)if p0.name!='key.json']
        with lock.open('x')as f:json.dump(dict(t=time.time(),files={str(k):sha(k)for k in files}),f,indent=2)
    print('decision lock',sha(lock))
if __name__=='__main__':commit('--verify'in sys.argv)
