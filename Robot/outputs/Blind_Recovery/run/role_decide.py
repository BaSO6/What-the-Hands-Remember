from roles import *
from confirm_decide import loadmem
import time,sys
def rule(assignment):
    return [EXT[i]for label in range(3)for i,b in enumerate(assignment)if b==label]
def calc(m):
    Q=ROOT/m
    v,b,d=[bank(Q/(k+'.jsonl'))for k in ['verify','field','roles']]
    M=menu();G=np.array([roles(r)for r in M])
    H=np.array(sorted(set(permutations([0,0,1,2,3,3]))))
    assert len(H)==180 and len(set(map(tuple,G)))==24
    def one(t):
        z=np.array([scores(v[query(r,t)])for r in M])
        z=z[:,1]-z[:,0]
        p=[]
        for j in range(4):
            s=[]
            for k in range(6):
                q,perm=field(t,j,k)
                s.append(norm(scores(b[q]))[np.argsort(perm)])
            p.append(np.mean(s,axis=0))
        def scr(r):
            x,y,u,w=[EXT.index(i) for i in r]
            return max(p[0][x]+p[1][y],p[0][y]+p[1][x])+p[2][u]+p[3][w]
        h=[]
        for c in EXT:
            vv=[]
            for k in range(4):
                q,perm=query_role(t,c,k)
                vv.append(norm(scores(d[q]))[np.argsort(perm)])
            h.append(np.mean(vv,axis=0))
        A0=np.stack(h)
        def best(C):return int(A0[np.arange(6),C].sum(1).argmax())
        simple=[EXT[i]for i in np.argsort(-A0[:,0],kind='stable')[:2]]+[EXT[int(A0[:,k].argmax())]for k in (1,2)]
        hamming=int((G!=A0.argmax(1)).sum(1).argmin())
        return dict(verify=M[int(z.argmax())],parse=M[int(np.argmax(list(map(scr,M))))],
                    direct=simple,count=rule(H[best(H)]),inverse=M[best(G)],hard=M[hamming])
    choices={x['id']:one(x['text'])for x in tab('role_questions')}
    keys=sorted(choices);out={}
    for dec in choices[keys[0]]:
        k=actions([choices[i][dec]for i in keys])
        for name,(idx,sign)in loadmem().items():
            cup=k[:,idx]
            act=2*cup+((sign[None,:]>>cup)&1)
            out[name+'_'+dec]=act.astype('uint8').tobytes().hex()
    return dict(rules=choices,ids=keys,actions=out)
if __name__=='__main__':
    p=ROOT/'actions.json';lock=ROOT/'actions.lock'
    s=json.dumps({m:calc(m)for m in ('gemma','qwen')},sort_keys=True,separators=(',',':')).encode()
    if '--verify'in sys.argv:
        assert p.read_bytes()==s
        for k,h in json.loads(lock.read_text())['hashes'].items():assert sha(Path(k))==h
    else:
        with p.open('xb')as f:f.write(s)
        files=[p,*ROOT.glob('*/*.jsonl'),Path('run/roles.py'),Path('run/role_decide.py'),Path('role_protocol.md'),Path('tables/role_questions.json'),Path('tables/task24.json'),Path('results/confirm/writer.lock')]
        with lock.open('x')as f:json.dump(dict(t=time.time(),hashes={str(p):sha(p)for p in files}),f,indent=2)
    print(sha(p))
