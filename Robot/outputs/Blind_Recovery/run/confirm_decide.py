from confirm_task import *
from seal import sha
import time,sys
root=Path('results/confirm')
def loadmem():
    code=json.loads((root/'code.json').read_text())
    mem={}
    for k,v in code.items():
        x=np.array(list((root/(k+'.bin')).read_bytes()))
        mem[k]=np.array(v['prototypes'])[x>>3],x&7
    x=np.frombuffer((root/'full.bin').read_bytes(),dtype='>u2').astype(int)
    mem['full']=(x>>3,x&7)
    for k in mem:assert len(mem[k][0])==384
    return mem
def center(z,M):
    r=z-M.mean(0);D0=M-M.mean(0)
    return (D0@r)/(np.maximum(np.linalg.norm(D0,axis=1),.00001)*max(np.linalg.norm(r),.00001))
def infer(m):
    Q=root/m
    M,L=info24();f=bank(Q/'check.jsonl');c=bank(Q/'cal.jsonl');b=bank(Q/'parse.jsonl')
    l={(a['q'],a['c']):a['score']for a in map(json.loads,(Q/'ll.jsonl').read_text().splitlines())}
    def raw(d,t):
        y=np.array([scores(d[query(r,t)])for r in M])
        return y[:,1]-y[:,0]
    C=np.stack([raw(c,reference(r))for r in M])
    out={}
    for ix,t in L.items():
        z=raw(f,t)
        p=[]
        for j in range(4):
            s=[]
            for k in range(6):
                q,perm=field(t,j,k)
                s.append(norm(scores(b[q]))[np.argsort(perm)])
            p.append(np.mean(s,axis=0))
        def scr(r):
            x,y,u,v=[[0,2,3,5,6,8].index(i) for i in r]
            return max(p[0][x]+p[1][y],p[0][y]+p[1][x])+p[2][u]+p[3][v]
        sig=dict(verify=z,profile=center(z,C),likelihood=[l[t,i]for i in range(24)],parse=[scr(r)for r in M])
        out[ix]={k:int(np.argmax(s))for k,s in sig.items()}
    return out
def seen(m):
    return {int(i):{k:r[k+'12']for k in ('verify','parse')}for i,r in json.loads(Path('results/decisions.json').read_text())[m]['rules'].items()}
def execute(rules,K):
    keys=sorted(rules);data={}
    for name,(idx,sign)in loadmem().items():
        for decoder in rules[keys[0]]:
            choice=np.array([rules[q][decoder]for q in keys])
            cup=K[choice,:][:,idx]
            act=2*cup+((sign[None,:]>>cup)&1)
            data[name+'_'+decoder]=act.astype('uint8').tobytes().hex()
    return dict(ids=keys,actions=data,rules=rules)
def decide():
    K=actions(info24()[0])
    return {m:dict(new=execute(infer(m),K),seen=execute(seen(m),np.array(A)))for m in ('gemma','qwen')}
if __name__=='__main__':
    f=root/'actions.json';lock=root/'actions.lock'
    b=json.dumps(decide(),sort_keys=True,separators=(',',':')).encode()
    if '--verify'in sys.argv:
        assert b==f.read_bytes()
        for k,v in json.loads(lock.read_text())['files'].items():assert sha(Path(k))==v
    else:
        with f.open('xb')as o:o.write(b)
        files=[*root.glob('*/*.jsonl'),*root.glob('*.bin'),root/'writer.lock',root/'code.json',f,Path('tables/task24.json'),Path('results/decisions.json'),Path('confirm_protocol.md'),*Path('run').glob('confirm*.py')]
        with lock.open('x')as o:json.dump(dict(t=time.time(),files={str(p):sha(p)for p in files}),o,indent=2)
    print('confirm',sha(f))
