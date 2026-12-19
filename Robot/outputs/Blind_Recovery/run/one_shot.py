"""Reader API. The input history is one or two bytes. No simulator or annotation inputs."""
from roles import *
from seal import decode
def invert(command,get_scores):
    table=[]
    for c in EXT:
        z=[]
        for k in range(4):
            q,perm=query_role(command,c,k)
            z.append(norm(get_scores(q))[np.argsort(perm)])
        table.append(np.mean(z,axis=0))
    G=np.array([roles(r)for r in menu()])
    S=np.stack(table)[np.arange(6),G].sum(1)
    return menu()[int(S.argmax())]
def decide_once(memory,command,get_scores,scheme='relation'):
    if len(memory)==2:
        w,sg=decode(memory)
    else:
        assert len(memory)==1
        proto=json.loads(Path('results/confirm/code.json').read_text())[scheme]['prototypes']
        w=W[proto[memory[0]>>3]];sg=[memory[0]>>i&1 for i in range(3)]
    r=invert(command,get_scores);cup=answer(w,r)
    return dict(program=r,cup='ABC'[cup],mm=40 if sg[cup]else -40,action=cup*2+sg[cup])
def check():
    data=json.loads((ROOT/'actions.json').read_text())
    for m in ['gemma','qwen']:
        d=bank(ROOT/m/'roles.jsonl')
        read=lambda q:scores(d[q])
        D0=data[m]
        L={r['id']:r['text']for r in tab('role_questions')}
        for k in ['full','rank','response','relation']:
            z=(Path('results/confirm')/(k+'.bin')).read_bytes()
            b=len(z)//384
            vals=bytes.fromhex(D0['actions'][k+'_inverse'])
            for j,i in enumerate(D0['ids']):
                h=(j*31+71)%384
                assert decide_once(z[b*h:b*h+b],L[i],read,k)['action']==vals[384*j+h]
    print('Single-example interface verified')
if __name__=='__main__':check()
