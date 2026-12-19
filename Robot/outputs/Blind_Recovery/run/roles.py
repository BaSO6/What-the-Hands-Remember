from confirm_task import *
from itertools import permutations
ROOT=Path('results/roles')
EXT=[0,2,3,5,6,8]
def menu():return info24()[0]
def roles(r):
    x,y,u,v=r
    return tuple(0 if z in (x,y)else 1 if z==u else 2 if z==v else 3 for z in EXT)
def query_role(t,c,k):
    labels='ABCD'
    perm=[(i+k)%4 for i in range(4)]
    names=['One of the two descriptions being compared for cup identity','Target to retry if both descriptions identify the SAME cup','Target to retry if the descriptions identify DIFFERENT cups','Unused in this command']
    opts='\n'.join(labels[i]+' '+names[q] for i,q in enumerate(perm))
    text=('In a three-cup recovery command, classify the role of ONE exact description. Error means absolute Y offset, gap means minimum 3D gripper distance to grasp point. Check the extreme (smallest vs largest) carefully.\nCommand: '+t+'\nDescription to classify: '+AX[c//3][c%3]+'\n'+opts+'\nAnswer only A, B, C or D.')
    return text,perm
def make(sha0):
    assert sha(Path('tables/final_language.json'))==sha0
    d=tab('final_language');rnd=Random(81203)
    out=[dict(id=i,text=r['text'])for i,r in zip(rnd.sample(range(10000,99999),len(d)),d)]
    assert len(set(tuple(roles(r['rule']))for r in d))==24
    assert len(d)==48 and len(set(x['text']for x in d))==48
    rnd.shuffle(out)
    Path('tables/role_questions.json').write_text(json.dumps(out))
def run(e):
    Q=ROOT/e.name;Q.mkdir(parents=True,exist_ok=True)
    L=[x['text']for x in tab('role_questions')]
    run_bank(e,Q/'verify.jsonl',[query(r,t)for t in L for r in menu()],options('YN'))
    run_bank(e,Q/'field.jsonl',[field(t,j,k)[0]for t in L for j in range(4)for k in range(6)],options('123456'))
    run_bank(e,Q/'roles.jsonl',[query_role(t,c,k)[0]for t in L for c in EXT for k in range(4)],options('ABCD'))
if __name__=='__main__':
    from engine_h import Engine
    import sys
    eng=Engine(sys.argv[1])
    run(eng)
    print('FINAL',eng.name,flush=True)
