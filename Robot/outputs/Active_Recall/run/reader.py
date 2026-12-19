from bank import *
import numpy as np
AX=[['earliest attempt','middle attempt','latest attempt'],['smallest absolute Y error','median absolute Y error','largest absolute Y error'],['smallest gap','middle gap','largest gap']]
EXT=[0,2,3,5,6,8]
def menu():return json.loads(Path('tables/menu.json').read_text())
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

from random import Random
def spec():
    return ('There are three missed cups. Gap is the closest gripper distance. Error is absolute sideways offset. '
            'If the rule excludes a cup, the comparison is on the two remaining cups. ')

def field(t,j,k):
    v=[0,2,3,5,6,8]
    if k:Random(42+k).shuffle(v)
    names=['first criterion of the identity test','second criterion of the identity test','selection when both criteria identify the SAME cup','selection when the two criteria identify DIFFERENT cups']
    opt='\n'.join(f'{i+1} {AX[x//3][x%3]}' for i,x in enumerate(v))
    return (spec()+'Parse this conditional command. Which attribute is the '+names[j]+'?\n'+opt+'\nCommand: '+t+'\nAnswer only the number.',v)
def norm(x):
    x=np.array(x,float);return (x-x.mean(axis=-1,keepdims=True))/np.maximum(x.std(axis=-1,keepdims=True),.25)
L=json.loads(Path('tables/questions.json').read_text())
def collect(e):
    d=Path('results')/e.name;d.mkdir(exist_ok=True)
    run_bank(e,d/'roles.jsonl',[query_role(t,c,k)[0]for t in L for c in EXT for k in range(4)],options('ABCD'))
    run_bank(e,d/'field.jsonl',[field(t,j,k)[0]for t in L for j in range(4)for k in range(6)],options('123456'))
def read(m):
    p=Path('results')/m;d=bank(p/'roles.jsonl');b=bank(p/'field.jsonl')
    M=menu();g=np.array([roles(r)for r in M])
    from itertools import permutations
    h=np.array(sorted(set(permutations([0,0,1,2,3,3]))))
    result=[]
    for t in L:
        z=[];y=[]
        for c in EXT:
            f=[]
            for k in range(4):
                q,pm=query_role(t,c,k)
                f.append(norm(scores(d[q]))[np.argsort(pm)])
            z.append(np.mean(f,axis=0))
        z=np.array(z)
        for j in range(4):
            f=[]
            for k in range(6):
                q,pm=field(t,j,k)
                f.append(norm(scores(b[q]))[np.argsort(pm)])
            y.append(np.mean(f,axis=0))
        def scr(r):
            a,b,c,d=[EXT.index(i)for i in r]
            return max(y[0][a]+y[1][b],y[0][b]+y[1][a])+y[2][c]+y[3][d]
        # Count-only can give coincident labels, in which case backup and spare are filled from time order.
        def best(G):return int(z[np.arange(6),G].sum(1).argmax())
        cc=h[best(h)]
        count=[EXT[i]for role in range(3)for i,j in enumerate(cc)if role==j]
        result.append(dict(inverse=M[best(g)],field=M[int(np.argmax(list(map(scr,M))))],hard=M[int((g!=z.argmax(1)).sum(1).argmin())],count=count,scores=z[np.arange(6),g].sum(1).tolist()))
    return result
