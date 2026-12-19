"""A low-dimensional, attribute-tied contrast decoder. All language fitting uses earlier questions."""
from reader import *
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from itertools import permutations
XDIR=Path("tables")
M=menu();G=np.array([roles(r)for r in M]);D=np.arange(6)
def features(d,t):
    logits=[]
    for c in EXT:
        z=[]
        for k in range(4):
            q,p=query_role(t,c,k)
            z.append(np.array(scores(d[q]))[np.argsort(p)])
        logits.append(z)
    raw=np.stack(logits)
    x=norm(raw).mean(1)
    soft=softmax(raw,axis=2).mean(1)
    centered=raw-raw.mean(-1,keepdims=True)
    gaps=centered.mean(1)/4
    # Project out global preference across descriptions, then separate
    # condition membership, branch polarity, and response to label substitutions.
    original=x[D,G].sum(1)
    blocks=[]
    for z in [x,gaps,soft,norm(gaps),norm(raw).std(1)]:
        z=z-z.mean(0,keepdims=True)
        # Candidate rule-dependent 6*4 evidence summarized with 4x4 role calibration.
        matched=np.einsum('rik,ij->rkj',np.eye(4)[G],z)
        blocks.append(matched.reshape(24,-1))
    return original,np.column_stack(blocks)
def infer(m):
    b=bank(Path('results')/m/'roles.jsonl')
    p=json.loads(Path('tables/fitted.json').read_text())[m]['best']
    original,feat=map(np.stack,zip(*(features(b,q)for q in L)))
    z=feat[:,:,:p['size']]@np.asarray(p['coef'])
    return original.argmax(1),z.argmax(1),softmax(z,axis=1)
def perm(w,r):
    x,y,u,v=(w[j//3][j%3] for j in M[r])
    a,b=(u,v)if x==y else (v,u)
    assert a!=b
    return a,b,3-a-b
