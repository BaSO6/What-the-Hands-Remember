from hold import tab
from calibrate import *
def soft(x):
    p=np.exp(x-x.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)
def parsers(m):
    p=Path('results')/m
    return [bank(p/f'hold_p{i}.jsonl')for i in range(2)]
def parse_evidence(ps,t,n):
    return np.mean([field_score(ps,t,i) for i in range(n)],axis=0).sum(0)
def shortlist(ps,t):
    return np.argsort(-parse_evidence(ps,t,2),kind='stable')[:8].tolist()
def premise(i):
    a,x,b,j=R[i]
    return ('exclude '+(AX[a][x] if a>=0 else 'none')+'; choose '+AX[b][j]+(' among survivors'if a>=0 else '')+'.')
def spec():
    return ('There are three missed cups. Gap is the closest gripper distance. Error is absolute sideways offset. '
            'If the rule excludes a cup, the comparison is on the two remaining cups. ')
def forward(i,t):
    return spec()+'Does the robot command mean exactly the given rule? Check both comparison and exclusion.\nRule: '+premise(i)+'\nCommand: '+t+'\nAnswer only Y or N.'
def prefix(i):
    return spec()+'Write a single English command that applies this rule. Use a natural paraphrase without adding conditions.\nRule: '+premise(i)+'\nCommand:'
