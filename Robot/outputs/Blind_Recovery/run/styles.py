from itertools import product,permutations
from random import Random
import json
from pathlib import Path
D=json.loads(Path('tables/witness.json').read_text())
W=D['worlds'];R=D['rules'];A=D['answers']
AB='ABC'
AX=[['earliest attempt','middle attempt','latest attempt'],['smallest absolute Y error','median absolute Y error','largest absolute Y error'],['smallest gap','middle gap','largest gap']]
def dev():
    out=[]
    for i,(a,k,b,j) in enumerate(R):
        one=AX[b][j]
        text='Choose the cup with the '+one+'.' if a<0 else 'Exclude the cup with the '+AX[a][k]+', then pick the one with the '+one+' among the two left.'
        out.append(dict(id=i,style=0,rule=R[i],text=text))
    return out
def direct(w,text,style=0,labels='ABC'):
    def rank(x):return ' '.join(labels[j]for j in x)
    order,err,gap=map(rank,w)
    table=f'Attempt time (earliest to latest): {order}\nAbsolute Y error (smallest to largest): {err}\nGripper gap (smallest to largest): {gap}'
    cmd='Answer only A, B or C.'
    if style==0:
        return f'Three cups were missed. Each row lists all cups in ascending order.\n{table}\nInstruction: {text}\nWhich cup should be retried? {cmd}'
    if style==1:
        return ('Select one of three failed grasps. First remove any forbidden cup from ALL lists. Then use the requested list: minimum is left, maximum right, median center.\n'
          'Example: time A B C, error C B A, gap B A C. Ignore the last attempt and take the smallest error remaining. Answer: B.\n'
          f'New case:\n{table}\nRequest: {text}\n{cmd}')
    rows='\n'.join(f'{name}: time {w[0].index(labels.index(name))+1}, error {w[1].index(labels.index(name))+1}, gap {w[2].index(labels.index(name))+1}'for name in AB)
    return ('Choose exactly one cup. Rank 1 = earliest or smallest; 2 = middle; 3 = latest or largest. Time means attempt order. Error means absolute Y error. Gap means closest gripper distance. Ignore any excluded row before comparing.\n'+rows+'\n'+text+'\n'+cmd)
def parse(text,mode,seed):
    # Output indices refer to displayed options only. Randomize positions, independent of the correct rule.
    which=['No exclusion','earliest attempt','latest attempt','smallest absolute Y error','largest absolute Y error','smallest gap','largest gap'] if mode==0 else [x for row in AX for x in row]
    perm=list(range(len(which)))
    if seed:Random(7721+seed).shuffle(perm)
    desc='Which cup is excluded or protected? If no cup is disallowed, choose No exclusion. Ignore which one is lifted.' if mode==0 else 'Which comparison picks the cup to retry? Ignore the exclusion condition. Report the final selection criterion among the eligible cups.'
    if seed%2:
        intro='Parse a robot instruction about three failed attempts. Gap = closest gripper distance. Error = magnitude of the lateral offset. '
        example='Example: Skip the last attempt and lift the one with least error. The exclusion is latest attempt. The selection is smallest absolute Y error.\n'
    else:intro='Parse the retry rule. ';example=''
    options='\n'.join(f'{i+1} {which[j]}'for i,j in enumerate(perm))
    return intro+desc+'\n'+example+options+'\nRequest: '+text+'\nReply with the option number only.',perm
def fields(rule):
    a,k,b,j=rule
    return (0 if a<0 else 1+2*a+k//2),3*b+j
