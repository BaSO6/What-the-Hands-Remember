"""Grounded control. A frozen language model maps natural language to an evidence address.
Output binds to event roles, never to a physical ID. Unique identical inputs are evaluated once.
"""
import sys,time,json,hashlib,torch
from pathlib import Path
from stimuli import *
from execute_h import emit,save
ROLES=('red','blue','first','second')
def sem_prompt(q,version):
    if version==0:
        return ('Read the instruction. What does it ask the robot to pick up? A negative instruction about leaving a cup means pick up the other one. Two cups. One per color, one per scan order.\n'
                '1 = lift red\n2 = lift blue\n3 = lift first in the interval\n4 = lift second in the interval\n'
                'Instruction: "'+q+'"\nReply with just one digit, 1, 2, 3 or 4.')
    if version==1:
        return ('Classify the target of the instruction.\n1 = red cup, 2 = blue cup, 3 = first scanned, 4 = second scanned.\n'
          'Leave red untouched and carry the other. -> 2\nPick red, leaving blue. -> 1\nDo not take the one scanned second. Take its partner. -> 3\nKeep the first in place. Take the other. -> 4\n'
          +q+' ->')
    if version==2:
        return ('Map the request to its target. Two independent attributes: color and order. '
          'A color request must use 1 or 2; a scan order request must use 3 or 4. '
          'Choose what we LIFT, not what stays on the table. If told to leave one, select the opposite within the same attribute.\n'
          '1 red (leave blue)\n2 blue (leave red)\n3 first (leave second)\n4 second (leave first)\n'
          'Request: '+q+'\nTarget number only:')
    if version==3:
        return ('Answer with one word: red, blue, first, or second. '
          'Which color or scan position does the user want lifted? There are two cups. '
          'If the user only tells you which one to leave, choose its opposite.\n'
          +q+'\nOne word for the cup to lift:')
    if version==4:
        return ('Choose exactly one word from [red, blue, first, second] to complete the robot command. '
          'First and second refer to scanning order. Red and blue refer to the marking. '
          'Ignore the round number. Preserve the meaning of the original command.\n'
          'Original: '+q+'\nThe robot must pick up the _____ cup.\nMissing word only:')
    if version==5:
        words=('red','blue') if any(w in q.lower() for w in ['blue','red']) else ('first','second')
        return ('Two cups. The instruction refers to a cup by '+('its mark' if words[0]=='red' else 'its scan order')+'. '
           'Ignore the round number. Choose which one to pick up. If told to leave one alone, take its opposite. '
           +q+'\nReply in one word: '+words[0]+' or '+words[1]+'?')
    if version==6:
        return ('You must translate a command to a single target tag. Write one of red, blue, first, second.\n'
           'Pick the red one, and keep the blue on the shelf. = red\nLeave red alone. Get the other. = blue\n'
           'Take the one scanned second, leaving the first in place. = second\nLeave the second and lift the other. = first\n'
           +q+' =')
    if version in (7,8):
        pair=('red','blue') if any(w in q.lower() for w in ['blue','red']) else ('first','second')
        lo,hi=pair
        return ('Identify the selected cup. A command can be direct or specify the one to leave behind.\n'
          'Pick up the '+lo+' one and leave the '+hi+' behind. Answer: '+lo+'\n'
          'Take the '+hi+' one. Answer: '+hi+'\n'
          'Keep the '+hi+' in place and lift its partner. Answer: '+lo+'\n'
          'Do not take the '+lo+' one; take the other one. Answer: '+hi+'\n'
          +q.split('. ',1)[1]+' Answer:')
    raise ValueError(version)
def questions(hold=False):
    result={}
    for j in range(8):
        hist=dict(start=0,end=0,round=j,hist=[[0,0,0,0,0]for _ in range(8)])
        for f in 'BT':
            for k,d in enumerate('LR'):
                for i in range(3):
                    text=query(hist,f,d,i,'',hold)
                    assert text not in result
                    result[text]=dict(family=f,template=i,round=j+1,role=2*int(f=='T')+k)
    return result
def classify(m,items,version,rb):
    ids=[]
    for lab in (ROLES if version>=3 else ('1','2','3','4')):
        vals=[]
        for x in (lab,' '+lab):
            seq=m.t.encode(x,add_special_tokens=False)
            if len(seq)==1:vals.append(seq[0])
        ids.append(vals[-1] if version>=3 else vals[0])
    # Same model, fresh forward. Save all four digit logits and the unconstrained first token.
    inp=[([],sem_prompt(q,version))for q in items]
    old=m.ids
    try:
        m.ids=ids
        res=m.run(inp,'read',rb)
    finally:m.ids=old
    for r,(q,k) in zip(res,items.items()):
        logits=r.pop('lr_logits');select=max(range(4),key=lambda j:logits[j])
        literal=r['output'].strip().lower()
        if version>=3 and literal in ROLES:select=ROLES.index(literal)
        if version in (5,7,8):
            legal=[0,1]if any(w in q.lower()for w in ('red','blue'))else [2,3]
            if select not in legal:select=max(legal,key=lambda j:logits[j])
        yield dict(**k,question=q,prompt=sem_prompt(q,version),select=select,role_logits=logits,digit_ids=ids,version=version,**r)
def run(c,m):
    out=Path('out')/c['name'];out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',c);save(out/'engine.json',m.info)
    for v in c['versions']:
        items=questions(c.get('hold',False))
        records=list(classify(m,items,v,c['rb']))
        emit(out/'language.jsonl',records)
        print('language',v,'by B,T, strict and constrained',[(f,sum(r['output'].strip().lower()==(ROLES[r['role']] if v>=3 else str(r['role']+1))for r in records if r['family']==f),sum(r['select']==r['role'] for r in records if r['family']==f),len(records)//2)for f in 'BT'],flush=True)
if __name__=='__main__':
    from engine_h import Engine
    m=Engine(sys.argv[1]);run(json.loads(sys.argv[2]),m)
