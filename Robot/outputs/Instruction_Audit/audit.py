"""Exploratory replay, CPU only. Read sealed logs from the sibling Visual_Witness folder."""
import json, re, sys, csv
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
D=OUT.parent/'Visual_Witness'
sys.path[:0]=[str(D/'run'),str(D/'stream')]
from environment import experiment
from seal import stream
from design import action

def read(f):
    return json.loads((D/f).read_text())

# Manually specified from the two visible template families. No fitting or endpoint inputs.
attributes={
    'first cup approached':0, 'last cup approached':2,
    'cup with the least absolute error in Y':3,'cup with the greatest absolute error in Y':5,
    'cup with the shortest minimum 3D distance from gripper to grasp point':6,
    'cup with the longest minimum 3D distance from gripper to grasp point':8}
pattern=re.compile('|'.join(map(re.escape,attributes)))
def parse(q):
    z=[attributes[x] for x in pattern.findall(q)]
    if q.startswith('For the next attempt, retry '):
        yes,c1,c2,no=z
    elif q.startswith('Use the record of failed attempts. Did '):
        c1,c2,yes,no=z
    else: raise ValueError(q)
    if 'a different cup from' in q or 'two distinct cups' in q: yes,no=no,yes
    else: assert 'the same cup' in q
    return (min(c1,c2),max(c1,c2),yes,no)

def canonical(r):
    a,b,u,v=r
    return min(a,b),max(a,b),u,v
menu=list(map(canonical,read('tables/menu.json')))
assert len(menu)==len(set(menu))==24
questions=read('tables/questions.json')
parser=np.array([menu.index(parse(q)) for q in questions])
key,style=np.array(read('key.json')).T
assert len(parser)==48 and sorted(zip(key,style))==[(i,t) for i in range(24) for t in range(2)]
assert np.array_equal(key,parser)
pairs=np.lexsort((style,key)).reshape(24,2)
other=np.array([np.where((key==k)&(style!=s))[0].item() for k,s in zip(key,style)])
logs=stream(D/'stream/results/memory.bin')
end=np.load(D/'stream/phys/endpoints.npy')
assert end.shape==(256,8,6,3)
ix,t,q,k=[np.concatenate(x) for x in list(zip(*(experiment(j) for j in range(96))))[:4]]
assert len(q)==96*256
# Every compared reading has the same three existing close-ups. The bank index
# selects which world was sampled, never enters the parser or the policy.
closeups=np.load(D/'stream/results/images.npz')['x'][ix,k,:3,0,0]
assert np.isin(closeups,[0,1]).all()
world=closeups@np.array([1,2,4])
assert np.array_equal(world,np.array([sum(int(b)<<j for j,b in enumerate(bits)) for _,bits in logs])[ix]^k)

def replay(rules):
    def choose(i,w,r,task):
        fields=np.asarray(logs[i][0]).ravel()
        c1,c2,yes,no=fields[list(menu[r])]
        a,b=(yes,no) if c1==c2 else (no,yes)
        return action(int(w),(a,b,3-a-b),task)
    return np.fromiter((choose(*x) for x in zip(ix,world,rules,t)),dtype=int)
gold=replay(key[q])
assert np.array_equal(gold,replay(parser[other[q]]))
def win(a):return end[ix,k,a,gold//2].astype(bool)
ideal=win(gold)
out={'rounds':len(q),'physical_scenes':len(logs),'parser_rule_exact':int(sum(parser==key)),
     'parser_success':int(ideal.sum()),'parser_success_pct':float(ideal.mean()*100)}
rows=[]
for m in ['gemma','qwen']:
    fit=np.array(read('results/'+m+'/frozen.json')['fit'])
    pred=replay(fit[q])
    alt=replay(fit[other[q]])
    trace=np.load(D/f'stream/results/{m}.npz')['data']
    assert trace.shape==(96,12,256,19)
    assert np.all(trace[:,:,:,0]==pred.reshape(96,1,256))
    ok=win(pred);alt_ok=win(alt)
    assert np.array_equal(ok,ideal & (pred==gold))
    n=int((fit[pairs[:,0]]!=fit[pairs[:,1]]).sum())
    rescued=int((ideal&~ok).sum())
    d=out[m]=dict(program_exact=int(sum(fit==key)),program_disagreement_pairs=n,
        action_flip_pct=float((pred!=alt).mean()*100),outcome_flip_pct=float((ok!=alt_ok).mean()*100),
        success_to_failure=int((ok & ~alt_ok).sum()),failure_to_success=int((~ok & alt_ok).sum()),
        frozen_success=int(ok.sum()),frozen_success_pct=float(ok.mean()*100),
        lost_by_parser=int((ok&~ideal).sum()),rescued_by_parser=rescued,
        failure_count=int((~ok).sum()),fraction_of_failures_rescued_pct=100*rescued/int((~ok).sum()),
        parser_gain_pp=100*rescued/len(q),net_frames_saved_vs_uniform=int(trace[:,6,:,1].sum()-trace[:,0,:,1].sum()),
        net_frames_saved_vs_library=int(trace[:,5,:,1].sum()-trace[:,0,:,1].sum()))
    for a,b in pairs:
        z=(q==a)|(q==b)
        rows.append([m,key[a],a,b,fit[a],fit[b],int(z.sum()),int((z&(pred!=alt)).sum()),int((z&(ok!=alt_ok)).sum()),int((z&ideal&~ok).sum())])
with (OUT/'pairs.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('model gold_program wording0_id wording1_id pred0 pred1 rounds swapped_action_changes swapped_outcome_changes parser_rescues'.split())
    w.writerows(rows)
result=json.dumps(out,ensure_ascii=False,indent=2)+'\n'
(OUT/'summary.json').write_text(result)
print(result)
