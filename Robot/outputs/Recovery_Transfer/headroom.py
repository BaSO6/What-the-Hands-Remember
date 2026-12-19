"""Descriptive limits of single-control repairs. No fitting, hypothesis changes or filtering."""
import json,sys
from pathlib import Path
import numpy as np

def audit(codes,folder):
    get=lambda code:np.load(f'data/{code}_y.npz')['y'].astype(bool)
    y=np.concatenate([get(c) for c in codes])
    h=np.concatenate([np.load(f'data/{c}.npz')['actions'] for c in codes])
    p=[np.load(Path(folder)/(c+'.npz')) for c in codes]
    i=np.arange(len(y));failed=~np.take_along_axis(y,h,1).any(1)
    can=y.any(1)
    slow_only=y[:,10:].any(1)
    bypos=y.reshape(-1,3,5).any(1)
    byprofile=y.reshape(-1,3,5).any(2)
    outputs={}
    for name,sub in [('all',np.ones(len(i),bool)),('failed',failed),('prior',~failed)]:
        n=int(sub.sum())
        res=dict(targets=n,solvable=int((sub&can).sum()),unreachable=int((sub&~can).sum()),
                 no_slow_solution_but_some_other=int((sub&can&~slow_only).sum()),
                 oracle_slow_position=int((sub&slow_only).sum()),
                 lost_by_restricting_to_slow_pp=round(100*(sub&can&~slow_only).sum()/n,6),
                 unique_winning_position=int((sub&(bypos.sum(1)==1)).sum()),
                 unique_winning_profile=int((sub&(byprofile.sum(1)==1)).sum()))
        for k in ['original','flat200','W1I1A1','W1I1A0','W0I1A1','W1I0A1','nearest','old6000']:
            a=np.concatenate([d[k] for d in p]).astype(int)
            win=y[i,a]
            can_fix_grip=bypos[i,a%5]&~win&sub
            can_fix_pos=byprofile[i,a//5]&~win&sub
            n_grip=int(can_fix_grip.sum());n_pos=int(can_fix_pos.sum())
            miss=can&sub&~win
            res[k]=dict(success=int((win&sub).sum()),recoverable_missed=int(miss.sum()),
                        chosen_slow=int(((a>=10)&sub).sum()),change_position_only_additional=n_pos,
                        change_profile_only_additional=n_grip,position_ceiling_pp=round(100*n_pos/n,6),
                        profile_ceiling_pp=round(100*n_grip/n,6),
                        both_individually_sufficient=int((can_fix_pos&can_fix_grip).sum()),
                        joint_change_required=int((miss&~can_fix_pos&~can_fix_grip).sum()),
                        remaining_ceiling_pp=round(100*miss.sum()/n,6))
        outputs[name]=res
    return outputs

if __name__=='__main__':
    if sys.argv[1:] == ['--legacy']:
        data=audit(['legacy'],'predictions_dev');fn=Path('audit/headroom.json')
    else:
        assert sys.argv[1:]==[]
        assert Path('results/gate.json').is_file()
        plan=json.loads(Path('plan.json').read_text())
        data=audit([b[0] for b in plan['blocks']],'predictions');fn=Path('validation/headroom.json')
        sums=json.loads(Path('results/mechanism.json').read_text())
        for s,d in data.items():
            for name,key in [('original','baseline_missed'),('W1I1A1','main_missed')]:
                m=sums[s][key]
                assert d[name]['change_position_only_additional']==m['position_only']+m['either']
                assert d[name]['change_profile_only_additional']==m['profile_only']+m['either']
    fn.write_text(json.dumps(data,indent=2)+'\n')
    print(fn)
    for name,d in data.items():print(name,d['targets'],d['solvable'],d['oracle_slow_position'],d['original'])
