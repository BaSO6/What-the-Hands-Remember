"""Real MuJoCo/controller interface test without loading VLA or allocating a GPU."""
import os, sys
from observable_candidate_runner_v3 import *
from replay_audit import bootstrap
from new_dev_sources import baseline_path
def main():
    from replay_audit import V21
    case=json.loads((OLD/'SMOKE_PLAN.json').read_text())['worlds'][0]['case']
    base=read(baseline_path(case['episode']));rt=bootstrap();ep=case['episode'];runs=[]
    # bootstrap() selects replay-audit's config path; assign the existing pinned config before LIBERO creation.
    os.environ['LIBERO_CONFIG_PATH']=str(OLD/'gpu_libero_config')
    try:
        for n in range(2):
            obs=prefix(rt,case,base,12);x=np.array(base['actions'][12]);d,ok=public_menu(x,'+x',.5);assert ok;x[:3]+=d
            obs,*_=rt.v.env.step(x.tolist())
            witness=fingerprint(rt,obs);target=hold_target(rt);before=pose(rt)[0];max_error=0.
            for k in range(6):
                obs,*_=hold_step(rt,target);max_error=max(max_error,float(np.linalg.norm(pose(rt)[0]-before)*1000))
            r=rt.v.env.env.robots[0];active=fingerprint(rt,obs)
            assert 'set_goal' not in r.controller.__dict__ and 'grip_action' not in r.__dict__
            obs,*_=rt.v.env.step(base['actions'][19])
            runs.append(dict(first=witness,after_hold=active,after_release=fingerprint(rt,obs),drift_mm=max_error,controller=type(r.controller).__name__,gripper=type(r.gripper).__name__))
        assert runs[0]==runs[1]
        atomic_json(ROOT/'REAL_CPU_HOLD_TEST.json',dict(engineering_case=ep,clock=12,source='real simulator, recorded commands at pulse and release; no VLA inference',repeats=runs))
    finally:
        if rt.v.env is not None:rt.v.env.close()
if __name__=='__main__':main()
