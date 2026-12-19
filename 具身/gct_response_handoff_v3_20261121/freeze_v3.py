import inspect, json
import numpy as np
from observable_candidate_runner_v3 import *
def main():
    source=V21/'audit/DEV_PLAN.json';dev=json.loads(source.read_text())['cases'];rng=np.random.default_rng(2026112107)
    eng=json.loads((OLD/'SMOKE_PLAN.json').read_text())['worlds'][0]['case']
    tasks=sorted({c['task'] for c in dev});draw=list(rng.permutation(tasks))+list(rng.permutation(tasks)[:6]);used={(eng['task'],eng['init'])};pilot=[]
    for i,t in enumerate(draw):
        pool=[c for c in dev if c['task']==t and (t,c['init']) not in used]
        c=dict(pool[rng.integers(len(pool))]);used.add((t,c['init']))
        c.update(episode=f'v3_dev_pilot_{i:02d}_t{t:02d}',seed=411210000+i,cohort='v3_dev_pilot',jitter_axis=int(rng.integers(2)),jitter_m=float(rng.choice([-1,1])*rng.uniform(.001,.0055)))
        pilot.append(c)
    save_once(ROOT/'COHORT_PLAN_V3.json',dict(engineering=eng,pilot=pilot,seed=2026112107,source_sha=digest(source),scope='Outcome-independent DEV procedural draws from prior DEV official bases. Base init distinct within task in pilot. Not independent validation.',unreachable='record censoring if episode already ended',full_horizon=300))
    import robosuite.controllers.osc as osc
    files=['observable_candidate_runner_v3.py','deployment_audit_v3.py','COHORT_PLAN_V3.json']
    save_once(ROOT/'PROTOCOL_FREEZE_V3.json',dict(runner_hashes={n:digest(ROOT/n) for n in files},short_clocks=[8,12,20],terminal_clocks=[12,20],h=[0,1,3,6],d=1,controller='measured OSC absolute position and orientation; preserve prior finger actuator targets; single-arm fixed-base world-aligned axes',controller_source=digest(Path(inspect.getsourcefile(osc))),terminal_steps=300,interval_s=.05,short_upper_bound=1296,terminal_upper_bound=1024,endpoint='G=Yeh-Y00; I=Yeh-Y0h-Ye0+Y00; use G or rescue-2harm for selection',R_reference='within same h; missing during hold',maximum_edits=1,scheduled_row_order='deterministic seed + control step; random permutation',blind_hold_present=(V21/'audit/BLIND_HOLD.json').is_file()))
    manifest={}
    for p in sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.sh'))+[OLD/n for n in ['opportunity_runner_v2.py','response_grid_analysis_v2.py','plan_opportunity.py','run_duration_after_d1.sh','run_even_analysis_when_ready.sh','run_response_analysis_when_ready.sh']]+[V21/'audit/BLIND_HOLD.json',ROOT/'PROTOCOL_FREEZE_V3.json']):
        manifest[str(p)]=digest(p)
    save_once(ROOT/'SOURCE_AND_CODE_MANIFEST.json',manifest)
if __name__=='__main__':main()
