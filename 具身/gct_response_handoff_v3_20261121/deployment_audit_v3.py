import csv, gzip, json, hashlib, sys, argparse
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'gct_opportunity_dynamics_20261120'
V21=ROOT.parent/'gct_v21_final_icml_20261117'
sys.path.insert(0,str(OLD))
from observable_response_student import context
from new_dev_sources import baseline_path
from common import atomic_json, digest, save_once
def read(p):
    with gzip.open(p,'rt') as f: return json.load(f)
def table(p,rows):
    rows=list(rows)
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(dest):
    dest.mkdir(parents=True,exist_ok=False)
    assert (V21/'audit/BLIND_HOLD.json').is_file()
    plan=json.loads((OLD/'OPPORTUNITY_PLAN.json').read_text())['worlds']
    grid=OLD/'terminal_d1_fixed6'
    files=sorted(grid.glob('*/cut*/PAIR.json'))
    pairs={(p.parent.parent.name,int(p.parent.name[3:])):p for p in files}
    inv=[];records=[];features=[];signals=[];over=[];cost=Counter()
    for world in plan:
        case=world['case'];ep=case['episode'];base=read(baseline_path(ep))
        complete=all((ep,c['step']) in pairs for c in world['checkpoints'])
        for c in world['checkpoints']:
            t=c['step'];path=pairs.get((ep,t))
            if path is None:continue
            leaf=path.parent; pair=json.loads(path.read_text()); assert pair['completed'] and pair['recorded_branches']==16
            contract=json.loads((leaf/'FORK_CONTRACT.json').read_text())
            ref=read(leaf/'noop_closed_r0.json.gz');state=context(base['rows'],t)
            for src in sorted(leaf.glob('*.json.gz')):
                b=read(src); steps=b['rows'];arm=b['arm'];mode=b['feedback_mode']
                assert b['world_id']==ep and b['checkpoint']==t
                inv.append(dict(world=ep,task=case['task'],base_init=case['init'],seed=case['seed'],cohort=world['cohort'],cut=t,arm=arm,duration=b['duration'],mode=mode,h='NA_archived_schedule',reference_steps=b['fixed_steps'] if mode=='fixed' else 0,repeat=b['repeat'],success=int(b['success']),real_steps=len(steps),model_calls=b['model_calls'],recorded_inference_seconds=b['inference_seconds'],recorded_runtime_excludes_initial_query=True,runner_sha=b['runner_sha256'],source_baseline_sha=contract['source_baseline_sha256'],raw_sha=digest(src),source=str(src)))
                cost['branches']+=1;cost['steps']+=len(steps);cost['calls']+=b['model_calls'];cost['inference_seconds']+=b['inference_seconds']
                if arm=='noop' or mode!='closed':continue
                rr=next(z for z in pair['rows'] if z['arm']==arm)
                pulse=np.array(steps[0]['sent'][:3])-ref['rows'][0]['sent'][:3]
                d=np.full((3,7),np.nan);dts=[]
                for k in range(1,4):
                    if k<min(len(steps),len(ref['rows'])):
                        d[k-1]=np.array(steps[k]['policy_query'])-ref['rows'][k]['policy_query']
                        dt=steps[k]['pre']['time']-steps[k-1]['pre']['time'];assert abs(dt-.05)<1e-9;dts.append(dt)
                j=d.T@np.array(dts) if len(dts)==3 else np.full(7,np.nan)
                phys=np.r_[np.asarray(steps[0]['pre']['target'][:3])-steps[0]['pre']['eef'],np.asarray(steps[0]['pre']['goal'][:3])-steps[0]['pre']['target'][:3],float(steps[0]['grasp_before']),np.asarray(steps[0]['actual_eef_after'])-ref['rows'][0]['actual_eef_after'],steps[0]['contact_count']-ref['rows'][0]['contact_count']]
                signals.append(np.r_[d.ravel(),j,phys]);features.append(np.r_[state,pulse])
                gain=rr['closed_delta']
                records.append(dict(world=ep,task=case['task'],base_init=case['init'],seed=case['seed'],cohort=world['cohort'],cut=t,arm=arm,complete=int(complete),gain=gain,utility=gain if gain>=0 else -2,flip=int(rr['terminal_interaction']!=0),noop_success=int(ref['success']),duration=1,r1_available=int(len(dts)>=1),r2_available=int(len(dts)>=2),r3_available=int(len(dts)>=3),j3_available=int(len(dts)==3),zero=int(not rr['edited']),clipped=rr['budget_closed']['clipped_steps'],early_terminal_before12=int(len(steps)<12)))
    table(dest/'branches.csv',inv);table(dest/'candidates.csv',records)
    np.savez_compressed(dest/'features.npz',x=features,teacher=signals)
    for key in ['cohort','task','world','cut']:
        for v in sorted({r[key] for r in records}):
            g=[r for r in records if r[key]==v];over.append(dict(by=key,value=v,worlds=len({r['world'] for r in g}),cuts=len({(r['world'],r['cut']) for r in g}),candidates=len(g),rescue_branches=sum(r['gain']>0 for r in g),harm_branches=sum(r['gain']<0 for r in g),rescuable_worlds=len({r['world'] for r in g if r['gain']>0}),flips=sum(r['flip'] for r in g)))
    table(dest/'candidate_counts.csv',over)
    complete={r['world'] for r in records if r['complete']}; observed={r['world'] for r in records}
    atomic_json(dest/'PROGRESS.json',dict(worlds=len(complete),partial_worlds=len(observed-complete),unstarted_worlds=32-len(observed),checkpoints=len(files),planned=128,candidates=len(records),costs=cost,partial_raw_files_outside_completed_pairs=len(list(grid.glob('*/cut*/*.json.gz')))-len(inv),early_terminals=sum(r['early_terminal_before12'] for r in records),missing_j3=sum(not r['j3_available'] for r in records)))
    fields=[('directions','task_axis(pre): pre.target/goal/grasp','privileged'),('opportunity times','len(rows), future baseline grasp transitions','offline'),('fixed mode','base.actions[t] after pulse','archived_future'),('observable_value','state concatenated with pulse','direct additive'),('student response','PCA(state) times pulse; optional norm squared','richer basis'),('utility','terminal rescue +1 harm -2','closed only'),('v3 axes','signed Cartesian robot-base directions','observable'),('v3 clock','elapsed controller steps 8/12/20','causal'),('v3 hold','measured pose and previous gripper actuator target','observable')]
    table(dest/'INPUT_PROVENANCE.csv',(dict(field=a,source=b,scope=c) for a,b,c in fields))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);main(p.parse_args().dest)
