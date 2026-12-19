"""DEV response identification, same-h contrasts and measured acquisition costs."""
from collections import defaultdict
import argparse,time
from deployment_audit_v3 import ROOT,read,table,context,atomic_json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

def collect(stage):
    observations=[];cost=[];interactions=[];contrasts=[]
    plan=__import__('json').loads((ROOT/'COHORT_PLAN_V3.json').read_text())
    for c in plan['pilot']:
        ep=c['episode'];base=read(ROOT/'baselines'/(ep+'.json.gz'))
        for leaf in sorted((ROOT/stage/ep/stage).glob('cut*')):
            if (leaf/'CENSORED.json').exists():continue
            assert (leaf/'PASS.json').is_file()
            cells={}
            for p in sorted(leaf.glob('branch_*.json.gz')):
                b=read(p);k=(b['arm'],b['fraction'],b['h'])
                if b['repeat']==0:cells[k]=b
                rr=b['rows'];cost.append(dict(episode=ep,task=c['task'],cut=b['t'],arm=b['arm'],h=b['h'],repeat=b['repeat'],fraction=b['fraction'],available=b['available'],reason=b.get('reason',''),steps=len(rr),hold_steps=sum(r['held'] for r in rr),model_calls=sum(r['query_mask'] for r in rr),inference_s=sum(r['query']['latency_s'] for r in rr if r['query_mask']),control_s=sum(r['dt'] for r in rr),eef_path_mm=sum(1000*np.linalg.norm(np.array(r['position_after'])-r['position_before']) for r in rr),held_eef_path_mm=sum(1000*np.linalg.norm(np.array(r['position_after'])-r['position_before']) for r in rr if r['held']),requested_normalized_fraction=b['fraction'],actual_xyz_pulse=np.linalg.norm(b['pulse']),step_wall_s=sum(r['elapsed_s'] for r in rr),fork=b['fork_sha']))
            for (arm,frac,h),b in cells.items():
                if not b['available']:continue
                noop=cells['noop',0,h];raw=noop['rows'];rr=b['rows'];t=b['t'];state=context(base['rows'],t)
                responses={}
                for k in range(1,13):
                    if k>=min(len(rr),len(raw)) or not (rr[k]['query_mask'] and raw[k]['query_mask']):continue
                    responses[k]=np.array(rr[k]['query']['action'])-raw[k]['query']['action']
                    contrasts.append(dict(episode=ep,task=c['task'],t=t,arm=arm,fraction=frac,h=h,control_offset=k,query_after_release=k-h,control_time=rr[k]['clock'],response=responses[k].tolist(),token_prefix_first_difference=next((j for j,(v,w) in enumerate(zip(rr[k]['query']['tokens'],raw[k]['query']['tokens'])) if v!=w),None),contact_change=rr[k]['contact']-raw[k]['contact']))
                if stage=='terminal':
                    if arm!='noop' and not cells[arm,frac,0]['available']:continue
                    y=int(b['success']);n=int(cells['noop',0,0]['success']);direct=int(cells[arm,frac,0]['success'])
                    interactions.append(dict(episode=ep,task=c['task'],t=t,arm=arm,h=h,Y=y,Y00=n,Y0h=int(noop['success']),Ye0=direct,G=y-n,I=y-int(noop['success'])-direct+n))
                else:
                    targets={f'R{k}':responses[k] for k in (1,2,3,6,12) if k in responses}
                    targets.update({f'J{k}':sum(rr[j]['dt']*responses[j] for j in range(1,k+1)) for k in (3,6,12) if all(j in responses for j in range(1,k+1))})
                    observations.append(dict(ep=ep,task=c['task'],t=t,arm=arm,frac=frac,x=state,pulse=np.array(b['pulse'])/.1,targets=targets))
    table(ROOT/f'RUNTIME_COSTS_{stage}.csv',cost);table(ROOT/f'query_contrasts_{stage}.csv',contrasts)
    if interactions:table(ROOT/'ACTION_HANDOFF_INTERACTION.csv',interactions)
    return observations
def identification(data):
    scores=[];odd_even=[]
    for r in data:
        if r['arm'][0]!='+':continue
        neg=next((q for q in data if (q['ep'],q['t'],q['arm'],q['frac'])==(r['ep'],r['t'],'-'+r['arm'][1:],r['frac'])),None)
        if neg:
            for tag in sorted(r['targets'].keys() & neg['targets'].keys()):
                a,b=r['targets'][tag],neg['targets'][tag]
                odd_even.append(dict(world=r['ep'],t=r['t'],direction=r['arm'][1:],frac=r['frac'],radius=.1*np.linalg.norm(r['pulse']),target=tag,odd=((a-b)/2).tolist(),even=((a+b)/2).tolist()))
    table(ROOT/'ANTIPODAL_RESPONSE.csv',odd_even)
    task=np.array([r['task'] for r in data]);world=np.array([r['ep'] for r in data]);frac=np.array([r['frac'] for r in data]);diag=np.array([r['arm'][1:] in ('xy','yz') for r in data])
    idx=np.arange(len(data));splits=[(f'task_{v}',idx[(task!=v)&~diag],idx[task==v]) for v in sorted(set(task))]
    splits.extend((f'world_{v}',idx[(world!=v)&~diag],idx[world==v]) for v in sorted(set(world)))
    splits.extend((f'radius_{v}',idx[(frac!=v)&~diag],idx[(frac==v)&~diag]) for v in (.25,.5,1))
    splits.append(('unseen_diagonals',idx[~diag],idx[diag]))
    x=np.stack([r['x'] for r in data]);e=np.stack([r['pulse'] for r in data])
    for tag in ['R1','R2','R3','R6','R12','J3','J6','J12']:
        ok=np.array([tag in r['targets'] for r in data]);y=np.stack([r['targets'].get(tag,np.full(7,np.nan)) for r in data])
        for name,tr,te in splits:
            a,b=tr[ok[tr]],te[ok[te]]
            if not len(a) or not len(b):continue
            mu=x[a].mean(0);scale=x[a].std(0);scale[scale<1e-6]=1;xa=(x[a]-mu)/scale
            pca=PCA(n_components=4,svd_solver='full').fit(xa)
            z=np.c_[np.ones(len(x)),pca.transform(np.clip((x-mu)/scale,xa.min(0),xa.max(0)))]
            norm=np.linalg.norm(e,axis=1)
            from response_grid_analysis_v2 import ridge
            counts={w:sum(world[a]==w) for w in set(world[a])}
            w=np.array([1/counts[q] for q in world[a]]);w=w/w.mean()
            for model in ('zero','mean','linear','indicator','even','threshold'):
                if model=='zero':pred=np.zeros_like(y[b])
                elif model=='mean':pred=np.tile(np.average(y[a],weights=w,axis=0),(len(b),1))
                else:
                    q=e if model=='linear' else np.c_[e,{'indicator':(norm>0).astype(float),'even':norm**2,'threshold':np.maximum(norm-.375,0)}[model]]
                    basis=(z[:,:,None]*q[:,None,:]).reshape(len(z),-1)
                    pred=ridge(basis[a],y[a],basis[b],w,intercept=False)[0]
                err=np.linalg.norm(pred-y[b],axis=1)
                scores.append(dict(target=tag,split=name,model=model,test_rows=len(te),measured=len(b),censored=len(te)-len(b),worlds=len(set(world[b])),world_macro_l2=np.mean([err[world[b]==v].mean() for v in set(world[b])]),test_l2=err.mean()))
    table(ROOT/'RESPONSE_IDENTIFICATION.csv',scores)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['short','terminal']);stage=p.parse_args().stage
    assert (ROOT/stage/'PASS.json').exists()
    rows=collect(stage)
    if stage=='short':identification(rows)
