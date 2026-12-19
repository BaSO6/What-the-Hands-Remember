"""One-edit pilot DEV replay on a fixed causal clock, with common candidate availability."""
from collections import defaultdict
import csv,json,time
import numpy as np
from sklearn.decomposition import PCA
from deployment_audit_v3 import ROOT,context,read,table,atomic_json
from response_grid_analysis_v2 import ridge
MODELS=('action_only','hold_only','additive','direct_joint','response_joint','teacher_joint','train_fixed','seeded_random','noop')
def main():
    started=time.monotonic()
    rows=list(csv.DictReader((ROOT/'ACTION_HANDOFF_INTERACTION.csv').open()))
    source=list(csv.DictReader((ROOT/'query_contrasts_terminal.csv').open()))
    def key(r):return r['episode'],int(r['t']),r['arm'],int(r['h'])
    lookup={(*key(r),int(r['query_after_release'])):np.array(json.loads(r['response'])) for r in source}
    base={};features=[];targets=[]
    for r in rows:
        ep,t,arm,h=key(r)
        if ep not in base:base[ep]=read(ROOT/'baselines'/(ep+'.json.gz'))
        b=base[ep];features.append(context(b['rows'],t))
        from observable_candidate_runner_v3 import public_menu
        r['e']=public_menu(np.array(b['actions'][t]),arm,.5)[0]/.1
        rr=[lookup.get((ep,t,arm,h,j)) for j in (1,2,3)]
        targets.append(.05*sum(rr) if all(z is not None for z in rr) else np.full(7,np.nan))
    x=np.stack(features);target=np.stack(targets);e=np.stack([r['e'] for r in rows])
    ep=np.array([r['episode'] for r in rows]);task=np.array([int(r['task']) for r in rows]);clock=np.array([int(r['t']) for r in rows]);hs=np.array([int(r['h']) for r in rows]);arm=np.array([r['arm'] for r in rows])
    gain=np.array([int(r['G']) for r in rows]);y=np.where(gain<0,-2.,gain);ix=np.arange(len(rows))
    split=lambda g:[(g[task[g]!=t],g[task[g]==t]) for t in np.unique(task[g])]
    def weight(a):
        w=np.array([1/(ep[a]==k).sum() for k in ep[a]]);return w/w.mean()
    def basis(a,add=False):
        m=x[a].mean(0);s=x[a].std(0);s[s<1e-6]=1;u=(x-m)/s;v=u[a]
        z=np.c_[np.ones(len(x)),PCA(4,svd_solver='full').fit(v).transform(np.clip(u,v.min(0),v.max(0)))]
        pulse=np.c_[e,np.sum(e*e,axis=1)];hold=np.stack([hs==j for j in (1,3,6)],axis=1)
        menu=np.c_[pulse,hold] if add else np.c_[pulse,hold,(pulse[:,:,None]*hold[:,None,:]).reshape(len(e),-1)]
        return (z[:,:,None]*menu[:,None,:]).reshape(len(y),-1)
    def student(a,b):
        valid=a[np.isfinite(target[a]).all(1)]
        if len(valid)<5:return np.zeros((len(b),7))
        phi=basis(valid);p=ridge(phi[valid],target[valid],phi[b],weight(valid),intercept=False)[0];p[arm[b]=='noop']=0
        return np.clip(p,-.3,.3)
    def model(a,b,m):
        if m in ('noop','seeded_random'):return np.zeros(len(b))
        if m=='train_fixed':
            d=defaultdict(list)
            for i in a:d[arm[i],hs[i]].append(y[i])
            return np.array([np.mean(d[arm[i],hs[i]]) if d[arm[i],hs[i]] else 0. for i in b])
        if m=='action_only':a=a[hs[a]==0]
        if m=='hold_only':a=a[arm[a]=='noop']
        phi=basis(a,m=='additive');u,v=phi[a],phi[b]
        if m=='response_joint':
            oof=np.zeros_like(target)
            for train,val in split(a):oof[val]=student(train,val)
            u=np.c_[u,oof[a]];v=np.c_[v,student(a,b)]
        if m=='teacher_joint':
            mu=np.nan_to_num(np.nanmean(target[a],axis=0))
            teach=np.c_[np.where(np.isfinite(target),target,mu),np.isfinite(target).all(1)]
            u=np.c_[u,teach[a]];v=np.c_[v,teach[b]]
        return np.clip(ridge(u,y[a],v,weight(a),intercept=False)[0],-2,1)
    def select(indices,scores,m,th):
        choices={}
        for world in np.unique(ep[indices]):
            group=indices[ep[indices]==world];choice=None
            for t in sorted(set(clock[group])):
                valid=group[(clock[group]==t)&((arm[group]!='noop')|(hs[group]>0))]
                if m=='action_only':valid=valid[hs[valid]==0]
                if m=='hold_only':valid=valid[arm[valid]=='noop']
                if m=='seeded_random':valid=valid[(hs[valid]==0)&(arm[valid]!='noop')]
                if not len(valid) or m=='noop':continue
                valid=sorted(valid,key=lambda i:(arm[i],hs[i]))
                if m=='seeded_random':
                    seed=base[world]['case']['seed']+t
                    choice=int(np.random.default_rng(seed).choice(valid));break
                i=max(valid,key=lambda j:scores[j])
                if scores[i]>th:choice=i;break
            choices[world]=choice
        return choices
    results=[]
    for a,b in split(ix):
        for m in MODELS:
            cv=np.zeros(len(y))
            for train,val in split(a):cv[val]=model(train,val,m)
            scores=[]
            for th in (0.,.025,.1,.25,2.):
                indices=[i for i in select(a,cv,m,th).values() if i is not None]
                scores.append((sum(y[i] for i in indices),-len(indices),th))
            th=max(scores)[2];cv[b]=model(a,b,m)
            for w,i in select(b,cv,m,th).items():
                g=int(gain[i]) if i is not None else 0
                results.append(dict(world=w,task=base[w]['task'],model=m,cut=int(clock[i]) if i is not None else '',action=arm[i] if i is not None else 'noop',hold=int(hs[i]) if i is not None else 0,edit=int(i is not None),R=int(g>0),H=int(g<0),net=g,utility=g if g>=0 else -2,threshold=th))
    # A world ending before the first tick still contributes a paired zero and its original success.
    allcases=json.loads((ROOT/'COHORT_PLAN_V3.json').read_text())['pilot']
    for c in allcases:
        if c['episode'] not in set(ep):
            for m in MODELS:results.append(dict(world=c['episode'],task=c['task'],model=m,cut='',action='noop',hold=0,edit=0,R=0,H=0,net=0,utility=0,threshold=None))
    ref={r['world']:r for r in results if r['model']=='direct_joint'}
    for r in results:r.update(paired_net=r['net']-ref[r['world']]['net'],paired_utility=r['utility']-ref[r['world']]['utility'])
    table(ROOT/'PILOT_SELECTOR_PER_WORLD.csv',results)
    atomic_json(ROOT/'PILOT_MODEL_METADATA.json',dict(scope='Exploratory one-edit branch replay, causally fixed ticks. Independent from-start deployment endpoint pending.',cost_cpu_wall_s=time.monotonic()-started,response_missing=int((~np.isfinite(target).all(1)).sum()),rows=len(rows),net_differences='paired within world; teacher post-response excluded from deployment ranking',gripper_and_actuator_costs='See RUNTIME_COSTS_terminal.csv and raw branch files'))
if __name__=='__main__':main()
