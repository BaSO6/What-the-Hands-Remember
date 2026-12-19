"""CPU DEV diagnostic. One decision per complete world at the original offline times."""
import argparse, csv, time
from collections import Counter, defaultdict
import numpy as np
from sklearn.decomposition import PCA
import torch
from torch import nn
from deployment_audit_v3 import Path, ROOT, OLD, atomic_json, table
from response_grid_analysis_v2 import ridge
torch.set_num_threads(1)
MODELS=['M0','M1','M2','M3','M4','M5','M6','T']
def main(dest):
    rows=list(csv.DictReader((dest/'candidates.csv').open()));f=np.load(dest/'features.npz')
    take=np.array([r['complete']=='1' for r in rows])
    x=f['x'][take];teacher=f['teacher'][take];rows=[r for r,k in zip(rows,take) if k]
    s=x[:,:-3];pulse=x[:,-3:]/.1
    y=np.array([int(r['utility']) for r in rows],float);gain=np.array([int(r['gain']) for r in rows])
    task=np.array([int(r['task']) for r in rows]);world=np.array([r['world'] for r in rows]);cut=np.array([int(r['cut']) for r in rows]);arm=np.array([r['arm'] for r in rows]);cohort=np.array([r['cohort'] for r in rows]);null=np.linalg.norm(pulse,axis=1)==0
    ids=np.arange(len(y));split=lambda idx: [(idx[task[idx]!=k],idx[task[idx]==k]) for k in np.unique(task[idx])]
    def weight(idx):
        c=Counter(world[idx]);w=np.array([1/c[v] for v in world[idx]]);return w/w.mean()
    def basis(a,b,even):
        mu=s[a].mean(0);sd=s[a].std(0);sd[sd<1e-12]=1
        sa=(s[a]-mu)/sd;sb=np.clip((s[b]-mu)/sd,sa.min(0),sa.max(0))
        pca=PCA(n_components=4,svd_solver='full').fit(sa)
        def phi(u,idx):
            z=np.c_[np.ones(len(idx)),pca.transform(u)]
            e=pulse[idx];e=np.c_[e,(e**2).sum(1)] if even else e
            return (z[:,:,None]*e[:,None,:]).reshape(len(idx),-1)
        return phi(sa,a),phi(sb,b)
    def student(a,b,model):
        signal=teacher[:,:7] if model=='M3' else teacher[:,21:28]
        valid=a[np.isfinite(signal[a]).all(1)]
        if len(valid)<5:return np.zeros((len(b),7))
        u,v=basis(valid,b,model!='M3');label=signal[valid]
        if model=='M5':label=label[np.random.default_rng(38127).permutation(len(valid))]
        pred=ridge(u,label,v,weight(valid),intercept=False)[0];bound=2 if model=='M3' else .30
        pred[null[b]]=0;return np.clip(pred,-bound,bound)
    def neural(a,b,aux,width):
        u,v=basis(a,b,True);mu=u.mean(0);sd=u.std(0);sd[sd<1e-8]=1
        u=(u-mu)/sd;v=np.clip((v-mu)/sd,u.min(0),u.max(0))
        tensor=lambda z:torch.as_tensor(z,dtype=torch.float32)
        torch.manual_seed(61121);net=nn.Sequential(nn.Linear(u.shape[1],width),nn.Tanh(),nn.Linear(width,8))
        opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.02)
        target=teacher[a,21:28];mask=np.isfinite(target).all(1)
        scale=np.maximum(np.nanstd(target,axis=0),.001);resp=tensor(np.nan_to_num(target/scale))
        ta=tensor(u);labels=tensor(y[a]);w=tensor(weight(a));maskw=w*tensor(mask)
        for _ in range(45):
            out=net(ta);loss=((out[:,0]-labels).square()*w).mean()
            if aux:loss=loss+.15*((out[:,1:]-resp).square().mean(1)*maskw).sum()/maskw.sum().clamp_min(1)
            opt.zero_grad();loss.backward();opt.step()
        return net(tensor(v)).detach().numpy()[:,0]
    def fit(a,b,model,width=8):
        if model in ('M2','M6'):pred=neural(a,b,model=='M6',width)
        elif model=='M1':
            u,v=basis(a,b,True);pred=ridge(u,y[a],v,weight(a),intercept=False)[0]
        else:
            u=x[a].copy();v=x[b].copy();u[:,-3:]*=10;v[:,-3:]*=10
            if model in ('M3','M4','M5'):
                inner=np.zeros((len(y),7))
                for train,val in split(a): inner[val]=student(train,val,model)
                u=np.c_[u,inner[a]];v=np.c_[v,student(a,b,model)]
            if model=='T':
                # Privileged teacher: first physical response and measured J3. Training-only imputation.
                t=teacher[:,21:];mu=np.nan_to_num(np.nanmean(t[a],axis=0));u=np.c_[u,np.where(np.isfinite(t[a]),t[a],mu),np.isfinite(t[a,0])];v=np.c_[v,np.where(np.isfinite(t[b]),t[b],mu),np.isfinite(t[b,0])]
            pred=ridge(u,y[a],v,weight(a))[0]
        pred[null[b]]=0;return np.clip(pred,-2,1)
    def choices(idx,score,threshold):
        chosen={}
        for ep in sorted(set(world[idx])):
            g=idx[world[idx]==ep];selected=None
            for t in sorted(set(cut[g])):
                cand=g[(cut[g]==t)&~null[g]];cand=sorted(cand,key=lambda i:arm[i])
                if cand:
                    i=max(cand,key=lambda j:score[j])
                    if score[i]>threshold:selected=i;break
            chosen[ep]=selected
        return chosen
    worlds_out=[];rank=[];meta=[];start=time.monotonic()
    for tr,te in split(ids):
        for model in MODELS:
            ts=time.monotonic();options=[]
            for width in ([8,16] if model in ('M2','M6') else [8]):
                valpred=np.zeros(len(y))
                for a,b in split(tr):valpred[b]=fit(a,b,model,width)
                for threshold in [0.,.025,.1,.25,2.]:
                    picks=choices(tr,valpred,threshold)
                    utility=sum(y[i] for i in picks.values() if i is not None);edits=sum(i is not None for i in picks.values())
                    options.append((utility,-edits,threshold,-width))
            _,_,threshold,negwidth=max(options);width=-negwidth
            pred=np.zeros(len(y));pred[te]=fit(tr,te,model,width)
            for ep,i in choices(te,pred,threshold).items():
                j=next(j for j in te if world[j]==ep);g=int(gain[i]) if i is not None else 0
                worlds_out.append(dict(method=model,world=ep,task=int(task[j]),cohort=cohort[j],cut=int(cut[i]) if i is not None else '',arm=arm[i] if i is not None else 'noop',R=int(g>0),H=int(g<0),net=g,utility=g if g>=0 else -2,edit=int(i is not None),success=int(rows[j]['noop_success'])+g))
            for i in te:
                group=te[(world[te]==world[i])&(cut[te]==cut[i])]
                rank.append(dict(method=model,world=world[i],task=int(task[i]),cut=cut[i],arm=arm[i],estimate=pred[i],utility=y[i],rank=1+sum(pred[group]>pred[i]),regret=max(0,y[group].max())-y[i]))
            meta.append(dict(task=int(task[te[0]]),method=model,width=width if model in ('M2','M6') else None,value_slopes_df=8 if model not in ('M2','M6') else None,network_parameters=(20+1)*width+(width+1)*8 if model in ('M2','M6') else None,epochs=45 if model in ('M2','M6') else None,threshold=threshold,inner_configurations=len(options),fit_seconds=time.monotonic()-ts))
        print('COMPLETE_FOLD',task[te[0]],flush=True)
    base={r['world']:r for r in worlds_out if r['method']=='M1'}
    for r in worlds_out:
        r['paired_net_minus_M1']=r['net']-base[r['world']]['net'];r['paired_utility_minus_M1']=r['utility']-base[r['world']]['utility']
    summary=[]
    for m in MODELS:
        group=[r for r in worlds_out if r['method']==m]
        for by,field,values in [('all',None,[None]),('task','task',sorted(set(task))),('cohort','cohort',sorted(set(cohort)))]:
            for val in values:
                g=[r for r in group if field is None or r[field]==val]
                rr=dict(method=m,by=by,value=val,worlds=len(g),**{k:sum(r[k] for r in g) for k in ['R','H','net','utility','edit','paired_net_minus_M1','paired_utility_minus_M1']})
                tasks=set(r['task'] for r in g);macro=np.array([np.mean([r['paired_net_minus_M1'] for r in g if r['task']==t]) for t in sorted(tasks)])
                rr['intervention_rate']=rr['edit']/len(g);rr['task_macro_paired_net']=macro.mean();rr['success_rate']=np.mean([r['success'] for r in g])
                boot=np.random.default_rng(984).choice(macro,(5000,len(macro))).mean(1);rr['dev_ci_low'],rr['dev_ci_high']=np.quantile(boot,[.025,.975]);summary.append(rr)
    table(dest/'MODEL_COMPARISON_BY_TASK.csv',summary);table(dest/'SELECTOR_PER_WORLD.csv',worlds_out);table(dest/'candidate_ranks.csv',rank)
    atomic_json(dest/'model_metadata.json',dict(folds=meta,elapsed_s=time.monotonic()-start,rows=len(y),worlds=len(set(world)),tasks=len(set(task)),notes='Exploratory complete-world common support, privileged menu/offline clock. Nominal maximum one edit. Task bootstrap descriptive, folds share training sets. Task-scoped base init kept within outer/inner groups. M2 and M6 share hidden network, dormant auxiliary outputs in M2. CPU time includes inner folds. Empirical abstention selected using only inner tasks.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);main(p.parse_args().dest)
