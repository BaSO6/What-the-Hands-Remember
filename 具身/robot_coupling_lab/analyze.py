"""Aggregate completed episodes; E03 probes, E09 selection, E11 descriptive graph."""
import argparse,json,collections
from pathlib import Path
import numpy as np
from runtime import ROOT,write_json,source_hashes

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--development',default='dev_baseline_v1');args=ap.parse_args()
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise ValueError('Analysis runs are immutable; use new id')
    episodes=[]
    for source in args.sources.split(','):
        for p in sorted((ROOT/'runs'/source).glob('task*/result.json')):
            r=json.loads(p.read_text())
            if r['valid_episode']:
                episodes.append((r,np.load(p.parent/'trajectory.npz'),str(p.relative_to(ROOT))))
    task_counts=collections.defaultdict(lambda:[0,0])
    for r,d,p in episodes:task_counts[r['task_id']][0]+=1;task_counts[r['task_id']][1]+=int(r['success'])
    tasks=sorted(task_counts);counts=np.array([task_counts[t][0] for t in tasks]);successes=np.array([task_counts[t][1] for t in tasks])
    rho=counts/counts.sum();kept=successes/max(1,successes.sum())
    filtering={'tasks':tasks,'episodes':counts,'successes':successes,'original_task_distribution':rho,
        'success_filtered_task_distribution':kept,'total_variation':float(.5*np.abs(rho-kept).sum()),
        'scope':'empirical filtering of this sample; not multiround learning evidence'}
    write_json(out/'selection_distribution.json',filtering)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.random_projection import GaussianRandomProjection
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,brier_score_loss,balanced_accuracy_score
    def row(r,d):
        idx=np.where(d['feature_steps']==20)[0]
        if not len(idx):return None
        result={'physics':d['proprio'][20].astype(float),'entropy':d['entropy_full_vocab'][20].astype(float)}
        for j,layer in enumerate(d['hidden_layers']):result[f'layer{layer}']=d['features'][idx[0],j].astype(float)
        return result
    samples=[(r,row(r,d),p) for r,d,p in episodes if row(r,d) is not None and r['task_id']<6]
    dev=[]
    for p in sorted((ROOT/'runs'/args.development).glob('task*/result.json')):
        r=json.loads(p.read_text())
        if r['valid_episode']:
            features=row(r,np.load(p.parent/'trajectory.npz'))
            if features is not None:dev.append((r,features,str(p.relative_to(ROOT))))
    probes=[]
    for name in samples[0][1] if samples else []:
        x=np.array([v[1][name] for v in samples]);y=np.array([int(not v[0]['success']) for v in samples]);groups=np.array([v[0]['task_id'] for v in samples])
        def model():
            steps=[StandardScaler()]
            if x.shape[1]>8:steps.append(GaussianRandomProjection(n_components=8,random_state=20261108))
            steps.append(LogisticRegression(C=.1,class_weight='balanced',max_iter=1000,random_state=20261108))
            return make_pipeline(*steps)
        prediction=np.full(len(y),np.nan)
        for group in np.unique(groups):
            train=groups!=group;test=~train
            if len(np.unique(y[train]))<2:continue
            m=model();m.fit(x[train],y[train]);prediction[test]=m.predict_proba(x[test])[:,1]
        ok=np.isfinite(prediction);record={'features':name,'prediction_time':20,'n':len(y),'failure_count':int(y.sum()),
            'leave_one_task_out_coverage':int(ok.sum()),'raw_features':x.shape[1],'max_projected_dimensions':8}
        if ok.any():
            record['brier']=float(brier_score_loss(y[ok],prediction[ok]));record['auc']=float(roc_auc_score(y[ok],prediction[ok])) if len(set(y[ok]))==2 else None
        if len(set(y))==2 and dev:
            m=model();m.fit(x,y);dp=m.predict_proba(np.array([v[1][name] for v in dev]))[:,1]
            record['development_predictions']=[{'episode':v[2],'failure_probability':float(pr),'failure':int(not v[0]['success'])} for v,pr in zip(dev,dp)]
        probes.append(record)
    write_json(out/'probes.json',{'results':probes,'limits':['small sample','exploratory uncalibrated probes','no new mechanism claim','layer0 last-token representation can be constant']})
    # Post-hoc graph: fit unsupervised clusters to training hidden vectors only.
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    vectors=[];owners=[];steps=[]
    for ei,(r,d,p) in enumerate(episodes):
        if r['task_id']>=6:continue
        j=list(d['hidden_layers']).index(32)
        for h,step in zip(d['features'][:,j],d['feature_steps']):vectors.append(h.astype(float));owners.append(ei);steps.append(int(step))
    x=np.asarray(vectors);coords=PCA(n_components=min(8,len(x)-1),random_state=20261108).fit_transform(x)
    km=KMeans(n_clusters=min(6,len(x)),n_init=10,random_state=20261108);labels=km.fit_predict(coords)
    edges=collections.Counter();segments=[]
    for ei in sorted(set(owners)):
        indexes=np.where(np.array(owners)==ei)[0];seq=labels[indexes].copy()
        # An event change requires the candidate cluster at two consecutive recorded times.
        current=int(seq[0]);start=steps[indexes[0]];pending=None
        for ix,label in zip(indexes[1:],seq[1:]):
            label=int(label)
            if label!=current and pending==label:
                end=steps[ix]-5;segments.append({'episode':episodes[ei][2],'cluster':current,'start':start,'end':end})
                edges[(current,label)]+=1;current=label;start=end;pending=None
            else:pending=label if label!=current else None
        segments.append({'episode':episodes[ei][2],'cluster':current,'start':start,'end':steps[indexes[-1]]})
    nodes=[]
    for node in range(km.n_clusters):
        ix=np.where(labels==node)[0];epids=sorted(set(owners[i] for i in ix))
        nodes.append({'id':node,'windows':len(ix),'episodes':len(epids),
            'eventual_failure_episode_fraction':float(np.mean([not episodes[i][0]['success'] for i in epids]))})
    graph={'nodes':nodes,'edges':[{'source':a,'target':b,'count':n} for (a,b),n in edges.items()],
        'segments':segments,'definition':'post-hoc latent clustering with two-window persistence',
        'limits':['association graph, not causal attribution','not a planning controller','cluster ids have no automatic physical meaning']}
    write_json(out/'event_graph.json',graph)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].bar(np.array(tasks)-.18,rho,.36,label='Before filtering');axs[0].bar(np.array(tasks)+.18,kept,.36,label='Success-only')
    axs[0].set(xlabel='Task ID',ylabel='Fraction of episodes',title='Selection changes experience distribution');axs[0].legend()
    angles=np.arange(len(nodes))*2*np.pi/len(nodes);pos=np.c_[np.cos(angles),np.sin(angles)]
    for (a,b),n in edges.items():
        axs[1].annotate('',xy=pos[b]*.85,xytext=pos[a]*.85,arrowprops={'arrowstyle':'->','alpha':.4,'lw':min(3,.3+n/20),'connectionstyle':'arc3,rad=0.12'})
    scatter=axs[1].scatter(pos[:,0],pos[:,1],s=[100+n['windows']*2 for n in nodes],c=[n['eventual_failure_episode_fraction'] for n in nodes],vmin=0,vmax=1,cmap='coolwarm')
    for n in nodes:axs[1].text(*pos[n['id']],str(n['id']),ha='center',va='center')
    axs[1].set_title('Descriptive event graph (not causal)');axs[1].axis('off');fig.colorbar(scatter,ax=axs[1],label='Episode failure fraction')
    fig.tight_layout();fig.savefig(out/'selection_and_graph.png',dpi=160);plt.close(fig)
    write_json(out/'summary.json',{'episodes':len(episodes),'successes':sum(r['success'] for r,d,p in episodes),
        'tasks':dict(task_counts),'code_sha256':source_hashes(),'experiment_ids':['E03','E09','E11'],
        'status':'completed_exploratory_analysis','not_completed':['multibackbone comparison','multiround training','causal graph validation']})

if __name__=='__main__':main()
