"""Descriptive event structure and preregistered intermediate/outcome associations."""
from pathlib import Path
import json,collections
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';C=json.loads((HERE/'config.json').read_text())
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))
def main():
 src=[]
 for p in sorted((OUT/'source').glob('T*/trajectory.npz')):
  r=read(p.with_name('result.json'));d=np.load(p);src.append((r,d,p))
 write(OUT/'filtering.json',{'total_episodes':len(src),'successful_episodes':sum(r['success'] for r,_,_ in src),'source_task_distribution_before':{'T01':1.0},'note':'single source: success filtering changes state/phase and initial-condition coverage, not task proportions','episodes':[{'init':r['init'],'success':r['success'],'steps':r['steps'],'contact_fraction':float(np.mean(d['contact_count']>0)),'sampled_entropy':float(d['entropy'].mean())} for r,d,_ in src]})
 vec=[];owners=[];times=[]
 for p in sorted((OUT/'eval'/'base_single').glob('T*/trajectory.npz')):
  d=np.load(p)
  for h,t in zip(d['features'][:,-1],d['feature_steps']):vec.append(h);owners.append(p.parent.name);times.append(int(t))
 if len(vec)>8:
  x=np.asarray(vec);pca=PCA(n_components=8,random_state=C['seed']);coords=pca.fit_transform(x);km=KMeans(n_clusters=8,n_init=10,random_state=C['seed']);labels=km.fit_predict(coords)
  edges=collections.Counter();nodes=[]
  for ep in sorted(set(owners)):
   ix=[i for i,v in enumerate(owners) if v==ep]
   for a,b in zip(ix,ix[1:]):edges[(int(labels[a]),int(labels[b]))]+=1
  for n in range(8):nodes.append({'cluster':n,'windows':int(np.sum(labels==n)),'independent_episodes':len({owners[i] for i in np.where(labels==n)[0]})})
  write(OUT/'event_graph.json',{'fit':'posthoc unsupervised on baseline evaluation only; not fed into policies','pca_explained_variance':pca.explained_variance_ratio_.tolist(),'nodes':nodes,'edges':[{'from':a,'to':b,'count':v} for (a,b),v in edges.items()],'warning':'temporal association only; not causal graph; windows within an episode are not independent'})
 # Early failure readouts: held-out task, no policy modification and no future features.
 from sklearn.pipeline import make_pipeline
 from sklearn.preprocessing import StandardScaler
 from sklearn.random_projection import GaussianRandomProjection
 from sklearn.linear_model import LogisticRegression
 from sklearn.metrics import roc_auc_score,brier_score_loss
 samples=[]
 for path in sorted((OUT/'eval'/'base_single').glob('T*/trajectory.npz')):
  d=np.load(path);r=read(path.with_name('result.json'));ix=np.where(d['feature_steps']==20)[0]
  if not len(ix):continue
  features={'physics':d['proprio'][20],'entropy':d['entropy'][20],'margin':d['margin'][20]}
  for k,layer in enumerate([0,4,8,16,24,32]):features['layer'+str(layer)]=d['features'][ix[0],k]
  samples.append((r,features))
 probes=[]
 if samples:
  groups=np.array([r['task']['id'] for r,_ in samples]);y=np.array([int(not r['success']) for r,_ in samples])
  for name in samples[0][1]:
   x=np.array([f[name] for _,f in samples]);pred=np.full(len(y),np.nan)
   for group in sorted(set(groups)):
    train=groups!=group;test=~train
    if len(set(y[train]))<2:continue
    pipe=[StandardScaler()]
    if x.shape[1]>8:pipe.append(GaussianRandomProjection(n_components=8,random_state=C['seed']))
    pipe.append(LogisticRegression(C=.1,class_weight='balanced',max_iter=1000,random_state=C['seed']))
    model=make_pipeline(*pipe);model.fit(x[train],y[train]);pred[test]=model.predict_proba(x[test])[:,1]
   ok=np.isfinite(pred)
   probes.append({'feature':name,'prediction_step':20,'n':len(y),'cross_task_predictions':int(ok.sum()),'failures':int(y.sum()),'auc':float(roc_auc_score(y[ok],pred[ok])) if ok.any() and len(set(y[ok]))==2 else None,'brier':float(brier_score_loss(y[ok],pred[ok])) if ok.any() else None,'predictions':[{'task':r['task']['id'],'init':r['init'],'failure':int(yy),'score':float(pr) if np.isfinite(pr) else None} for (r,_),yy,pr in zip(samples,y,pred)]})
 write(OUT/'failure_probes.json',{'probes':probes,'scope':'posthoc leave-one-task-out diagnostic; not prospective validation or a deployed intervention','caution':'single backbone; failures and task identity may be confounded; correlated trajectories are not independent task replications'})
 base={}
 for p in (OUT/'eval'/'base_single').glob('T*/result.json'):
  r=read(p);base[(r['task']['id'],r['init'])]=int(r['success'])
 associations=[];heat=[];names=[]
 for arm in C['arms']:
  name=arm['id'];f=OUT/'models'/name/'cross_task_update.json'
  if not f.exists():continue
  metrics=read(f);deltas={}
  for p in (OUT/'eval'/(name+'_single')).glob('T*/result.json'):
   r=read(p);key=(r['task']['id'],r['init'])
   if key in base:deltas.setdefault(key[0],[]).append(int(r['success'])-base[key])
  heat.append([float(np.mean(deltas[t['id']])) if t['id'] in deltas else np.nan for t in C['tasks']]);names.append(name)
  for metric in ['predicted_nll_delta','actual_nll_delta','conditional_KL']+['hidden_layer_'+str(i) for i in [0,4,8,16,24,32]]:
   xx=[];yy=[]
   for r in metrics:
    if r['task'] not in deltas or r['task']=='T01':continue
    xx.append(r['hidden_delta_per_layer'][[0,4,8,16,24,32].index(int(metric.split('_')[-1]))] if metric.startswith('hidden') else r[metric]);yy.append(np.mean(deltas[r['task']]))
   corr,pv=spearmanr(xx,yy) if len(xx)>2 and np.std(xx)>0 and np.std(yy)>0 else (np.nan,np.nan)
   associations.append({'arm':name,'metric':metric,'n_tasks':len(xx),'spearman':float(corr) if np.isfinite(corr) else None,'p_uncorrected_exploratory':float(pv) if np.isfinite(pv) else None})
 write(OUT/'intermediate_associations.json',{'all_prespecified_candidates':associations,'warning':'single-source transfer vector; cannot identify full 24x24 transfer matrix or low-rank causal factors; correlations exploratory, no selection of best layer on this same test set'})
 if heat:
  fig,ax=plt.subplots(figsize=(15,5));im=ax.imshow(heat,cmap='RdBu',vmin=-1,vmax=1,aspect='auto');ax.set_xticks(range(24),[t['id'] for t in C['tasks']],rotation=45);ax.set_yticks(range(len(names)),names);ax.set_title('Paired change in success rate vs. frozen baseline (missing = blank)');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/'transfer_heatmap.png',dpi=180);plt.close(fig)
 print('Postprocessing complete')
if __name__=='__main__':main()
