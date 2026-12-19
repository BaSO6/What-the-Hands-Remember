"""Descriptive matched contrasts: every saved 16-step adapter, every candidate answer and target."""
from followup import *
alias={k:v.double() for k,v in load_file(str(W/'cache_alias.safetensors')).items()}
Bidx=np.random.default_rng(991).integers(0,32,size=(5000,32))
def boot(a):
    assert a.shape==(32,)
    return np.quantile(a[Bidx].mean(1),[.025,.975]).tolist()
def report(layer,keys,group,reference,source,out):
    v=layer.groupby(['k','seed',group],sort=True).v.mean().unstack(group)
    m=v.groupby('k').mean()
    for c in m.columns:
        change=m[c]-m[reference]
        low,high=boot(change.to_numpy())
        out.append(dict(**keys,variable=group,level=c,reference=reference,mean_abs=m[c].mean(),
                ratio=m[c].mean()/m[reference].mean(),difference=change.mean(),ci_low=low,ci_high=high,
                n_sources_increase=(change>0).sum(),seed7219=v.xs(7219,level=1)[c].mean(),seed7220=v.xs(7220,level=1)[c].mean()))
records=[];matched=[];array={}
for split in ['dev','test','new']:
    pan=Panel(split)
    for bal in [0,1]:
        file='swap_adapters.safetensors' if (split,bal)==('test',1) else (f'extra_adapters_{split}.safetensors' if bal or split=='new' else f'adapters_{split}.safetensors')
        params=load_file(str(RES/file))
        vals=[]
        for seed in P['seeds']:
            for i in range(32):
                key=f'{seed}_{bal}_{i}' if (bal or split=='new') else f'{seed}_{i}'
                pair=[]
                for tag in ['N','C']:
                    ab=tuple(params[f'{key}_{tag}_{k}'] for k in ['A','B'])
                    orig=scores(pan.probe,ab,2)
                    alt=scores((alias[split+'_probe_x'],alias[split+'_probe_h']),ab,2)
                    ctrl=scores(pan.ctl,ab,2).mean(0)
                    pair.append(torch.stack([orig,orig-ctrl,alt,alt-ctrl]))
                diff=pair[1]-pair[0]
                vals.append(diff.numpy())
                src=pan.facts[i]['code']
                codes=np.arange(16)
                m=np.array([int(x//4==src//4)*2+int(x%4==src%4) for x in codes])
                for j in range(32):
                    if i==j:continue
                    rel='town' if pan.facts[i]['town']==pan.facts[j]['town'] else ('place' if pan.facts[i]['place']==pan.facts[j]['place'] else 'neither')
                    for idx,probe in enumerate(('raw','adjusted','alias_raw','alias_adjusted')):
                        ar=diff[idx,j].abs().numpy()
                        records.append(dict(split=split,bal=bal,seed=seed,k=i,j=j,probe=probe,context=rel,
                            true_effect=float(diff[idx,j,pan.facts[j]['code']]),v=ar.mean(),
                            **{s:ar[m==n].mean() for n,s in enumerate(['none','icon','color','both'])}))
        array[split+str(bal)]=np.stack(vals).reshape(2,32,4,32,16)
np.savez_compressed(RES/'all_candidate_contrasts.npz',**array)
df=pd.DataFrame(records)
df.to_csv(RES/'context_contrasts.csv',index=False)
for (split,bal,probe),g in df.groupby(['split','bal','probe']):
    k=dict(split=split,bal=bal,probe=probe)
    report(g,k,'context','neither',None,matched)
    q=g.melt(id_vars=['k','seed','j'],value_vars=['none','icon','color','both'],var_name='words',value_name='z')
    report(q.rename(columns={'z':'v'}),k,'words','none',None,matched)
rowsfile('results/matched_summary.csv',matched)
out=pd.DataFrame(matched)
print(out.query("bal==1 and probe in ['adjusted','alias_adjusted'] and variable=='context'")[['split','probe','level','mean_abs','ratio','difference','ci_low','ci_high','n_sources_increase']].round(5).to_string(index=False))
