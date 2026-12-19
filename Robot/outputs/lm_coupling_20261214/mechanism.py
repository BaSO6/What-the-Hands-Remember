"""Exploratory internal geometry. Covariates do not use trained parameters.
Rank correlations are within each source, so overall dose and source strength are fixed.
"""
from followup import *
from scipy.stats import rankdata
alias={k:v.double() for k,v in load_file(str(W/'cache_alias.safetensors')).items()}
data=pd.read_csv(RES/'context_contrasts.csv')
b=np.random.default_rng(991).integers(0,32,(5000,32))
result=[];allpairs=[];levels=[];extra=[]
def weights(x):
    return .5*x[...,0]+.125*x[...,1:].sum(-1)
for split in ['test','new','dev']:
    pan=Panel(split)
    a=feature('anchor_train')[0].reshape(8,2,5,-1).mean(1).repeat_interleave(4,0)
    x=pan.train[0].reshape(32,2,5,-1).mean(1)-a
    for idx,probe in enumerate(('adjusted','alias_adjusted')):
        h=pan.probe[0] if not idx else alias[split+'_probe_x']
        q=h.reshape(32,2,5,-1).mean(1)-pan.ctl[0].mean(0)
        dot=torch.einsum('icd,jcd->ijc',x,q)
        cos=dot/(x.norm(dim=-1)[:,None,:]*q.norm(dim=-1)[None,:,:])
        df=data.query('split==@split and bal==1 and probe==@probe').groupby(['k','j','context'],as_index=False).v.mean().sort_values(['k','j'])
        values={'abs_dot':weights(dot.abs()).numpy(),'abs_cos':weights(cos.abs()).numpy(),'signed_cos':weights(cos).numpy(),
            'semantic':pan.semantic['semantic'].numpy(),'question':pan.semantic['question'].numpy()}
        for name,arr in values.items():
            df[name]=arr[df.k,df.j]
        allpairs.append(df.assign(split=split,probe=probe))
        for name in values:
            rho=[]
            for i,u in df.groupby('k'):
                assert len(u)==31
                rho.append(np.corrcoef(rankdata(u[name]),rankdata(u.v))[0,1])
            rho=np.array(rho)
            lo,hi=np.quantile(rho[b].mean(1),[.025,.975])
            result.append(dict(split=split,probe=probe,predictor=name,mean_rho=rho.mean(),lo=lo,hi=hi,positive=sum(rho>0)))
        for rel,u in df.groupby('context'):
            levels.append(dict(split=split,probe=probe,relation=rel,**u[['v']+list(values)].mean().to_dict()))
        # Within the same source and context type, remove both group means and use Pearson.
        r=df[['v']+list(values)]-df.groupby(['k','context'])[['v']+list(values)].transform('mean')
        extra.append(dict(split=split,probe=probe,**{name:r.v.corr(r[name]) for name in values}))
pd.concat(allpairs).to_csv(RES/'paired_geometry.csv',index=False)
for nm,arr in [('mechanism_ranks',result),('mechanism_level',levels),('mechanism_residual',extra)]:
    pd.DataFrame(arr).to_csv(RES/(nm+'.csv'),index=False)
print(pd.DataFrame(result).query('split!="dev" and probe=="adjusted"').round(3).to_string(index=False))
print(pd.DataFrame(levels).query('split!="dev" and probe=="adjusted"').round(4).to_string(index=False))
print(pd.DataFrame(extra).round(3).to_string(index=False))
