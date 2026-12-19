"""Paired, source-blocked evaluation. No thresholds or conditions selected from outcomes."""
import numpy as np, pandas as pd, json
from pathlib import Path
base=Path(__file__).resolve().parent/'results'
def csvr(n):return pd.read_csv(base/(n+'.csv'),float_precision='round_trip')
def join(a,b,keys):
    u,v=csvr(a),csvr(b)
    q=u.merge(v,on=keys,validate='one_to_one')
    assert len(q)==len(u)==len(v)
    return q
ix=['split','seed','k','j','measure']
q=join('test_forecasts','observed_test',ix+['step','dose'])
q['bal']=0
ea=join('extra_forecasts','extra_observed_new',ix+['bal'])
eb=join('swap_forecasts','swap_observed',ix+['bal'])
e=pd.concat([ea,eb],ignore_index=True)
e['step']=16;e['dose']=1.
e['self_pair']=(e.k==e.j).astype(int)
data=pd.concat([q,e],ignore_index=True)
assert (data.k==data.j).equals(data.self_pair==1)
pred=['zero','dev_mean','semantic_ols','question_ols','knowledge_cos_ols','data_cos_ols','projection_ols','overlap_ols','teacher_words_ols','fb_local','fb_finite','fb_finite_ols']
groups=['split','bal','step','dose','measure']
B=np.random.default_rng(991).integers(0,32,(5000,32))
def ci(g,v):
    a=pd.Series(v,index=g.index).groupby(g.k).mean().values
    return np.quantile(a[B].mean(1),[.025,.975])
def corr(x,y):return np.corrcoef(x,y)[0,1] if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
def metrics(g,model):
    x=g[model].to_numpy();y=g.y.to_numpy()
    sign=x*y>0
    mae=abs(x-y)
    return dict(n=len(y),zero=abs(y).mean(),mae=mae.mean(),gain=1-mae.mean()/abs(y).mean(),magnitude_mae=abs(abs(x)-abs(y)).mean(),
            r=corr(x,y),fraction_positive=y[y>0].size/len(y),hit=sign.mean() if model!='zero' else np.nan,
            balanced_hit=.5*(sign[y>0].mean()+sign[y<0].mean()) if model!='zero' else np.nan,
            abs_prediction=abs(x).mean(),abs_r=corr(abs(x),abs(y)))
rs=[];unc=[];rel=[];diag=[];channels=[];native=[]
for key,g0 in data.groupby(groups):
    keydata=dict(zip(groups,key))
    g=g0[g0.self_pair==0];assert len(g)==1984
    selfread=g0[g0.self_pair==1].y
    diag.append(dict(**keydata,mean=selfread.mean(),mean_abs=selfread.abs().mean(),n_positive=sum(selfread>0),n=len(selfread)))
    for name in ['knowledge_cos','data_cos','semantic']:
        native.append(dict(**keydata,predictor=name,sign=(g[name]*g.y>0).mean(),r=g[name].corr(g.y)))
    for model in pred:
        if g[model].isna().all():continue
        assert np.isfinite(g[model]).all()
        for seed,sub in [('both',g),('7219',g[g.seed==7219]),('7220',g[g.seed==7220])]:
            rs.append(dict(**keydata,seed=seed,model=model,**metrics(sub,model)))
    for name in ('fb_finite','fb_finite_ols'):
        for ref in ['zero','semantic_ols','knowledge_cos_ols','data_cos_ols','overlap_ols']:
            delta=abs(g[name]-g.y)-abs(g[ref]-g.y)
            lo,hi=ci(g,delta)
            unc.append(dict(**keydata,model=name,reference=ref,delta_mae=delta.mean(),low=lo,high=hi))
    for attr,tags in [('answer',['neither','icon','color','both']),('context',['neither','town','place'])]:
        code=(g.same_color*2+g.same_icon) if attr=='answer' else g.same_town+2*g.same_place
        for i,sub in g.groupby(code):
            rel.append(dict(**keydata,attribute=attr,level=tags[i],n=len(sub),mean=sub.y.mean(),mean_abs=sub.y.abs().mean(),
                        positive=(sub.y>0).mean(),mae_fb=abs(sub.fb_finite-sub.y).mean()))
    if keydata['split']=='test' and not keydata['bal']:
        ch=g.fb_color;ic=g.fb_symbol;tr=g.y-g.fb_finite;ke=g.fb_finite-g.fb_local
        channels.append(dict(**keydata,color_mae=ch.abs().mean(),icon_mae=ic.abs().mean(),opposite=(ch*ic<0).mean(),
            train=tr.abs().mean(),kernel=ke.abs().mean(),total=abs(g.y-g.fb_local).mean(),
            add_residual=(g.fb_finite-ch-ic).abs().max()))
for nm,rows in [('metrics',rs),('paired_intervals',unc),('true_label_relations',rel),('acquisition',diag),('channels',channels),('native_signs',native)]:
    pd.DataFrame(rows).to_csv(base/(nm+'.csv'),index=False)
keep=data[(data.step==16)&(data.dose==1)].copy()
keep.to_csv(base/'all_16step_full.csv',index=False)
for (split,bal,mode),g in keep.groupby(['split','bal','measure']):
    for k in ['fb_finite','y']:
        x=g.pivot_table(index='k',columns='j',values=k)
        assert x.shape==(32,32)
        x.to_csv(base/f'matrix_{split}_{bal}_{mode}_{k}.csv')
checks=pd.concat([csvr('checks_extended_'+s) for s in ('dev','test')])
print('Independent checks')
for c in ['fd5','fd6','fd7','fd8']:print(c,(checks[c]-checks.ad).abs().max(),(checks[c]-checks.ad).abs().mean())
print('Extra full-dose FD worst',abs(e.fb_finite-e.fd).max())
print('Tree and stock optimizer',checks.tree_difference.abs().max(),checks.neutral_difference.abs().max())
print('16 step paired test')
print(pd.DataFrame(rs).query('step==16 and dose==1 and seed=="both" and model in ["fb_finite","data_cos_ols","fb_finite_ols"]')[['split','bal','measure','model','zero','mae','hit','balanced_hit','r','gain']].round(4).to_string(index=False))
print(pd.DataFrame(unc).query('step==16 and dose==1 and reference in ["zero","data_cos_ols"] and (model=="fb_finite" or reference!="zero")')[['split','bal','measure','model','reference','delta_mae','low','high']].round(5).to_string(index=False))
