"""Feedback-independent predictions for the original test context under the follow-up swap protocol.
This is exploratory. Ordinary endpoints for these contexts and both new panel regimes are already known.
"""
from followup import *
cal=pd.read_csv(RES/'extra_calibration.csv')
pan=Panel('test')
rows=[]
for seed in P['seeds']:
    a,b=init(seed)
    know=pan.baselines(seed)['knowledge_cos']
    gf=torch.stack([grad_rows(v,b) for v in pan.measure((a,b))])
    for i in range(32):
        fb,cos=Design(pan,i,1).predict(seed,gf)
        for m,mode in enumerate(('raw','adjusted')):
            for j in range(32):
                row=dict(split='test',seed=seed,bal=1,k=i,j=j,measure=mode,**masks(pan,i,j),
                        fb_finite=float(fb[m,j]),data_cos=float(cos[m,j]),
                        semantic=float(pan.semantic['semantic'][i,j]),knowledge_cos=float(know[i,j]),zero=0.)
                row['overlap']=row['same_color']+row['same_icon']
                rows.append(row)
tab=pd.DataFrame(rows)
for r in cal[cal.bal==1].itertuples():
    idx=(tab.seed==r.seed)&(tab.measure==r.measure)
    tab.loc[idx,r.model+'_ols']=r.intercept+r.slope*tab.loc[idx,r.model]
assert tab.notna().all().all()
tab.to_csv(RES/'swap_forecasts.csv',index=False)
save_json('swap_locked.json',{'forecasts':sha(RES/'swap_forecasts.csv'),'script':sha(R/'replicate_swap.py')})
print('sealed',len(tab),flush=True)
rows=[];saved={}
for seed in P['seeds']:
    for i in range(32):
        d=Design(pan,i,1);arms=[]
        for name,p in [('N',d.p0),('C',d.p1)]:
            ab=d.fit(seed,p);arms.append(pan.measure(ab))
            for key,u in zip(('A','B'),ab):saved[f'{seed}_1_{i}_{name}_{key}']=u.contiguous()
        e=1e-8
        fd=(pan.measure(d.fit(seed,d.p0+e*d.dp))-pan.measure(d.fit(seed,d.p0-e*d.dp)))/(2*e)
        for m,mode in enumerate(('raw','adjusted')):
            for j in range(32):
                rows.append(dict(split='test',seed=seed,k=i,j=j,bal=1,measure=mode,
                    H_N=float(arms[0][m,j]),H_C=float(arms[1][m,j]),y=float((arms[1]-arms[0])[m,j]),fd=float(fd[m,j])))
rowsfile('results/swap_observed.csv',rows)
save_file(saved,str(RES/'swap_adapters.safetensors'))
print('measured',len(rows))
