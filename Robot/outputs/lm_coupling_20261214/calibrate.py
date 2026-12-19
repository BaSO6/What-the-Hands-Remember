"""No test outcomes are read here. Univariate OLS per fixed stratum, with intercept."""
from core import *
import pandas as pd
KEY=['split','seed','k','j','step','dose','measure']
A=pd.read_csv(RES/'predictions.csv',float_precision='round_trip')
A['overlap']=A.same_color+A.same_icon
# Supplemental baseline using only the two marginal probabilities of target answer words on the teacher.
teacher=read('results/trees.json')
shift={}
for group in ('dev','test'):
    for i,src in enumerate(D[group]):
        t=teacher[src['id']]; diff=np.array(t['C'])-np.array(t['N'])
        for j,tgt in enumerate(D[group]):
            a,b=divmod(tgt['code'],4)
            shift[(group,i,j)]=diff.sum(1)[a]+diff.sum(0)[b]
A['teacher_words']=[shift[(s,k,j)] for s,k,j in zip(A.split,A.k,A.j)]
dev=A[A.split=='dev'].merge(pd.read_csv(RES/'observed_dev.csv',float_precision='round_trip'),on=KEY,validate='1:1')
test=A[A.split=='test'].copy()
test['zero']=0.
models=['semantic','question','knowledge_cos','data_cos','projection','overlap','teacher_words','fb_finite']
coef=[]
for (seed,step,dose,mode),d in dev[dev.self_pair==0].groupby(['seed','step','dose','measure']):
    assert len(d)==992
    testmask=(test.seed==seed)&(test.step==step)&(test.dose==dose)&(test.measure==mode)
    assert testmask.sum()==1024
    y=d.y.to_numpy()
    test.loc[testmask,'dev_mean']=y.mean()
    for model in models:
        X=np.column_stack((np.ones(len(d)),d[model]))
        b,m=np.linalg.lstsq(X,y,rcond=None)[0]
        test.loc[testmask,model+'_ols']=b+m*test.loc[testmask,model]
        coef.append(dict(seed=seed,step=step,dose=dose,measure=mode,model=model,intercept=b,slope=m))
assert test.notna().all().all()
test.to_csv(RES/'test_forecasts.csv',index=False)
rowsfile('results/calibration.csv',coef)
files=[R/'calibrate.py',R/'endpoints.py',R/'predictions_locked.json',RES/'observed_dev.csv',RES/'test_forecasts.csv',RES/'calibration.csv']
save_json('forecasts_locked.json',{str(f.relative_to(R)):sha(f) for f in files})
print('sealed test forecasts',len(test),'stratum fits',len(coef))
