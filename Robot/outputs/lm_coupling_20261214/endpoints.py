from core import *
import pandas as pd,sys
split=sys.argv[1]
assert split in ('dev','test')
lock=read('predictions_locked.json')
for key,h in lock.items():assert sha((W/'cache.safetensors') if key=='feature_sha256' else R/key)==h
if split=='test':
    for key,h in read('forecasts_locked.json').items():assert sha(R/key)==h
pan=Panel(split)
pr=pd.read_csv(RES/'predictions.csv',float_precision='round_trip')
pr=pr[pr.split==split].set_index(['seed','k','step','dose','measure','j']).sort_index()
start=time.time();rows=[];checks=[];saved={}
for seed in P['seeds']:
    for i in range(len(pan.facts)):
        pn=pan.n0[i]
        delta=pan.n1[i]-pn
        fn=lambda t:train_endpoint(pan,i,seed,pn+t*delta)
        z,state=train_endpoint(pan,i,seed,pn,True)
        fd={}
        for e in P['fd']:
            plus=fn(e)[0];minus=fn(-e)[0]
            fd[e]={s:(plus[s]-minus[s])/(2*e) for s in P['budgets']}
        for dose in P['mix']:
            measured,adapters=train_endpoint(pan,i,seed,pn+dose*delta,dose==1)
            if dose==1:
                for k,st in [('N',state),('C',adapters)]:
                    for nm,m in zip(['A','B'],st[16]):
                        saved[f'{seed}_{i}_{k}_{nm}']=m.contiguous()
            for s in P['budgets']:
                for row,mode in enumerate(('raw','adjusted')):
                    ref=pr.loc[(seed,i,s,dose,mode)]
                    assert list(ref.index)==list(range(32))
                    obs=measured[s][row]-z[s][row]
                    nerr=np.max(np.abs(z[s][row].numpy()-ref.neutral.to_numpy()))
                    assert nerr<1e-8,nerr
                    for j in range(32):
                        attrs=dict(split=split,seed=seed,k=i,j=j,step=s,dose=dose,measure=mode)
                        rows.append(dict(**attrs,y=float(obs[j]),H_N=float(z[s][row,j]),H_mix=float(measured[s][row,j])))
                        if dose==1:
                            v=float(ref.fb_finite.iloc[j])
                            checks.append(dict(**attrs,ad=v,fd5=float(fd[1e-5][s][row,j]),fd6=float(fd[1e-6][s][row,j]),
                                    neutral_difference=float(z[s][row,j])-float(ref.neutral.iloc[j]),
                                    tree_difference=v-float(ref.direct.iloc[j])))
        if i%8==0:print(split,seed,i,round(time.time()-start,1),flush=True)
rowsfile('results/observed_'+split+'.csv',rows)
rowsfile('results/checks_'+split+'.csv',checks)
save_file(saved,str(RES/('adapters_'+split+'.safetensors')))
print(len(rows),'measured responses',round(time.time()-start,1))
