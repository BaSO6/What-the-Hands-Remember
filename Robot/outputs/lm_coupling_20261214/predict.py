from core import *
start=time.time()
pred=[];teachers=[];trees={}
for split in ('dev','test'):
    pan=Panel(split)
    for i,src in enumerate(pan.facts):
        u,v=pan.n0[i],pan.n1[i]
        idx=src['code']
        teachers.append(dict(split=split,k=i,code=idx,pN=float(u.flatten()[idx]),pC=float(v.flatten()[idx]),tv=float((v-u).abs().sum()/2)))
        trees[src['id']]={'N':u.tolist(),'C':v.tolist()}
    for seed in P['seeds']:
        base=pan.baselines(seed)
        for i,src in enumerate(pan.facts):
            p=predictions(pan,i,seed)
            for (s,dose),d in p.items():
                for row,measure in enumerate(['raw','adjusted']):
                    for j,tgt in enumerate(pan.facts):
                        pred.append(dict(split=split,seed=seed,k=i,j=j,step=s,dose=dose,measure=measure,
                            self_pair=int(i==j),same_town=int(src['town']==tgt['town']),same_place=int(src['place']==tgt['place']),
                            same_color=int(src['code']//4==tgt['code']//4),same_icon=int(src['code']%4==tgt['code']%4),
                            semantic=float(pan.semantic['semantic'][i,j]),question=float(pan.semantic['question'][i,j]),
                            knowledge_cos=float(base['knowledge_cos'][i,j]),data_cos=float(base['data_cos'][row,i,j]),
                            projection=float(base['projection'][row,i,j])*dose,**{k:float(t[row,j]) for k,t in d.items()}))
            if i%8==0:print(split,seed,i,round(time.time()-start,1),flush=True)
print(len(pred),'raw predictions',flush=True)
rowsfile('results/predictions.csv',pred)
rowsfile('results/teacher.csv',teachers)
save_json('results/trees.json',trees)
lock={str(p.relative_to(R)):sha(p) for p in [R/'design_locked.sha256',R/'predict.py',R/'core.py',R/'cache.py',RES/'predictions.csv',RES/'teacher.csv',RES/'trees.json']}
lock['feature_sha256']=sha(W/'cache.safetensors')
save_json('predictions_locked.json',lock)
print('locked',time.time()-start)
