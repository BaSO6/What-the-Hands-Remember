"""Secondary exact-answer check. Argmax over all 16 restricted joint probabilities for each probe."""
from followup import *
rows=[];allrows=[]
with torch.inference_mode():
 for split in ['test','new']:
    pan=Panel(split)
    for bal in [0,1]:
        file='swap_adapters.safetensors' if (split,bal)==('test',1) else (f'extra_adapters_{split}.safetensors' if bal or split=='new' else f'adapters_{split}.safetensors')
        params=load_file(str(RES/file))
        for seed in P['seeds']:
            for i in range(32):
                key=f'{seed}_{bal}_{i}' if (bal or split=='new') else f'{seed}_{i}'
                zz=[]
                for tag in ['base','N','C']:
                    ab=tuple(params[f'{key}_{tag}_{k}'] for k in ['A','B']) if tag!='base' else None
                    a,b=logits(pan.probe,ab)
                    law=(a.softmax(-1)[:,:,None]*b.softmax(-1)).reshape(32,2,16)
                    zz.append(law.argmax(-1).numpy())
                for j,tgt in enumerate(pan.facts):
                    for q in range(2):
                        answer=tgt['code']
                        rows.append(dict(split=split,bal=bal,seed=seed,k=i,j=j,probe=q,own=int(i==j),truth=answer,
                            base=zz[0][j,q],N=zz[1][j,q],condition=zz[2][j,q]))
df=pd.DataFrame(rows)
df.to_csv(RES/'exact_choice.csv',index=False)
for key,g in df.groupby(['split','bal','own']):
    u=g.N==g.truth;v=g.condition==g.truth
    allrows.append(dict(split=key[0],bal=key[1],own=key[2],n=len(g),base=(g.base==g.truth).mean(),
                        neutral=u.mean(),conditioned=v.mean(),gain_pp=100*(v.mean()-u.mean()),became_correct=sum(v&~u),became_wrong=sum(~v&u)))
pd.DataFrame(allrows).to_csv(RES/'exact_summary.csv',index=False)
print(pd.DataFrame(allrows).to_string(index=False))
