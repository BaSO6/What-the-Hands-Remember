"""Post-hoc group-rank checks across all eligible within-instruction substitutions."""
from summarize import *
ids=[r['name']+str(j) for r in rows for j in [0,1]]
P=[read('results/pred/'+uid+'.json') for uid in ids]
Q=[read('results/measure/'+uid+'.json') for uid in ids]
effect=np.array([np.array(z['kl2'])-np.array(z['kl3']) for z in Q])
def corr(a,b):
 a=rankdata(a,axis=-1);b=rankdata(b,axis=-1)
 a-=a.mean(-1,keepdims=True);b-=b.mean(-1,keepdims=True)
 return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def paired(a):return stats(a.reshape(64,2).mean(-1))
result={}
for m in P[0]['scores']:
 keys=np.array([sum(i<16 for i in v['methods'][m]['top']) for v in Q])
 if m in ('norm','variance','mse'):assert (keys==16).all()
 vals=np.array([z['scores'][m] for z in P])
 r=dict(n_key=keys.mean())
 for side,s in [('K',slice(16)),('V',slice(16,32)),('both',slice(32))]:
    x=vals[:,s];y=effect[:,s]
    direct=corr(x,y)
    all_alt=[]
    for i,uid in enumerate(ids):
        t=rows[i//2]
        others=[j for j in range(128) if i!=j and i%2==j%2 and rows[j//2]['task']==t['task'] and rows[j//2]['choice']==t['choice']]
        assert len(others)==7
        all_alt.append(corr(x[others],y[i:i+1]).mean())
    r[side]=dict(rho=paired(direct),substitute=paired(np.array(all_alt)),gap=paired(direct-np.array(all_alt)))
 result[m]=r
result['mean_individual_gain']=effect.reshape(128,2,16).mean((0,2)).tolist()
dump('results/group_checks.json',result)
print(result['joint'])
