"""Build one offline trace viewer, sampled for inspection not scoring."""
from exscore import *
from controller import policy
def examples(m):
    f=dict(np.load(Z/m/'decisions.npz'));price=json.loads((Z/m/'prices.json').read_text())['fit_budget'][0]
    def one(k,j,t,i):
        off=k-64
        bit=ST[k,i]
        truth=int(goal[off,j,t,i])
        def log(name):
            action=int(f[name+'_a'][k,j,t,i]);route=int(f[name+'_p'][k,j,t,i])
            trace=[]
            while route:
                slot=route%4-1
                trace.append([slot,int(SG[k,i,slot])]);route//=4
            won=int(e[k,masks[k,i],action,truth])
            return [trace,action,won]
        a=log('fit_budget');b=log('raw_prompt');c=log('fit_prompt')
        record=policy((Z/'history.bin').read_bytes()[2*k:2*k+2],NAMES[t],f['fit'][j],price,lambda z:2*vec(int(bit))[z]-1)
        assert record['action']==a[1] and [r['slot'] for r in record['reads']]==[x[0]for x in a[0]]
        w,y=M0[k]
        return dict(scene=int(k),q=int(j),t=int(t),text=QS[j],memory=w,old=y,correct=truth,
            gold=ABC[k,ix[j]].tolist(),top=ABC[k,f['fit'][j].argmax()].tolist(),raw=ABC[k,f['raw'][j].argmax()].tolist(),
            truth=SG[k,i].tolist(),a=a,b=b,c=c,details=record)
    out={k:[]for k in ['skip','look','other','twice','harm','gain']}
    rng=np.random.default_rng(2085)
    for _ in range(30000):
        k=int(rng.integers(64,256));j=int(rng.integers(Q));t=int(rng.integers(4));i=int(rng.choice(3,p=wt[k-64,0,0]))
        p=int(f['fit_budget_p'][k,j,t,i])
        a=int(f['fit_budget_a'][k,j,t,i]);b=int(f['raw_prompt_a'][k,j,t,i])
        target0=int(goal[k-64,j,t,i])
        y,x=e[k,masks[k,i],[a,b],target0]
        label='gain'if y>x else 'harm'if y<x else 'skip'if p==0 else 'twice'if p>=4 else 'other'if p%4!=a//2+1 else 'look'
        if len(out[label])<8:out[label].append(one(k,j,t,i))
        if all(len(v)==8 for v in out.values()):break
    assert min(map(len,out.values()))==8
    return out
if __name__=='__main__':
    records={m:examples(m)for m in ['gemma','qwen']}
    Path('inspect.html').write_text(Path('run/inspect.template').read_text().replace('___DATA___',json.dumps(records,ensure_ascii=False)))
