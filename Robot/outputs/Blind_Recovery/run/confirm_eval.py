from confirm_decide import *
from seal import encode
import csv
def physics():
    P=Path('phys/confirm')
    E=np.zeros((384,6,3),int)
    seen=set()
    r=list(map(json.loads,(P/'public.jsonl').read_text().splitlines()))
    assert b''.join(encode(v['history'])for v in r)==(root/'full.bin').read_bytes()
    for x in csv.DictReader(open(P/'endpoints.csv')):
        h,a=int(x['scene']),int(x['action'])
        assert x['physical_id']==r[h]['physical_id'] and (h,a)not in seen
        seen.add((h,a))
        E[h,a]=[int(x['success'+str(i)])for i in range(3)]
    assert len(seen)==2304
    return E
def read(panel,rec,E):
    new=panel=='new'
    if new:M,T=info24()
    else:M,T=R,{q['id']:q['text']for q in tab('questions')}
    K=actions(M)if new else np.array(A)
    labels={u['text']:u['rule']for u in tab('transfer_language'if new else 'held_language')}
    ids=rec['ids']
    ix=np.array([M.index(labels[T[i]])for i in ids])
    assert sorted(set(np.unique(ix,return_counts=True)[1]))==[3]
    n=len(ids)
    v={k:np.frombuffer(bytes.fromhex(b),dtype='uint8').reshape(n,384)for k,b in rec['actions'].items()}
    rr={k:np.array([rec['rules'][str(i)][k]for i in ids])for k in rec['rules'][str(ids[0])]}
    worlds=loadmem()
    for key,(ws,sign)in worlds.items():
        cups=K[ix,:][:,ws]
        v[key+'_oracle']=cups*2+((sign[None,:]>>cups)&1)
    target=v['full_oracle']//2
    y={k:E[np.arange(384)[None,:],a,target]for k,a in v.items()}
    return ix,v,y,rr
def intervals(y,ix,comps):
    r=np.unique(ix)
    rng=np.random.default_rng(25017)
    H=rng.multinomial(384,np.ones(384)/384,10000)/384
    U=rng.multinomial(len(r),np.ones(len(r))/len(r),10000)/len(r)
    def ci(v):return [round(float(x)*100,3)for x in np.percentile(v,[2.5,97.5])]
    out={}
    for a,b in comps:
        d=y[a]-y[b]
        x=np.stack([d[ix==i].mean(0)for i in r])
        out[a+'-'+b]=dict(percentage_points=round(float(d.mean())*100,3),gained=int((d>0).sum()),harmed=int((d<0).sum()),
          scene=ci(H@x.mean(0)),rule=ci(U@x.mean(1)),both=ci(((H@x.T)*U).sum(1)),
          per_rule_pp=np.round(100*x.mean(1),3).tolist())
    return out
def summarize(panel,rec,E):
    ix,v,y,rr=read(panel,rec,E);new=panel=='new'
    comparisons=[('relation_'+k,z+'_'+k)for k in ['verify','parse','oracle']for z in ['rank','response']]
    comparisons+=[('response_verify','rank_verify'),('relation_verify','relation_parse')]
    if new:comparisons+=[(z+'_'+k,z+'_'+b)for z in ['relation','full']for k in ['profile','likelihood']for b in ['verify','parse']]
    counts={k:int((z==ix).sum())for k,z in rr.items()}
    result=dict(n=int(len(ix)*384),success={k:int(q.sum())for k,q in y.items()},rule_correct=counts,paired=intervals(y,ix,comparisons))
    if new:
        W24=actions(info24()[0])
        result['reverse']={k:int((W24[z]!=W24[ix]).all(1).sum())for k,z in rr.items()}
        W0=loadmem()['full'][0]
        def truth(ws):
            g=np.array(W).reshape(216,9);q=np.array(info24()[0])[ix]
            return g[ws[None,:],q[:,0,None]]==g[ws[None,:],q[:,1,None]]
        result['condition_preserved']={k:int((truth(b[0])==truth(W0)).sum())for k,b in loadmem().items()}
    return result
def evaluate():
    E=physics()
    d=json.loads((root/'actions.json').read_text())
    report={}
    for m in d:
        for panel,rec in d[m].items():
            k=panel+'_'+m
            rep=summarize(panel,rec,E);report[k]=rep
            print(k,rep['n'],rep['rule_correct'],rep.get('reverse'),rep.get('condition_preserved'))
            print(rep['success'])
            for z in ['relation_verify-rank_verify','relation_verify-response_verify','relation_profile-relation_verify']:
                if z in rep['paired']:print(z,{a:b for a,b in rep['paired'][z].items() if a!='per_rule_pp'})
    return report
if __name__=='__main__':
    data=evaluate();p=root/'report.json'
    if '--verify'in sys.argv:assert data==json.loads(p.read_text())
    else:p.write_text(json.dumps(data,indent=2))
