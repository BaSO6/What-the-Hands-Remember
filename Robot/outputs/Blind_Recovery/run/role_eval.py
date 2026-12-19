from role_decide import *
from confirm_eval import physics,intervals
from collections import Counter
import csv
def evalrole(rec,m,E,write):
    assert sha(Path('tables/role_key.json'))=='97990f763348a317554aca9777d4f79fb9c85601ded56a46892b1b2a8929d7aa'
    keys=rec['ids']
    L={r['id']:r['text']for r in tab('role_questions')}
    K={r['text']:r for r in tab('role_key')}
    assert len(L)==48 and set(L.values())==set(K)
    truth=[K[L[i]]['rule']for i in keys]
    truthA=actions(truth)
    G=list(map(tuple,actions(menu())))
    ix=np.array([G.index(tuple(x))for x in truthA])
    assert set(Counter(ix).values())=={2}
    M=loadmem();base=M['full'][0];target=truthA[:,base]
    v={k:np.frombuffer(bytes.fromhex(b),dtype='uint8').reshape(48,384)for k,b in rec['actions'].items()}
    for key,(idx,sg) in M.items():
        cup=truthA[:,idx]
        v[key+'_oracle']=2*cup+((sg[None,:]>>cup)&1)
    y={k:E[np.arange(384)[None,:],a,target]for k,a in v.items()}
    dec=list(rec['rules'][str(keys[0])])
    predictions={k:[rec['rules'][str(i)][k]for i in keys]for k in dec}
    hit={k:(actions(predictions[k])==truthA).all(axis=1)for k in dec}
    opposite={k:(actions(predictions[k])!=truthA).all(axis=1)for k in dec}
    fields={k:sum(sorted(r[:2])==sorted(t[:2])for r,t in zip(predictions[k],truth))for k in dec}
    reverse={k:sum(sorted(r[:2])==sorted(t[:2]) and r[2:]==t[2:][::-1] for r,t in zip(predictions[k],truth))for k in dec}
    invalid={k:sum(tuple(a)not in G for a in actions(predictions[k]))for k in dec}
    pairs=[]
    for x in ['full','relation','response','rank']:
        pairs+=[(x+'_inverse',x+'_'+b) for b in dec if b!='inverse']
        pairs+=[(x+'_count',x+'_'+b) for b in ['parse','verify','direct']]
    pairs+=[('relation_'+b,'rank_'+b)for b in dec]
    if write:
        with (ROOT/(m+'_per_instruction.csv')).open('w')as f:
            w=csv.writer(f);w.writerow(['id','instruction','rule','style']+[k+'_program'for k in dec]+list(y))
            for j,i in enumerate(keys):
                w.writerow([i,L[i],truth[j],K[L[i]]['style']]+[predictions[k][j]for k in dec]+[int(a[j].sum())for a in y.values()])
    return dict(n=int(target.size),success={k:int(a.sum())for k,a in y.items()},rule_correct={k:int(a.sum())for k,a in hit.items()},
                condition_correct=fields,exact_polarity_reversal=reverse,invalid=invalid,opposite={k:int(a.sum())for k,a in opposite.items()},
                both_styles={k:int(sum(x[ix==r].all()for r in range(24)))for k,x in hit.items()},paired=intervals(y,ix,pairs))
if __name__=='__main__':
    E=physics()
    p=ROOT/'report.json';verify='--verify'in sys.argv
    d={m:evalrole(rec,m,E,not verify)for m,rec in json.loads((ROOT/'actions.json').read_text()).items()}
    if verify:assert d==json.loads(p.read_text())
    else:p.write_text(json.dumps(d,indent=2))
    for m,z in d.items():
        print(m,z['rule_correct'],z['exact_polarity_reversal'])
        print({k:round(100*v/z['n'],2)for k,v in z['success'].items()if k.startswith(('full','relation'))})
        print({k:(u['percentage_points'],u['both'])for k,u in z['paired'].items()if k.startswith('full_inverse')})
