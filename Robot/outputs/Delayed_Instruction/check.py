"""Verify bit budgets, count necessary distinct answer patterns and rescore from packed bytes."""
from pathlib import Path
import json, csv, hashlib, math
import numpy as np

P=Path(__file__).resolve().parent


def unpack(raw,n,b):
    assert len(raw)*8==n*b
    codes=np.zeros(n,int)
    for i in range(n):
        for j in range(b):
            ix=i*b+j
            codes[i]+=((int(raw[ix//8])>>(ix%8))&1)<<j
    return codes


def write(name,records):
    with (P/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def reference(cost):
    # Independent implementation. First use the unrestricted prediction.
    # A ban affects the choice only if it was the preferred action.
    ranks=np.argsort(cost,axis=-1,kind='stable')
    first=ranks[:,:,0,None]
    idx=np.arange(4)
    return np.where((idx>0)&(idx==first),ranks[:,:,1,None],first)


def main():
    assert __debug__
    with (P/'metrics.csv').open() as f:
        rows={(r['seed'],r['method']):r for r in csv.DictReader(f)}
    with (P/'restricted_results.csv').open() as f:
        menu_rows={(r['method'],int(r['bits'])):r for r in csv.DictReader(f) if r['menu']=='equal_mix'}
    books=json.loads((P/'codebooks.json').read_text())['books']
    late=json.loads((P/'restricted_books.json').read_text())
    patterns,baseline,log=[],{},{}
    with (np.load(P/'toy.npz') as d,np.load(P/'messages.npz') as msg,
          np.load(P/'restricted_messages.npz') as other):
        for k in map(str,d['seeds']):
            n=len(d[k+'_test'])
            s=d[k+'_states']
            expected=reference(d[k+'_test']@(d[k+'_est']+.05*d['steps']))
            truth_cost=d['truth']+.05*d['steps']
            oracle=reference(truth_cost[s])
            # Each history maps to exactly one tuple of answers for all possible future queries.
            for name,array in [('known_query',expected[:,:,0].reshape(-1,1)),
                               ('late_object',expected[:,:,0]),('late_object_menu',expected.reshape(n,8))]:
                ntypes=len(np.unique(array,axis=0))
                patterns.append(dict(seed=k,queries=name,patterns=ntypes,
                                     min_bits_on_test_support=math.ceil(math.log2(ntypes))))
            for key,b in books.items():
                if not key.startswith(k+'_'):
                    continue
                raw=msg[key]
                assert hashlib.sha256(raw.tobytes()).hexdigest()==b['sha256']
                a=np.array(b['codebook'])[unpack(raw,n,b['bits'])]
                method=key[len(k)+1:]
                baseline[k,method]=a
                r=rows[k,method]
                np.testing.assert_allclose(truth_cost[s,a].mean(),float(r['cost']),atol=1e-12,rtol=0)
                if method=='decision_4':
                    np.testing.assert_array_equal(a,expected[:,:,0])
                log.setdefault(('object',method,b['bits']),[]).append(
                    (truth_cost[s,a],1-d['truth'][s,a],a==oracle[:,:,0],a==expected[:,:,0]))
            np.testing.assert_array_equal(baseline[k,'merge_2'],baseline[k,'separate_2'])
            for key,book in late.items():
                if not key.startswith(k+'_'):
                    continue
                method,nb=key[len(k)+1:].rsplit('_',1)
                nb=int(nb)
                a=np.array(book)[unpack(other[key],n,nb)]
                assert not (a[:,:,1:]==np.arange(1,4)).any()
                log.setdefault(('object_menu',method,nb),[]).append(
                    (truth_cost[s[:,:,None],a],1-d['truth'][s[:,:,None],a],a==oracle,a==expected))
            log.setdefault(('object_menu','full_filter',-1),[]).append(
                (truth_cost[s[:,:,None],expected],1-d['truth'][s[:,:,None],expected],
                 expected==oracle,expected==expected))
    records=[]
    for (setting,method,bits),vals in log.items():
        cost,success,optimal,match=[np.mean(x) for x in zip(*vals)]
        if setting=='object_menu':
            r=menu_rows[method,bits]
            np.testing.assert_allclose([cost,success],[float(r['cost']),float(r['success'])],atol=1e-10,rtol=0)
        records.append(dict(setting=setting,method=method,bits=bits,expected_cost=cost,
                            expected_success=success,truth_cost_optimal=optimal,full_filter_match=match))
    write('pattern_counts.csv',patterns)
    write('verified_metrics.csv',records)
    print('Verified choices, storage, legal actions, costs and reference outputs.')


if __name__=='__main__':
    main()
