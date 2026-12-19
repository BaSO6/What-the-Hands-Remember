"""One byte per record. Synthetic enumeration only. Python 3 + NumPy.

Run with python3 -B run/compression.py. No model results, question labels drawn
from real scenes, branch outcomes or trajectories are used.
"""
from pathlib import Path
import json, random
import numpy as np
from witness import worlds, rules, answer

N, K, STARTS = 216,32,12

def hamming(a):
    return (a[:,None,:]!=a[None,:,:]).sum(axis=2,dtype=np.int32)

def pam(d,start):
    """Best improving full 1-swap PAM with integral costs, until local optimum."""
    med=np.sort(start)
    totals=[]
    while True:
        old=d[:,med]
        owner=old.argmin(axis=1)
        assert len(set(owner))==K
        dist=np.partition(old,1,axis=1)[:,:2]
        first,second=dist[:,0],dist[:,1]
        total=int(first.sum())
        assert not totals or total<totals[-1]
        totals.append(total)
        # With candidate j, everyone could use min(current cost, d_ij).
        # For owners of medoid u being removed, replace first by second.
        new=np.minimum(d,first[:,None])
        correction=np.minimum(d,second[:,None])-new
        ids=np.argsort(owner,kind='stable')
        offsets=np.r_[0,np.cumsum(np.bincount(owner))[:-1]]
        costs=new.sum(0)[None,:]+np.add.reduceat(correction[ids],offsets,axis=0)
        costs[:,med]=total+1
        u,j=divmod(int(costs.argmin()),N)
        if int(costs[u,j])>=total:break
        med[u]=j
        med.sort()
    return med.tolist(),totals

def exhaustive_check(d,med):
    """Directly check all 5,888 distinct swaps of the selected solution."""
    ix=np.asarray(med)
    candidates=np.setdiff1d(np.arange(N),ix)
    value=int(d[:,ix].min(1).sum())
    best=min(int(np.minimum(d[:,np.delete(ix,i)].min(1)[:,None],d[:,candidates]).sum(0).min()) for i in range(K))
    assert best>=value
    return dict(total=value,best_swapped_total=best,checked=K*(N-K))

def get_metrics(w,a,ids):
    z=np.array(ids,dtype=int)
    rank_error=w!=w[z]
    errors=a!=a[z]
    assert int(rank_error.sum())==int(errors[:,:9].sum())
    assert int((z==np.arange(N)).sum())==K
    return dict(response_errors=int(errors.sum()),response_accuracy=float(1-errors.mean()),
                single_accuracy=float(1-errors[:,:9].mean()),compound_accuracy=float(1-errors[:,9:].mean()),
                accuracy_by_rule=[float(1-x) for x in errors.mean(0)],
                rank_errors=int(rank_error.sum()),rank_accuracy=float(1-rank_error.mean()),
                exact_states=K,exact_state_accuracy=K/N)

def main():
    W=worlds();R=rules()
    assert len(W)==N and len(R)==33
    w=np.asarray(W,dtype=np.int8).reshape(N,9)
    a=np.array([[answer(x,r) for r in R]for x in W],dtype=np.int8)
    assert len(set(map(tuple,a)))==N and np.array_equal(w,a[:,:9])
    starts=[sorted(random.Random(seed).sample(range(N),K))for seed in range(STARTS)]
    out=dict(maps={},prototypes={},codes={},metrics={},search={},
        population=dict(worlds=N,rules=len(R),query_pairs=N*len(R),single_pairs=N*9,compound_pairs=N*24,
            directions=8,all_direction_query_pairs=N*len(R)*8,
            convention='World and rule IDs follow witness.py, zero based. Uniform Cartesian product.'),
        storage=dict(record_bits=8,prototype_bits=5,direction_bits=3,
            record_layout='(prototype_slot << 3) | direction_mask. Bit i of the unchanged mask belongs to object i.',
            decoder_prototype_table_bytes=32,encoder_table_bytes_packed=135,encoder_table_bytes_unpacked=216,
            simple_lookup_bytes_required=0,
            details='Each prototype is one lexicographic world index in [0,215]. Encoder slots can be recomputed by nearest prototype, or cached for 216 worlds. Shared ranking convention, rule definitions and programs are not charged to the per-record byte. The simple decoder may use arithmetic. JSON sizes are not the packed sizes.',
            exact_states_with_directions=1728,exact_fixed_length_bits=11),
        protocol=dict(n_starts=STARTS,starts=starts,
            search='Best single swap of one medoid and one outside world. Same starts for both metrics. Stop when no strictly improving swap exists. Select restart by its own total, then by sorted prototype list, then by seed.',
            ties='Nearest medoid ties choose smallest world ID. Swap ties choose smallest removed ID then smallest added ID.',
            seed_rule='sorted(random.Random(seed).sample(range(216),32)) for seed in 0..11',
            response='Number of changed answers to all 33 fixed rules. Direction bits preserved.',
            rank='Number of mismatches across the 9 object IDs of the three permutations. Equivalent to equally weighted single-rule loss, with no explicit compound queries.',
            simple='Slot=floor(32*world_id/216), prototype=floor((first_id+last_id)/2) for the consecutive IDs in each slot.',
            scope='Exact finite-domain metrics after fitting on the same complete synthetic domain. No holdout, transfer, simulator outcome or language interpretation is inferred. Local optima, not global certificates.'))
    for method,d in [('response',hamming(a)),('rank',hamming(w))]:
        records=[]
        for seed,s in enumerate(starts):
            med,totals=pam(d,s)
            ids=np.array(med)[d[:,med].argmin(axis=1)]
            records.append(dict(seed=seed,medoids=med,total=totals[-1],cost_trace=totals,
                response_errors=int((a!=a[ids]).sum()),rank_errors=int((w!=w[ids]).sum())))
        win=min(records,key=lambda z:(z['total'],z['medoids'],z['seed']))
        med=win['medoids']
        out['search'][method]=dict(winner=win['seed'],swap_check=exhaustive_check(d,med),runs=records)
        out['prototypes'][method]=med
        out['codes'][method]=d[:,med].argmin(axis=1).tolist()
    out['codes']['simple']=[K*i//N for i in range(N)]
    out['prototypes']['simple']=[(t.index(k)+len(t)-1-t[::-1].index(k))//2 for t in [out['codes']['simple']]for k in range(K)]
    for m,p in out['prototypes'].items():
        slot=out['codes'][m];ids=[p[x]for x in slot]
        out['maps'][m]=ids
        assert len(set(ids))==K and len(ids)==N
        assert all(ids[i]==i for i in p)
        for i in range(N):
            for mask in range(8):
                b=bytes([(slot[i]<<3)|mask])
                assert len(b)==1 and p[b[0]>>3]==ids[i] and b[0]&7==mask
        out['metrics'][m]=get_metrics(w,a,ids)
        print(m,{k:v for k,v in out['metrics'][m].items()if k!='accuracy_by_rule'})
    out['paired']={}
    corr={m:a==a[i]for m,i in out['maps'].items()}
    for m in ['rank','simple']:
        delta=corr['response'].astype(int)-corr[m].astype(int)
        out['paired']['response_minus_'+m]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
          same=int((delta==0).sum()),mean=float(delta.mean()),single_mean=float(delta[:,:9].mean()),
          compound_mean=float(delta[:,9:].mean()))
    f=Path(__file__).resolve().parents[1]/'tables'/'compression.json'
    f.write_text(json.dumps(out,indent=1)+'\n')
    print(out['paired'])

if __name__=='__main__':main()
