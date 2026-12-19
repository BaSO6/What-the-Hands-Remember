"""Exact max-min Hamming probe design for three objects and 33 ordinal rules.

Pure standard library. Run with python3 -B run/witness.py. All indices zero based.
"""
from collections import Counter,defaultdict
from itertools import product,permutations,combinations
from pathlib import Path
from random import Random
import json

def rules():
    """Each row is exclude_axis, exclude_index, select_axis, select_index."""
    single=[[-1,-1,a,j] for a,j in product(range(3), repeat=2)]
    two=[[x,i,a,j] for x,i,a,j in product(range(3),(0,2),range(3),(0,2)) if x!=a]
    return single+two

def worlds():
    """Rows are object IDs in ascending order on the three attributes."""
    return [[list(r) for r in w] for w in product(permutations(range(3)),repeat=3)]

def answer(world,rule):
    x,i,a,j=rule
    if x<0:
        return world[a][j]
    excluded=world[x][i]
    remain=[v for v in world[a] if v!=excluded]
    return remain[0 if j==0 else 1]

def classes(sigs):
    groups=defaultdict(list)
    for i,seq in enumerate(sigs): groups[tuple(seq)].append(i)
    return [v for v in groups.values() if len(v)>1]

def dist(a,b):
    return sum(i!=j for i,j in zip(a,b))

def histogram(values):
    return dict(sorted(Counter(values).items()))

def run():
    R=rules();W=worlds();P=list(combinations(range(len(R)),2))
    A=[[answer(w,r) for w in W] for r in R]
    assert (len(W),len(R),len(P))==(216,33,528)
    assert len(set(tuple(x) for x in A))==33
    for idx,(x,i,a,j) in enumerate(R):
        for q,w in enumerate(W):
            v=w[a][j]
            expected=w[a][1] if x!=-1 and w[x][i]==v else v
            assert A[idx][q]==expected
        assert all(A[idx].count(z)==72 for z in range(3))
    # 12 rare witness sets. Every selected world can add at most three units to their distance sum.
    full=[dist(A[u],A[v]) for u,v in P]
    hard=[(u,v) for (u,v),d in zip(P,full) if d==min(full)]
    hits=[sum(A[u][w]!=A[v][w] for u,v in hard)for w in range(216)]
    assert min(full)==36 and len(hard)==12 and max(hits)==3
    # Coordinates 0..3 and 4..7 form two distinct resolving blocks. Within each
    # relative order type object labels may be permuted freely without changing
    # any distance. Choose representatives so every rule returns each ID 1..4 times.
    ids=[10,13,78,112,207,200,68,167,38,60,137,162]
    assert len(set(ids))==len(ids)
    for s in range(0,12,4):
        assert all(sum(A[u][i]!=A[v][i] for i in ids[s:s+4])==1 for u,v in hard)
        assert all(any(A[u][i]!=A[v][i] for i in ids[s:s+4])for u,v in P)
    def signatures(ix):return [[row[i]for i in ix]for row in A]
    def design(ix):
        k=len(ix);sig=signatures(ix)
        distances=[dist(sig[u],sig[v])for u,v in P]
        h=histogram(distances);d=min(distances)
        upper=k*max(hits)//len(hard)
        assert sum(h.values())==528 and d==upper
        hist=[list(map(seq.count,range(3))) for seq in sig]
        if k==8:assert all(1<=v<=4 for row in hist for v in row)
        errors=Counter()
        # Enumerate all 2*K single substitutions of every answer string. Unique nearest vs tied nearest.
        for i,row in enumerate(sig):
            for j in range(k):
                for new in set(range(3))-{row[j]}:
                    z=row[:];z[j]=new
                    dists=[dist(z,other)for other in sig]
                    best=min(dists)
                    winners=[r for r,x in enumerate(dists) if x==best]
                    errors['wrong' if i not in winners else 'tied' if len(winners)>1 else 'unique_correct']+=1
        return dict(k=k,probe_ids=ix,probes=[W[i]for i in ix],signatures=sig,answer_counts=hist,
            d_min=d,upper_bound=upper,pair_distance_histogram=h,
            min_pairs=[p for p,m in zip(P,distances) if m==d],
            hard_pair_distances=[dist(sig[u],sig[v])for u,v in hard],
            equivalent_groups=classes(sig),guaranteed_detectable_substitutions=max(0,d-1),
            guaranteed_correctable_substitutions=max(0,(d-1)//2),guaranteed_correctable_erasures=max(0,d-1),
            one_substitution_nearest_counts={v:errors[v]for v in ('unique_correct','tied','wrong')})
    designs={str(k):design(ids[:k])for k in [4,6,8,12]}
    # Compare with uniform draws without replacement from the 216 valid worlds.
    sims=[]
    for seed in range(1000):
        ix=Random(seed).sample(range(216),8)
        sig=signatures(ix)
        d=[dist(sig[u],sig[v])for u,v in P]
        counts=Counter(map(tuple,sig))
        sims.append(dict(seed=seed,probe_ids=ix,d_min=min(d),collision_pairs=d.count(0),
            distinct_signatures=len(counts),singleton_rules=sum(v==1 for v in counts.values())))
    def mean(k):return sum(s[k]for s in sims)/len(sims)
    rand=dict(protocol='Random(seed).sample(range(216),8), seed 0..999, no replacement within a set',
        n=len(sims),d_min_histogram=histogram(s['d_min']for s in sims),
        fully_resolving=sum(s['d_min']>=1 for s in sims),
        optimum_count=sum(s['d_min']==2 for s in sims),
        mean_collision_pairs=mean('collision_pairs'),mean_distinct_signatures=mean('distinct_signatures'),
        mean_singleton_rules=mean('singleton_rules'),
        mean_uniform_prior_best_exact_rule_accuracy=mean('distinct_signatures')/33,
        simulations=sims)
    best=designs['8']
    out=dict(rules=R,worlds=W,answers=A,probes=best['probes'],signatures=best['signatures'],
        probe_ids=best['probe_ids'],d_min=best['d_min'],designs=designs,random8=rand,
        certificate=dict(rule_pairs=len(P),full_world_distance_histogram=histogram(full),
            equivalent_groups=classes(A),rare_pairs=hard,rare_pair_worlds=min(full),
            rare_hits_by_world=hits,rare_hit_histogram=histogram(hits),max_rare_hits=max(hits),
            upper_bound='12*d_min <= sum of distances over the 12 rare pairs <= 3*K. Hence d_min <= floor(K/4).',
            exact_minimum_noiseless_queries=4,exact_minimum_detect_one_substitution=8,
            exact_minimum_correct_one_substitution=12,
            scope='Fixed nonadaptive query sets, noiseless truthful discrete answers or worst-case symbol errors. The 12-query bound assumes unique rule recovery under at most one substitution. No claim for continuous behavior, adaptive policies, or unmodeled rules.'),
        conventions=dict(axes=['first to last','smallest to largest absolute deviation','smallest to largest most recent gripper gap'],
            rule='[exclude_axis,exclude_index,select_axis,select_index]. -1,-1 means no exclusion. Extreme indices 0,2 denote min,max even after exclusion.',
            layout='Zero-based. answers[rule_id][world_id] and signatures[rule_id][probe_position] return an object ID in {0,1,2}. Each world row lists three object IDs, not their inverse ranks.',
            design='The 8-query design covers the eight relative order types with three rare-pair hits. Object relabeling preserves all pairwise distances. The 12-query design adds four distinct relabelings. Hamming distances count disagreements, not disagreement rates.',
            random='Uniform prior optimal exact accuracy with noiseless probes equals the number of distinct signatures divided by 33. The 1000 draws are design simulations, not robot executions.'))
    dest=Path(__file__).resolve().parents[1]/'tables'/'witness.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out,separators=(',',':'))+'\n')
    print('rare pairs',hard,'full hist',histogram(full),'hits',histogram(hits))
    for k,v in designs.items():print(k,v['pair_distance_histogram'],v['one_substitution_nearest_counts'])
    print({k:v for k,v in rand.items()if k!='simulations'})

if __name__=='__main__':run()
