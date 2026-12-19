"""Finite witness pairs for exact tree selection from a known mask law.
These are statements about choice, not statistics for updating that law.
"""
from itertools import product
from fractions import Fraction as F
import json,sys
from pathlib import Path
if __package__:
    from .oracle import exact
else:
    from oracle import exact

HERE=Path(__file__).resolve().parent
def chi(j,i):return (-1)**bin(i&j).count('1')
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def raw(v):return [sum(x*chi(j,i)for i,x in enumerate(v))for j in range(8)]
def walsh(weights):return [F(x,sum(weights))for x in raw(weights)]
def mean(row,weights):return F(dot(row,weights),2*sum(weights))

def reveal(rows):
    # A positive exposing weight for each possible optimal vector.
    # A convex-combination certificate for every other nondominated vector.
    seen={}
    for n in range(2,7):
        for w in product((1,n),repeat=8):
            scores=[dot(x,w)for x in rows]
            k=scores.index(min(scores))
            if scores.count(scores[k])==1:
                seen.setdefault(k,w)
        if len(seen)==len(rows):break
    removed=[]
    for i,v in enumerate(rows):
        if i in seen:continue
        pairs=[(j,k)for j in seen for k in seen if j<k]
        for j,k in pairs:
            slack=[2*x-y-z for x,y,z in zip(v,rows[j],rows[k])]
            if min(slack)>=0 and max(slack)>0:
                removed.append(dict(row=i,mixed=[j,k],twice_slack=slack));break
        else:raise AssertionError('No dominance or exposure proof')
    return dict(exposing_weights={str(k):v for k,v in sorted(seen.items())},discard=removed)

def main():
    enum=json.loads((HERE/'enumeration.json').read_text())
    cases={(tuple(c['abc']),c['t']):c['minimal']for c in enum['cases']}
    profiles=[];used=0
    for (abc,t),rows in cases.items():
        for row in rows:
            # Three-way component vanishes. Check exact Walsh reconstruction
            # from the constant and six lower-order terms at each current sign.
            c=raw(row)
            assert c[7]==0
            assert all(sum(chi(j,i)*c[j]for j in range(7))==8*x for i,x in enumerate(row))
        exposure=reveal(rows)
        used+=len(exposure['exposing_weights'])
        profiles.append(dict(abc=abc,t=t,unscaled_cost_walsh=[raw(x)for x in rows],**exposure))
    assert used==42
    out={}
    for j in (1,2,4,3,5,6):
        # All old signs zero. Each changes just one nonconstant Walsh coordinate.
        abc=(1,2,0) if j in (1,6) else (0,1,2)
        rows=cases[abc,2]
        rec=[]
        for sign in (-1,1):
            w=[2+sign*chi(j,i)for i in range(8)]
            assert sum(w)==16 and min(w)>0
            z=walsh(w)
            assert all(x==(1 if k==0 else F(sign,2)if k==j else 0)for k,x in enumerate(z))
            costs=[mean(v,w) for v in rows]
            # Match original p model's dynamic programming verification as well.
            assert min(costs)==exact(abc,2,0,w)[0]
            opt=costs.index(min(costs));assert costs.count(min(costs))==1
            rec.append(dict(weights=w,normalized_moments=list(map(float,z)),costs=list(map(float,costs)),
                            unique_optimal_row=opt))
        assert rec[0]['unique_optimal_row']!=rec[1]['unique_optimal_row']
        regrets=[w['costs'][1-w['unique_optimal_row']]-min(w['costs']) for w in rec]
        assert regrets==[.0625,.0625] and {x['unique_optimal_row'] for x in rec}=={0,1}
        minus=rec[0]['costs']
        plus=rec[1]['costs']
        regret=(min(x+y for x,y in zip(minus,plus))-min(minus)-min(plus))/2
        assert regret==1/32
        out[str(j)]=dict(minimum_merged_regret=regret,abc=abc,t=2,old=0,rows=rows,minus=rec[0],plus=rec[1],
                         using_opposite_winner_extra_frames=regrets)
    # The third-order perturbation leaves every candidate's cost unchanged,
    # after any prior shift by the remembered signs.
    p0=[2-chi(7,i)for i in range(8)]
    p1=[2+chi(7,i)for i in range(8)]
    neg=0
    for rows in cases.values():
        for row in rows:
            for old in range(8):
                x=[row[i^old] for i in range(8)]
                assert dot(x,p0)==dot(x,p1)
                neg+=1
    # Two role choices generate all edges of the even-parity translation graph.
    # Their first two optimal depth vectors tie at uniform; all others are worse.
    graph=[set()for _ in range(8)];edge_proof=[]
    for abc,g in [((0,1,2),6),((2,1,0),3)]:
        x,y,z=cases[abc,2]
        assert sum(x)==sum(y)<sum(z)
        assert [b-a for a,b in zip(x,y)]==[int(i==0)-int(i==g)for i in range(8)]
        for i in range(8):graph[i].add(i^g)
        edge_proof.append(dict(abc=abc,t=2,generator=g,row0=x,row1=y,row2=z))
    left=set(range(8));components=[]
    while left:
        node=min(left);todo={node};comp=set()
        while todo:
            i=todo.pop();comp.add(i)
            todo.update(graph[i]-comp)
        left-=comp;components.append(sorted(comp))
    assert components==[[0,3,5,6],[1,2,4,7]]
    return dict(positive=out,negative=dict(weights_minus=p0,weights_plus=p1,identical_cost_checks=neg),
                affine_lower_bound=dict(generators=edge_proof,components=components,
                  edge_difference_rank=8-len(components)),
                total_possible_winners=used,profiles=profiles)
if __name__=='__main__':
    assert __debug__
    x=main()
    data=json.dumps(x,indent=2)+'\n'
    p=HERE/'moments.json'
    if '--save'in sys.argv:
        with p.open('w')as f:f.write(data)
    else:assert p.read_text()==data
    print('Strictly necessary individual coordinates',list(x['positive']))
    print('Third-order negative checks',x['negative']['identical_cost_checks'])
    print('Candidate depth vectors with positive exposing measures',x['total_possible_winners'])
    print('Minimum universal affine dimension',x['affine_lower_bound']['edge_difference_rank'])
