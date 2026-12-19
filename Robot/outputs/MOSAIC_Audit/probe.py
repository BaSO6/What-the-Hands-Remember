"""Diagnostics on one fixed query (A) or one fixed history (B). No model or simulator."""
from itertools import combinations, permutations
from pathlib import Path
from math import isfinite
import json, sys

def require(ok, msg):
    if not ok: raise ValueError(msg)

def rank_conflict(rows, eps=0.0):
    """Each row is [id_out,id_in,loss_after_minus_before,optional_weight].
    One H, q, scoring pass and common source S per call. Direction must be reliable.
    If no weight is supplied use absolute delta. Lower bound on inconsistent
    preferences for any strict scalar order, not a bound on final task regret.
    """
    require(isfinite(eps) and eps>=0,'invalid noise threshold')
    edges=[];chosen=set();incoming=set()
    for row in rows:
        require(len(row) in (3,4),'row length')
        a,b,d=row[:3];w=row[3] if len(row)==4 else abs(d)
        require(isfinite(d) and isfinite(w) and w>=0 and a!=b,'invalid swap')
        chosen.add(a);incoming.add(b)
        if abs(d)>eps and w>0:edges.append((a,b,w) if d>0 else (b,a,w))
    require(not (chosen & incoming) and len(chosen)<=3 and len(incoming)<=3,'use one source set and at most 3x3 exchanges')
    if not edges:return dict(edges=0,min_conflict=None)
    def bad(order):
        pos={v:i for i,v in enumerate(order)}
        return sum(w for a,b,w in edges if pos[a]>pos[b])
    order=min(permutations(sorted(chosen|incoming,key=str)), key=bad)
    return dict(edges=len(edges),min_conflict=bad(order)/sum(w for _,_,w in edges),best_order=order)

def risk(sets, losses, prior, rho=0., writer=None):
    """Aligned *keep* sets and costs [plan][query]. rho is used only for robust gaps.
    Columns are valid requests for one history. Use paired seed means.
    Results are relative to the supplied feasible family, NOT all encodings.
    """
    require(sets and len(sets)==len(losses) and 0<=rho<=1,'sets or rho')
    require(len(prior)>0 and abs(sum(prior)-1.)<1.e-8 and all(isfinite(x) and x>0 for x in prior),'positive support')
    require(all(len(r)==len(prior) and all(isfinite(x) for x in r) for r in losses),'incomplete panel')
    require(all(len(s)==len(set(s)) for s in sets),'duplicate slots')
    sets=[frozenset(s) for s in sets]
    require(len(set(sets))==len(sets),'duplicate plans')
    mean=lambda r:sum(x*p for x,p in zip(r,prior))
    expected=list(map(mean,losses))
    robust=[(1-rho)*e+rho*max(d) for d,e in zip(losses,expected)]
    late=min(expected);early=mean(list(map(min,zip(*losses))))
    best=min(robust)
    slots=sorted(set().union(*sets),key=str)
    gap=[]
    for i in slots:
        eligible=[c for s,c in zip(sets,robust) if i not in s]
        gap.append([i,min(eligible)-best if eligible else None])
    ans=dict(plans=len(sets),late=late,early=early,price_of_delayed_query=late-early,
             robust_best=best,forced_exclusion_gap=gap)
    if writer is not None:
        j=sets.index(frozenset(writer))
        ans.update(writer_excess=expected[j]-late,writer_robust_excess=robust[j]-best)
    return ans

def selftest():
    # Illustrations only. No task scores.
    assert rank_conflict([[0,2,1],[1,2,-1],[1,3,1],[0,3,-1]])['min_conflict']==.25
    assert rank_conflict([[0,1,-1],[0,2,2]])['min_conflict']==0
    assert rank_conflict([[0,1,.01]],eps=.02)['min_conflict'] is None
    plans=list(combinations(range(4),2))
    table=[[int(not {0,1}.issubset(s)),int(not {2,3}.issubset(s))] for s in plans]
    r=risk(plans,table,[.5,.5],writer=[0,2])
    assert r['price_of_delayed_query']==r['writer_excess']==.5 and all(v==0 for _,v in r['forced_exclusion_gap'])
    assert abs(risk(plans,table,[.7,.3])['forced_exclusion_gap'][0][1]-.4)<1.e-10
    s=list(combinations(range(8),4));assert len(s)==70
    assert risk(s,[[0.] for x in s],[1.])['price_of_delayed_query']==0
    print('Passed synthetic checks only.')
if __name__=='__main__':
    if len(sys.argv)==1:selftest()
    else:
        x=json.loads(Path(sys.argv[1]).read_text())
        fn={'A':rank_conflict,'B':risk}[x.pop('mode')]
        print(json.dumps(fn(**x),ensure_ascii=False,indent=2,allow_nan=False))
