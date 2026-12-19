"""Tighten the global dual bounds using only the native prefix masses lp1..lp5."""
import argparse
from fractions import Fraction as F
import itertools
import json
from pathlib import Path

if __package__:
    from . import high_bounds as hb
else:
    import high_bounds as hb

check=hb.check
W=10**30


def exp_bounds(logprob):
    """Enclose exp(logprob) by rational endpoints. Only non-positive inputs."""
    x=F(logprob)
    check(x<=0, "positive log probability")
    n=0
    while x < -1:
        n+=1
        x/=2
    term=F(1)
    total=term
    for k in range(1,31):
        term*=x/k
        total+=term
    # T_29 <= exp(x) <= T_30 for -1 <= x <= 0. Square outwards n times.
    lo=(total-term)*W//1
    hi=-(-total*W//1)
    for _ in range(n):
        lo=lo*lo//W
        hi=-(-hi*hi//W)
    return F(lo,W), F(hi,W)


def exit_tree(scores,pad):
    """Partition missing native probability by the first out-of-grid coordinate.

    The last coordinate has only two physical levels. The combined leaf mass
    for a depth-six prefix is taken directly from its two absolute p values.
    """
    check(pad>=0,"negative tolerance")
    probs={(): (F(1), F(1))}
    leaves={}
    for r in scores:
        a=tuple(int(r[k]) for k in hb.AXES)
        leaves[a[:6]]=leaves.get(a[:6],F(0))+F(r['p'])
        v=F(0)
        for i in range(1,6):
            v+=F(r['lp'+str(i)])
            key=a[:i]
            if key in probs:
                check(probs[key]==v, "inconsistent prefix score")
            else:
                probs[key]=v
    for key,x in list(probs.items()):
        if key:
            lo,hi=exp_bounds(x)
            probs[key]=max(F(0),lo-pad),min(F(1),hi+pad)
    probs.update({k:(v,v) for k,v in leaves.items()})
    out={}
    for prefix,(lo,hi) in probs.items():
        if len(prefix)<6:
            children=[v for k,v in probs.items() if k and k[:-1]==prefix]
            lower=lo-sum(v[1] for v in children)
            upper=hi-sum(v[0] for v in children)
            check(children and lower>=0, "incompatible or too uncertain prefix masses")
            out[prefix]=(lower,upper)
    check(sum(lo for lo,hi in out.values())<=1-sum(leaves.values())<=
          sum(hi for lo,hi in out.values()),"exit mass inconsistent")
    return out


def extremum(prefix,c,u,op):
    """Extremize c+sum_i u_i with first exit immediately after prefix."""
    j=len(prefix)
    v=c+sum(axis[a] for a,axis in zip(prefix,u))+u[j][None]
    # All subsequent coordinates are unconstrained. Gripper always has a known level.
    return v+sum(op(x for a,x in axis.items() if a is not None or i+1<len(u))
                 for i,axis in enumerate(u) if i>j)


def refine(A,S,tree):
    f,fu=hb.profile(A,S['lower'],False)
    g,gu=hb.profile(A,S['upper'],True)
    gap=[{x:b[x]-a[x] for x in a} for a,b in zip(fu,gu)]
    lower,upper=[F(S[k]['hx'],S['denominator']*S[k]['det']) for k in ('lower','upper')]
    omega=upper-lower
    outside=F(0)
    for prefix,(_,r) in tree.items():
        fmin=extremum(prefix,f,fu,min)
        gmax=extremum(prefix,g,gu,max)
        maxgap=extremum(prefix,g-f,gap,max)
        check(fmin<=0 and gmax>=1 and maxgap>=1,"off-grid bounds")
        lower+=r*fmin
        upper+=r*gmax
        omega+=r*maxgap
        outside+=r*(len(A[0])-1-len(prefix))
    previous=S['global']
    lo=max(F(previous['global_lower']),lower)
    hi=min(F(previous['global_upper']),upper)
    cap=min(F(previous['global_omega_cap']),hi-lo,omega)
    check(0<=F(S['omega_exact'])<=cap<=1,"invalid global cap")
    return dict(global_lower=lo,global_upper=hi,global_omega_cap=cap,
                outside_mass_cap=min(F(1),outside))


def run(source,out,pad):
    checks=json.loads((out/'inputs.json').read_text())
    check(all(hb.digest(source/k)==v for k,v in checks.items()),"inputs changed")
    tree=exit_tree(hb.nb.read(source/'scores.csv'),pad)
    data=json.loads((out/'exact.json').read_text())
    A=data['actions']
    rows=[]
    proof=dict(prefix_mass_pad=str(pad),exit_tree=[
        dict(prefix=k,lower=str(a),upper=str(b)) for k,(a,b) in tree.items()])
    for t,e in itertools.product(hb.TIMES,hb.EVENTS):
        key=f'{t}_{e}'
        S=data[key]
        vals=refine(A,S,tree)
        proof[key]={k:str(v) for k,v in vals.items()}
        rows.append(dict(ms=t,event=e,omega=float(F(S['omega_exact'])),
                         **{k:float(v) for k,v in vals.items()}))
    check(not (out/'prefix_bounds.csv').exists() and not (out/'prefix_exact.json').exists(),
          "use an output directory with only high_bounds.py results")
    hb.as_csv(out/'prefix_bounds.csv',rows)
    (out/'prefix_exact.json').write_text(json.dumps(proof,indent=2)+'\n')
    print((out/'prefix_bounds.csv').read_text())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=hb.HERE.parent/'high')
    ap.add_argument('--out',type=Path,required=True,help='directory holding high_bounds.py results')
    ap.add_argument('--pad',type=F,default=F('1e-12'),help='per-prefix absolute mass tolerance')
    args=ap.parse_args()
    run(args.source,args.out,args.pad)
