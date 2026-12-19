"""Sharp contact ranges under measured absolute masses on a fixed support.

All LP and move certificates use integers. Read input CSV decimal strings as
exact rationals; this certifies the calculation, not model numerical accuracy.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import lcm
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORLDS=("21_t01","22_t02","26_t06","35_t05")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def incidence(rows):
    """Independent marginal rows for a grid containing a reference and singles."""
    axes=list(zip(*rows))
    return [[1]*len(rows)]+[[int(x==level) for x in a] for a in axes
                            for level in sorted(set(a)) if level!=a[0]]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def masses(p):
    q=[Fraction(v) for v in p]
    check(min(q)>=0 and 0<sum(q)<=1,"expected positive absolute event mass <= 1")
    D=lcm(*(v.denominator for v in q))
    return [int(v*D) for v in q],D


def sharp(C,base,h,sign):
    """Fraction-free primal simplex with identity phase I and Bland pivots.

    R = d B^{-1} [C | I | C base], d=abs(det(B)). RHS is in integer
    mass units. The initial basis consists solely of artificial variables.
    """
    m,n=len(C),len(base)
    check(sign in (-1,1) and len(h)==n and all(len(r)==n for r in C), "bad LP")
    R=[row+[int(i==j) for j in range(m)]+[dot(row,base)] for i,row in enumerate(C)]
    basis=list(range(n,n+m))
    d=1
    steps=0

    def pivot(k,j):
        nonlocal d,steps
        a=R[k][j]
        check(a!=0 and (a>0 or R[k][-1]==0),"infeasible pivot")
        if a<0:
            R[k]=[-w for w in R[k]]
            a=-a
        for i in range(m):
            if i==k:
                continue
            b=R[i][j]
            if b!=0:
                R[i]=[(a*w-b*v)//d for w,v in zip(R[i],R[k])]
            elif a!=d:
                R[i]=[a*w//d for w in R[i]]
        d=a
        basis[k]=j
        steps+=1
        check(steps<50000,"unexpectedly many pivots")

    def maximize(cost):
        while True:
            weights=[(cost[b],R[k]) for k,b in enumerate(basis) if cost[b]]
            entering=next((j for j,c in enumerate(cost)
                           if c*d>sum(w*r[j] for w,r in weights)),None)
            if entering is None:
                return
            k=None
            for i,r in enumerate(R):
                if r[entering]>0:
                    if k is None:
                        k=i
                    else:
                        diff=r[-1]*R[k][entering]-R[k][-1]*r[entering]
                        if diff<0 or (diff==0 and basis[i]<basis[k]):
                            k=i
            check(k is not None,"unbounded")
            pivot(k,entering)

    maximize([0]*n+[-1]*m)
    for k,b in enumerate(basis):
        if b>=n:
            check(R[k][-1]==0,"infeasible")
            j=next((j for j in range(n) if R[k][j]!=0),None)
            check(j is not None,"dependent constraint")
            pivot(k,j)
    maximize([sign*x for x in h])
    x=[0]*n
    for k,b in enumerate(basis):
        x[b]=R[k][-1]
    y=[sum(h[b]*R[k][n+i] for k,b in enumerate(basis)) for i in range(m)]
    rhs=[dot(row,base) for row in C]
    check(min(x)>=0 and [dot(row,x) for row in C]==[d*v for v in rhs],
          "primal certificate failed")
    check(all(sign*(dot(col,y)-d*t)>=0 for col,t in zip(zip(*C),h)),
          "dual certificate failed")
    check(dot(h,x)==dot(y,rhs),"primal dual integer gap")
    return dict(det=d,x=x,y=y,hx=dot(h,x),pivots=steps)


def bound(actions,probs,h,rectangles):
    n=len(actions)
    check(n==len(h)==len(probs)==len(set(map(tuple,actions))),"invalid support")
    check(set(h)<={0,1},"expected binary responses")
    h=list(map(int,h))
    C=incidence(actions)
    base,D=masses(probs)
    M=sum(base)
    lo=sharp(C,base,h,-1)
    hi=sharp(C,base,h,1)
    start=Fraction(dot(base,h),D)
    lower=Fraction(lo["hx"],D*lo["det"])
    upper=Fraction(hi["hx"],D*hi["det"])
    check(lower<=start<=upper,"prior out of range")
    moves={"up":(0,None),"down":(0,None)}
    count=0
    for rect in rectangles:
        a,b,c,d=rect
        check(len(set(rect))==4 and all(
            sorted([actions[a][i],actions[d][i]])==sorted([actions[b][i],actions[c][i]])
            for i in range(len(actions[0]))),"invalid marginal move")
        I=h[a]-h[b]-h[c]+h[d]
        count+=1
        for step in (min(base[b],base[c]),-min(base[a],base[d])):
            delta=I*step
            label="up" if delta>0 else "down"
            if abs(delta)>moves[label][0]:
                moves[label]=(abs(delta),dict(indices=rect,step=step,contrast=I))
    up=Fraction(moves["up"][0],D)
    down=Fraction(moves["down"][0],D)
    check(start+up<=upper and start-down>=lower,"single move beats optimum")
    vals=dict(mass=M/D,prior=float(start),lower=float(lower),upper=float(upper),
              down=float(start-lower),up=float(upper-start),omega=float(upper-lower),
              minimax_abs=float((upper-lower)/2),omega_over_mass=float((upper-lower)*D/M),
              single_down=float(down),single_up=float(up),rectangles=count)
    cert=dict(denominator=D,base=base,h=h,C=C,lower=lo,upper=hi,moves=moves,
              omega_exact=str(upper-lower))
    return vals,cert


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run(g1,out,lp=HERE/"results"):
    p,hits={},{}
    for r in read(g1/"commands.csv"):
        key=(r["world"][-6:],int(r["index"]))
        if key[0] in WORLDS:
            check(key not in p,"repeated command")
            p[key]=r["p"]
            check(Fraction(r.get("omitted_upper","0"))==0,"incomplete alias sum")
            if "hit" in r:
                hits[key]=int(r["hit"])
    mug={}
    for r in read(g1/"mug.csv"):
        idx=(int(r["u"]),int(r["v"]))
        check(idx not in mug,"repeated mug command")
        check(Fraction(r.get("omitted_upper","0"))==0,"incomplete mug alias sum")
        mug[idx]=r["p"]
    saved=json.loads((lp/"certificates.json").read_text())
    tables=read(lp/"four_cell.csv")
    records=[]
    certs={}
    for w in WORLDS:
        key,=[k for k in saved if k.endswith(w+"/scale-mixed")]
        s=saved[key]
        ids=s["ids"]
        if hits:
            check([hits[w,int(k.split("/")[-1])] for k in ids]==s["h"],"mismatched labels")
        boxes=[[ids.index(r[k]) for k in ("c00","c01","c10","c11")] for r in tables
               if r["world"].endswith(w) and int(r["strict"])]
        check(len(boxes)==42 and len(ids)==56,"missing strict support")
        vals,cert=bound(s["actions"],[p[w,int(k.split("/")[-1])] for k in ids],s["h"],boxes)
        certs[key]=dict(ids=ids,**cert)
        records.append(dict(world=w,event="any_finger",ms=50,n=56,cert=key,**vals))
    for ms in range(50,251,50):
        key=f"26_t06/{ms}ms"
        s=saved[key]
        ids=list(map(tuple,s["ids"]))
        check(set(ids)==set(mug) and len(ids)==169,"missing mug support")
        index={a:i for i,a in enumerate(ids)}
        boxes=([index[x,y] for x in xx for y in yy] for xx in combinations(range(13),2)
               for yy in combinations(range(13),2))
        vals,cert=bound(ids,[mug[k] for k in ids],s["h"],boxes)
        certs[key]=dict(ids=ids,**cert)
        records.append(dict(world="26_t06",event="left_mug",ms=ms,n=169,cert=key,**vals))
    out.mkdir(parents=True,exist_ok=False)
    with (out/"bounds.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    paths=[g1/"commands.csv",g1/"mug.csv",lp/"certificates.json",lp/"four_cell.csv"]
    (out/"inputs.json").write_text(json.dumps({str(t.name):sha256(t.read_bytes()).hexdigest()
                                               for t in paths},indent=2)+"\n")
    (out/"exact.json").write_text(json.dumps(certs,separators=(",",":")))
    print((out/"bounds.csv").read_text())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--g1",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run(args.g1,args.out)
