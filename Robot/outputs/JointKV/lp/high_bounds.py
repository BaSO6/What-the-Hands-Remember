"""Exact LP bounds and all two-coordinate rectangles for a Cartesian command grid."""
import argparse
import collections
import csv
from fractions import Fraction as F
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

if __package__:
    from . import native_bounds as nb
else:
    import native_bounds as nb

HERE = Path(__file__).resolve().parent
AXES = ("x", "y", "z", "rx", "ry", "rz", "g")
TIMES = (50,100,150,200,250)
EVENTS = ("mug","hit")
check = nb.check


def enumerate_boxes(A):
    """Each 2D slice fixes every axis other than the pair being moved."""
    levels=[sorted(set(a)) for a in zip(*A)]
    check(math.prod(map(len,levels))==len(set(A))==len(A),"need full product")
    for i,j in itertools.combinations(range(len(levels)),2):
        slices=collections.defaultdict(dict)
        for k,a in enumerate(A):
            key=tuple(x for l,x in enumerate(a) if l not in (i,j))
            slices[key][a[i],a[j]]=k
        for s in slices.values():
            for xx in itertools.combinations(levels[i],2):
                for yy in itertools.combinations(levels[j],2):
                    yield (i,j),tuple(s[x,y] for x in xx for y in yy)


def profile(A,end,is_upper):
    """Shift one additive LP dual to g>=1 or f<=0 at every unmeasured cell."""
    vals=iter(F(v,end["det"]) for v in end["y"])
    intercept=next(vals)
    u=[]
    for axis in zip(*A):
        v={x:(F(0) if x==axis[0] else next(vals)) for x in sorted(set(axis))}
        shift=min(v.values()) if is_upper else max(v.values())
        intercept+=shift
        u.append({x:z-shift for x,z in v.items()})
    check(not list(vals),"unexpected dual dimension")
    for v in u:
        v[None]=max(F(0),1-intercept) if is_upper else min(F(0),-intercept)
    return intercept,u


def extremes_off(intercept,potentials):
    """Min/max on the complement. Group by index of first out-of-grid level."""
    extrema=[]
    # Last coordinate is a binary gripper command, both values covered.
    for k in range(len(potentials)-1):
        levels=[]
        for j,v in enumerate(potentials):
            levels.append([w for x,w in v.items() if (x is not None if j<k or
                          j==len(potentials)-1 else (x is None if j==k else True))])
        extrema.append([intercept+sum(op(v) for v in levels) for op in (min,max)])
    return min(a for a,b in extrema),max(b for a,b in extrema)


def global_bounds(actions,certificate):
    """Bound arbitrary re-couplings of the full marginals, allowing tail mass change."""
    S=certificate
    den=S["denominator"]
    missing=1-F(sum(S["base"]),den)
    low,high=[F(S[k]["hx"],den*S[k]["det"]) for k in ("lower","upper")]
    f,fu=profile(actions,S["lower"],False)
    g,gu=profile(actions,S["upper"],True)
    width_gap=[{x:b[x]-a[x] for x in a} for a,b in zip(fu,gu)]
    for action,label in zip(actions,S["h"]):
        check(f+sum(r[x] for r,x in zip(fu,action))<=label<=
              g+sum(r[x] for r,x in zip(gu,action)), "dual on-grid inequality")
    fmin,fmax=extremes_off(f,fu)
    gmin,gmax=extremes_off(g,gu)
    wmin,wmax=extremes_off(g-f,width_gap)
    check(fmax<=0 and gmin>=1 and wmin>=1, "dual off-grid inequality")
    low_global=max(F(0),low+missing*fmin)
    high_global=min(F(1),high+missing*gmax)
    cap=min(high_global-low_global,high-low+missing*wmax)
    check(0<=high-low<=cap<=1,"global bounds")
    return dict(global_lower=low_global,global_upper=high_global,global_omega_cap=cap,
                fmin=fmin,gmax=gmax,max_difference=wmax)


def as_csv(dest,rows,compressed=False):
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    body=buf.getvalue().encode()
    dest.write_bytes(gzip.compress(body,compresslevel=6,mtime=0) if compressed else body)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(source):
    design=nb.read(source/"design.csv")
    scores=nb.read(source/"scores.csv")
    proof=json.loads((source/"physics_checks.json").read_text())
    check(proof["strict_1e10"] and proof["reset_and_repeats_exact"] and proof["reverse_all_steps_exact"]
          and proof["physics_sha256"]==digest(source/"physics.csv")
          and proof["design_sha256"]==digest(source/"design.csv")
          and proof["world"].endswith("26_t06") and proof["tick"]==44, "physics audit")
    check(len(scores)==len(design)==288,"incomplete design")
    A=[]
    for i,(row,ref) in enumerate(zip(scores,design)):
        check(ref=={k:row[k] for k in ("id",*AXES)} and int(row["id"])==i,
              "score and physical action mismatch")
        a=tuple(int(row[k]) for k in AXES)
        check(all(31746<=k<=31998 for k in a[:-1]) and a[-1] in (31744,31872)
              and F(row['omitted_upper'])==0, "verify event aliases")
        A.append(a)
    check([len(set(v)) for v in zip(*A)]==[1,1,1,2,12,6,2],"grid cardinalities")
    p=[r["p"] for r in scores]
    labels={}
    for row in nb.read(source/"physics.csv"):
        k=int(row["ms"]),int(row["id"])
        flags={s:int(row[s]) for s in EVENTS}
        check(k not in labels and 0<=flags["mug"]<=flags["hit"]<=1, "invalid observations")
        labels[k]=flags
    check(len(labels)==1440, "incomplete responses")
    return A,p,labels


def ranges(ms,event,A,p,h,boxes):
    s,cert=nb.bound(A,p,h,[b for _,b in boxes])
    base,D=cert["base"],cert["denominator"]
    M=F(sum(base),D)
    qh=F(nb.dot(h,base),D)
    glob=global_bounds(A,cert)
    cert["global"]={k:str(v) for k,v in glob.items()}
    info=dict(ms=ms,event=event)
    cells=[]
    pair_rows=[]
    for (i,j),grp in itertools.groupby(boxes,key=lambda b:b[0]):
        data=[]
        pair=AXES[i]+"_"+AXES[j]
        for _,ids in grp:
            a,b,c,d=ids
            slope=h[a]-h[b]-h[c]+h[d]
            up_step=min(base[b],base[c])
            down_step=min(base[a],base[d])
            t=up_step*slope,-down_step*slope
            data.append(dict(i00=a,i01=b,i10=c,i11=d,
                        bits="".join(str(h[k]) for k in ids),contrast=slope,
                        down=-min(t),up=max(t),omega=max(t)-min(t)))
        best=max(data,key=lambda k:k["omega"])
        for r in data:
            r.update({k:r[k]/D for k in ("up","down","omega")})
            cells.append(dict(**info,pair=pair,**r))
        pair_rows.append(dict(**info,pair=pair,count=len(data),
                              nonzero=sum(r["contrast"]!=0 for r in data),
                              positive=sum(r["omega"]>0 for r in data),**best))
    best=max(pair_rows,key=lambda k:k["omega"])
    cert["max_box"]=best
    check(max(r["up"] for r in cells)==s["single_up"] and
          max(r["down"] for r in cells)==s["single_down"], "box sign mismatch")
    summary=dict(**info,**s,missing=float(1-M),native_min=float(qh),native_max=float(qh+1-M),
                 **{k:float(v) for k,v in glob.items()},
                 positive_rectangles=sum(r["omega"]>0 for r in cells),
                 best_pair=best["pair"],best_ids=" ".join(str(best[k]) for k in
                 ("i00","i01","i10","i11")),best_box=best["omega"])
    return summary,cert,cells,pair_rows


def run(source,out):
    A,p,labels=load(source)
    boxes=list(enumerate_boxes(A))
    check(len(boxes)==6336,"wrong rectangle count")
    all_ranges=[]
    cells=[]
    pairs=[]
    certs={"actions":A,"axes":AXES}
    for t,e in itertools.product(TIMES,EVENTS):
        h=[labels[t,i][e] for i in range(len(A))]
        summary,cert,details,by_pair=ranges(t,e,A,p,h,boxes)
        all_ranges.append(summary)
        certs[f"{t}_{e}"]=cert
        cells.extend(details)
        pairs.extend(by_pair)
        print(t,e,"M",summary["mass"],"prior",summary["prior"],"Omega",summary["omega"],
              "cap",summary["global_omega_cap"],"best",summary["best_pair"],summary["best_box"],flush=True)
    out.mkdir(exist_ok=False,parents=True)
    as_csv(out/"bounds.csv",all_ranges)
    as_csv(out/"by_pair.csv",pairs)
    as_csv(out/"rectangles.csv.gz",cells,True)
    (out/"exact.json").write_text(json.dumps(certs,separators=(",",":")))
    (out/"inputs.json").write_text(json.dumps({k:digest(source/k) for k in
              ("design.csv","scores.csv","physics.csv","physics_checks.json")},indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=HERE.parent/"high")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run(args.source,args.out)
