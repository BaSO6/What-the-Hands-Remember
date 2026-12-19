"""Extremal scalar expectations at fixed marginals on measured DEV supports.

No model probabilities are used. The unobserved joint commands never receive
physical labels or probabilities in these calculations.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import warnings

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy
from scipy.optimize import linprog, linear_sum_assignment, OptimizeWarning

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "ActionGeometry"
MANIFEST = "5c0d952fea96b5b8d1ae7bf11b3093e0bc7653f70b1bf9cc8f30b7cae36fb596"
TOL = 1e-9
AXES = ("x", "y", "z", "rx", "ry", "rz", "g")
KEYS = ("c00", "c01", "c10", "c11")
SIGNS = np.array([1, -1, -1, 1])
UNIFORM4 = np.full(4, .25)


def check(cond, message):
    if not cond:
        raise ValueError(message)


def incidence(actions):
    """Rows sorted by coordinate, then by numeric command level, all rows kept."""
    a = np.asarray(actions, dtype=float)
    check(a.ndim == 2 and min(a.shape) > 0 and np.isfinite(a).all(), "invalid action grid")
    check(len(a) == len(np.unique(a, axis=0)), "aggregate command aliases first")
    return np.vstack([col == val for col in a.T for val in np.unique(col)]).astype(float)


def four_cell(h, x=.5, y=.5):
    """Return sharp bounds and width with P(first=1)=x, P(second=1)=y."""
    h = np.asarray(h, dtype=float)
    check(h.shape == (4,) and np.isfinite(h).all() and 0<=x<=1 and 0<=y<=1, "invalid table")
    intercept = h @ np.array([1-x-y, y, x, 0.])
    slope = h @ SIGNS
    lo, hi = sorted(intercept + slope*np.array([max(0.,x+y-1), min(x,y)]))
    return float(lo), float(hi), float(hi-lo)


def solve(C, prior, h):
    """Use a feasible prior only to specify the equality target m=C@prior.

    Dual certificates use the original h. Lower satisfies C.T@dual <= h,
    upper satisfies C.T@dual >= h. C stacks all one-coordinate incidences.
    """
    C, prior, h = [np.asarray(z, dtype=float) for z in (C, prior, h)]
    check(C.ndim == 2 and C.shape[1] == len(h) and prior.shape == h.shape == (len(h),)
          and all(np.isfinite(z).all() for z in [C,prior,h]) and np.min(prior)>=0
          and abs(prior.sum()-1)<1e-12, "invalid LP inputs")
    m = C @ prior
    ends = []
    for sign in (1., -1.):
        # HiGHS accepts threads, though scipy doesn't recognize it as a wrapper option.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected: .*threads.*",
                                    category=OptimizeWarning)
            opt = linprog(sign*h, A_eq=C, b_eq=m, bounds=(0,None), method="highs-ds",
                          options={"threads":1, "primal_feasibility_tolerance":1e-10,
                                   "dual_feasibility_tolerance":1e-10})
        check(opt.success, opt.message)
        p = opt.x
        dual = opt.eqlin.marginals*sign
        residual = max(float(-p.min()), float(np.max(abs(C@p-m))), abs(p.sum()-1))
        violation = max(0.,float(np.max(sign*(C.T@dual-h))))
        gap = float(abs(h@p - m@dual))
        check(residual<TOL and violation<TOL and gap<TOL, "unverified LP certificate")
        ends.append(dict(value=float(h@p), p=p.tolist(), dual=dual.tolist(),
                         primal_error=float(residual), dual_error=violation, gap=gap))
    lower, upper = ends
    width = upper["value"] - lower["value"]
    check(width>=-TOL and lower["value"]-TOL<=h@prior<=upper["value"]+TOL, "inverted LP range")
    return dict(m=m.tolist(), prior=prior.tolist(), h=h.tolist(),
                lower=lower, upper=upper, omega=max(0.,width))


def metrics(sol):
    a,b = sol["lower"],sol["upper"]
    return dict(lower=a["value"], upper=b["value"], omega=sol["omega"],
                minimax_abs=sol["omega"]/2,
                **{k:max(a[k],b[k]) for k in ("primal_error","dual_error","gap")})


def verified_source(root):
    manifest = (root/"SHA256SUMS").read_bytes()
    sha = lambda data:hashlib.sha256(data).hexdigest()
    check(sha(manifest)==MANIFEST, "unexpected ActionGeometry input manifest")
    files = {file:code for code,file in (r.split("  ",1) for r in manifest.decode().splitlines())}
    def read(path):
        content = (root/path).read_bytes()
        check(sha(content)==files[path], f"corrupted input {path}")
        return content.decode().splitlines()
    return read, files


def controls(read):
    design = defaultdict(dict)
    for r in map(json.loads,read("data/commands.jsonl")):
        design[r["world"]][r["id"]] = r
    tables = defaultdict(list)
    for t in csv.DictReader(read("data/tables.csv")):
        tables[t["world"]].append(t)
    check(len(design)==40 and set(tables)==set(design), "worlds incomplete")
    return design,tables


def analyze_worlds(read, files):
    design, tables = controls(read)
    cells, supports, certs = [], [], {}
    for world, visible in sorted(design.items()):
        sim = json.loads(read(f"physics/{world}.json")[0])
        obs = sim["responses"]
        check(sim["design_sha256"]==files["data/commands.jsonl"]
              and sim["world"]==world and set(obs)==set(visible) and len(obs)==56
              and sim["reset_exact"] and sim["reverse_bitwise"], "invalid physics")
        worst=np.max(list(sim["errors"].values()),axis=0)
        check(len(sim["errors"])==9 and np.array_equal(worst,sim["worst"])
              and bool(worst[0]<=1e-10)==sim["state_1e10"]
              and bool((worst<=sim["limits"]).all())==sim["local_ok"], "invalid controls")
        info=dict(world=world,tick=sim["tick"],strict=int(sim["state_1e10"] and sim["local_ok"]),
                  local=int(sim["local_ok"]))
        H = {k:int(bool(v["touch"])) for k,v in obs.items()}
        check(all(H[k]==int(bool(obs[k]["cold_touch"])) for k in H),"cold contact disagreement")
        patterns = defaultdict(list)
        for t in tables[world]:
            ids=[t[key] for key in KEYS]
            i,j = AXES.index(t["i"]),AXES.index(t["j"])
            a=np.asarray([visible[k]["action"] for k in ids])
            check(int(t["tick"])==sim["tick"] and all(visible[k]["tick"]==sim["tick"] for k in ids)
                  and i<j and np.flatnonzero(a[1]!=a[0]).tolist()==[j]
                  and np.flatnonzero(a[2]!=a[0]).tolist()==[i]
                  and np.array_equal(a[3],np.where(a[2]!=a[0],a[2],a[1])), "bad four-cell support")
            h=np.array([H[k] for k in ids])
            sol=solve(incidence(a),UNIFORM4,h)
            lo,hi,omega=four_cell(h)
            measure=metrics(sol)
            diff=max(abs(z-measure[name]) for z,name in
                     zip((lo,hi,omega),("lower","upper","omega")))
            check(diff<TOL and abs(omega-abs(h@SIGNS)/2)<TOL,"four-cell disagreement")
            bins=int(t["bins"])
            patterns[bins].append(ids)
            cells.append({**info,**t, "h_bits":"".join(map(str,h)), "contrast":int(h@SIGNS),
                          "closed_omega":omega,"max_disagreement":diff,**measure})
        check(set(patterns)=={1,8} and all(len(v)==21 for v in patterns.values()),"missing scale")
        menus={b:set(itertools.chain.from_iterable(patterns[b])) for b in (1,8)}
        check(len(menus[1])==len(menus[8])==29 and menus[1]|menus[8]==set(visible),"bad menus")
        for name, scales in (("1",[1]),("8",[8]),("mixed",[1,8])):
            ids=sorted(set.union(*(menus[b] for b in scales)))
            a=np.array([visible[k]["action"] for k in ids])
            origin = visible[patterns[1][0][0]]["action"]
            # First choose an allowed amplitude uniformly, then one of its 29 commands.
            prior=np.array([sum(k in menus[b] for b in scales)/(29*len(scales)) for k in ids])
            check(np.allclose(prior@(a!=origin),7/29,rtol=0,atol=TOL), "unequal change budget")
            h=np.array([H[k] for k in ids])
            C=incidence(a)
            rank=int(np.linalg.matrix_rank(C))
            basis=[]
            for b in scales:
                for keys in patterns[b]:
                    move=np.zeros(len(ids))
                    move[[ids.index(k) for k in keys]]=SIGNS
                    basis.append(move)
            basis=np.array(basis)
            check(len(ids)-rank==len(basis)==np.linalg.matrix_rank(basis)
                  and not (basis @ C.T).any(), "moves do not span restricted kernel")
            sol=solve(C,prior,h)
            check((sol["omega"]>TOL)==bool((basis@h).any()),"restricted sufficiency disagreement")
            key=f"{world}/scale-{name}"
            certs[key]=dict(ids=ids,actions=a.tolist(),**sol)
            supports.append(dict(**info,scale=name,n=len(ids),rank=rank,nullity=len(ids)-rank,
                                 reference=float(prior@h),cert=key,**metrics(sol)))
    return cells,supports,certs


def study_mug(read):
    by_time=defaultdict(dict)
    for row in csv.DictReader(read("results/mug.csv")):
        if row["world"].endswith("_26_t06"):
            idx=(-int(row["rx_bins"]),int(row["ry_bins"]))
            at=int(row["ms"])
            check(idx not in by_time[at] and int(row["tick"])==44, "bad mug key")
            by_time[at][idx]=int(row["left_mug"])
    ids=list(itertools.product(range(13),repeat=2))
    C=incidence(ids)
    check(set(by_time)==set(range(50,251,50)), "bad mug times")
    records,certs=[],{}
    for ms,resp in sorted(by_time.items()):
        check(set(resp)==set(ids) and set(resp.values())<={0,1},"bad mug surface")
        h=np.array([resp[idx] for idx in ids])
        sol=solve(C,np.full(169,1/169),h)
        key=f"26_t06/{ms}ms"
        certs[key]=dict(ids=ids,**sol)
        H=h.reshape(13,13)
        perms={}
        for name,sign in (("lower",1),("upper",-1)):
            row,col=linear_sum_assignment(sign*H)
            check(np.array_equal(row,np.arange(13)) and len(set(col))==13 and
                  abs(H[row,col].mean()-sol[name]["value"])<TOL,"assignment certificate")
            perms[name+"_hits"]=int(H[row,col].sum())
            certs[key][name+"_permutation"]=col.tolist()
        records.append(dict(world="26_t06",ms=ms,n=169,rank=int(np.linalg.matrix_rank(C)),
                            reference=float(h.mean()),cert=key,**perms,**metrics(sol)))
    return records,certs


def summarize(cells, supports, mug):
    all_rows=cells+supports+mug
    result=dict(input_manifest=MANIFEST, numpy=np.__version__, scipy=scipy.__version__,
                n_optimizations=2*len(all_rows),
                max_errors={k:max(r[k] for r in all_rows) for k in ("primal_error","dual_error","gap")},
                max_closed_vs_lp=max(r["max_disagreement"] for r in cells))
    for key in ("strict","local"):
        group={}
        for b in ("1","8","all"):
            rows=[r for r in cells if r[key] and (b=="all" or r["bins"]==b)]
            positive=[r for r in rows if r["omega"]>TOL]
            group[f"cells_{b}"]=dict(n=len(rows),positive=len(positive),
                   positive_worlds=len({r["world"] for r in positive}),
                   histogram=dict(Counter(r["closed_omega"] for r in rows)))
        for b in ("1","8","mixed"):
            rows=[r for r in supports if r[key] and r["scale"]==b]
            pos={r["world"][-6:]:r["omega"] for r in rows if r["omega"]>TOL}
            group[f"menu_{b}"]=dict(n=len(rows),positive=len(pos),by_world=pos)
        result[key]=group
    result["mug_uniform_13"]=mug
    return result


def run(root, out):
    read, files=verified_source(root)
    cells,supports,certs=analyze_worlds(read,files)
    mug,other=study_mug(read)
    report=summarize(cells,supports,mug)
    out.mkdir(parents=True,exist_ok=False)
    for file,rows in (("four_cell",cells), ("menus",supports), ("mug",mug)):
        with (out/(file+".csv")).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with (out/"certificates.json").open("x") as f:
        json.dump({**certs,**other},f,allow_nan=False,separators=(",",":"))
    text=json.dumps(report,indent=2,allow_nan=False)
    (out/"summary.json").write_text(text+"\n")
    print(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",default=SOURCE,type=Path)
    parser.add_argument("--out",required=True,type=Path,help="new directory")
    args=parser.parse_args()
    run(args.source,args.out)
