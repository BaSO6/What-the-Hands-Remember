"""Independent G1 arithmetic audit. Run with -B from Robot, no model or simulator.

Load saved BF16 rows via torch, evaluate one row at a time with NumPy float64.
Multiply conditional probabilities along the prefix tree, then pool by the
actual decoder equivalence classes. Checks stop at the archived logits and
labels, so they do not test model inference or simulation reproducibility.
"""
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '1'
import csv
import hashlib
import itertools as it
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
GEOM = HERE.parent/'ActionGeometry'
RAW = HERE.parents[1]/'work/e1/raw'
STORE = HERE.parents[1]/'work/g12'
G1, HIGH = HERE/'g1', HERE/'high'
AX = 'x y z rx ry rz g'.split()
MUG = '26_t06'
ERR = defaultdict(float)
COUNT = Counter()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, size=None):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if size is not None:
        need(len(rows) == size, (path, size))
    return rows


def verify(row, **fields):
    for k, v in fields.items():
        if isinstance(v, (float, np.floating)):
            z = float(row[k])
            # Subtractive differences near zero require an absolute tolerance.
            # All probability fields, including rare tails, use relative error.
            atol = 2e-12 if k.startswith('l') else 5e-15 if k in ('missed_mass','delta','TV') else 0.
            need(math.isclose(z, v, rel_tol=2e-12, abs_tol=atol), (k, z, v))
            if k == 'p' and v > 0:
                ERR['relative'] = max(ERR['relative'], abs(z-v)/v)
                ERR['absolute'] = max(ERR['absolute'], abs(z-v))
        else:
            need(row[k] == str(v), (k, row[k], v))


def decoder():
    meta = read(RAW/'runs/preflight/environment.json')
    for name in ['config.json', 'dataset_statistics.json', 'generation_config.json']:
        ref, = [v for k,v in meta['assets'].items() if Path(k).name == name]
        need(digest(STORE/'model'/name) == ref['sha256'], name)
    cfg = read(STORE/'model/config.json')
    stats = read(STORE/'model/dataset_statistics.json')['libero_10']['action']
    vocab = cfg['text_config']['vocab_size']
    edges = np.linspace(-1., 1., cfg['n_action_bins'])
    d = vocab - cfg['pad_to_multiple_of'] - np.arange(vocab) - 1
    norm = ((edges[1:] + edges[:-1])/2)[np.clip(d, 0, len(edges)-2)]
    lo, hi = np.array(stats['q01']), np.array(stats['q99'])
    commands = np.where(stats['mask'], .5*(norm[:, None]+1)*(hi-lo)+lo, norm[:, None])
    commands[:, 6] = -np.sign(2*commands[:, 6]-1)
    need(vocab == 32064 and read(STORE/'model/generation_config.json')['eos_token_id'] == 2, 'vocab')
    need(set(commands[:, 6]) == {-1., 1.} and commands[2, 6] == -1., 'gripper')
    return commands


DEC = decoder()
BAND = np.arange(31744, 32000)
ALIASES = {a: np.flatnonzero(DEC[:, 0] == DEC[a, 0]).tolist() for a in BAND}
need(all(np.all(DEC[v, :6] == DEC[k, :6]) for k,v in ALIASES.items()), 'axis aliases')
GRIP = {g: np.flatnonzero(DEC[:, 6] == g) for g in (-1, 1)}


def decode(t):
    return tuple(DEC[t, np.arange(7)])


def load(path, record):
    x = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    need(x['input_record'] == record and x['n'] > 256, ('source', path))
    keys, data = x['nodes'], x['logits']
    need(keys == sorted(set(keys)) and keys[0] == () and data.dtype == torch.bfloat16
         and data.shape == (len(keys), len(DEC)), ('layout', path))
    return dict(zip(keys, data.unbind()))


def common(a, b):
    shared = a.keys() & b.keys()
    need(shared and all(torch.equal(a[t], b[t]) for t in shared), 'logits on overlapping prefixes')
    COUNT['overlap'] += len(shared)


def probs(row):
    x = row.double().numpy()
    need(np.isfinite(x).all(), 'logits')
    p = np.exp(x-x.max())
    return p / p.sum()


def tree(data, name=None, prefix_csv=None):
    # Retain prefix masses, final action-band probabilities and both
    # full-vocabulary terminal events. Never store the whole FP64 trie.
    mass, ends, pred, gaps = {(): 1.}, {}, {}, {}
    children = defaultdict(list)
    for t in data:
        if t:
            children[t[:-1]].append(t)
    for t, row in data.items():
        p = probs(row)
        for child in children[t]:
            mass[child] = mass[t]*p[child[-1]]
        if len(t) == 6:
            ends[t] = (p[BAND], {g: p[idx].sum() for g,idx in GRIP.items()})
        if prefix_csv is not None:
            r = next(prefix_csv)
            top = int(p.argmax())
            second = int(r['top2'])
            z = row.double().numpy()
            need(0 <= second < len(z) and second != top and z[second] == np.partition(z, -2)[-2], 'top2')
            pred[t] = top
            gaps[t] = z[top]-z[second]
            verify(r, world=name, consumed=' '.join(map(str,t)), position=len(t)+1,
                   top1=top, gap=gaps[t], eos=p[2], band=p[BAND].sum())
            COUNT['prefixes'] += 1
    need(set(mass) == set(data), 'prefix closure')
    return mass, ends, pred, gaps


def check_event(tr, row, t):
    mass, ends, _, _ = tr
    # An early EOS would leave prompt token 29871 within the first six
    # decoded coordinates. No tested command contains that upper endpoint.
    need(len(t) == 7 and all(a in BAND for a in t)
         and all(DEC[a, j] != DEC[29871, j] for j,a in enumerate(t[:6])), t)
    x, g = t[:6], decode(t)[6]
    paths = list(it.product(*(ALIASES[a] for a in x)))
    p = math.fsum(mass[h]*ends[h][1][g] for h in paths)
    if len(paths) > 1:
        need(len(paths) == 65 and x[2] == 31999, 'unexpected alias')
        COUNT['expanded'] += 1
    last = ends[x][0]
    band = mass[x]*last[DEC[BAND, 6] == g].sum()
    seq = mass[x]*last[t[-1]-BAND[0]]
    chain = [mass[t[:j]] for j in range(7)] + [seq]
    verify(row, p=p, logp=math.log(p), omitted_upper=0., paths=len(paths),
           p_band=band, p_seq=seq, logp6=math.log(mass[x]),
           **{f'lp{i+1}':math.log(b/a) for i,(a,b) in enumerate(zip(chain, chain[1:]))})
    return p, band


def check_high(ordinary, record):
    probe = load(STORE/'high/probe/26_t06.pt', record)
    data = load(STORE/'high/main/26_t06.pt', record)
    for a,b in it.combinations([ordinary, probe, data], 2):
        common(a,b)
    xyz = tuple(record['token_ids'][:3])
    px = probs(probe[xyz])
    rx = sorted(np.argsort(-px, kind='stable')[:2].tolist())
    need({k for k in probe if len(k) == 5} ==
         {xyz+(i,j) for i in rx for j in range(31746,31999)}, 'probe coverage')
    xy = np.array([px[i]*probs(probe[xyz+(i,)]) for i in rx])
    ry = np.argsort(-xy.sum(0), kind='stable')[:12].tolist()
    z = sum(xy[k,j]*probs(probe[xyz+(i,j)]) for k,i in enumerate(rx) for j in ry)
    rz = np.argsort(-z, kind='stable')[:6].tolist()
    paths = [xyz+r for r in it.product(rx, ry, rz, (31872,31744))]
    need(len(set(map(decode, paths))) == 288, 'duplicate commands')
    need(set(data) == {t[:j] for t in paths for j in range(7)}, 'high prefix coverage')
    tr = tree(data)
    p = []
    for i,(t,a,b) in enumerate(zip(paths, table(HIGH/'design.csv',288), table(HIGH/'scores.csv',288))):
        for r in (a,b):
            verify(r, id=i, **dict(zip(AX,t)))
        p.append(check_event(tr,b,t)[0])
    check_replacements(np.array(p).reshape(2,12,6,2))
    return math.fsum(p)


def check_replacements(p):
    proof = read(HIGH/'physics_checks.json')
    for s in ('physics','design'):
        need(proof[s+'_sha256'] == digest(HIGH/(s+'.csv')), s)
    h = {(int(r['id']),int(r['ms'])): int(r['mug']) for r in table(HIGH/'physics.csv',1440)}
    need(len(h) == 1440 and set(h.values()) == {0,1}, 'high labels')
    reps = table(HIGH/'replacements.csv',288)
    fact = table(HIGH/'factorization.csv',40)
    modes = {'product': [(j,) for j in range(4)]}
    for i,axis in enumerate(AX[3:]):
        modes['separate_'+axis] = [(i,),tuple(j for j in range(4) if j != i)]
        if i:
            modes['rx_'+axis] = [(0,i),tuple(j for j in (1,2,3) if j != i)]
    m = p.sum()
    seen = set()
    for name,blocks in modes.items():
        q = np.full_like(p,m)
        for block in blocks:
            q *= p.sum(axis=tuple(j for j in range(4) if j not in block),keepdims=True)/m
        for i,r in enumerate(reps):
            verify(r, id=i, p=p.flat[i], **{name:q.flat[i]})
        for r in fact:
            if r['replacement'] != name:
                continue
            ms = int(r['ms'])
            seen.add((name,ms))
            mask = np.array([h[i,ms] for i in range(288)],dtype=bool)
            a, b = p.ravel()[mask].sum(), q.ravel()[mask].sum()
            verify(r, mass=m, prior=a, new=b, delta=b-a, conditional_prior=a/m, conditional_new=b/m,
                   marginal_residual=0, TV=np.abs(p-q).sum()/2)
    need(len(seen) == 40, 'factorization coverage')


def run():
    manifest = RAW.parent/'SHA256SUMS.txt'
    need(digest(manifest) == '3e293b82f29289b20a47fac5078517444c9a6e2f6d2af1eb1d99a1468692887a',
         'E1 input manifest')
    hashes = {p:h for h,p in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    def trusted(path):
        need(digest(path) == hashes[path.relative_to(RAW.parent).as_posix()], path)
    trusted(RAW/'E1_FREEZE.json')
    trusted(RAW/'runs/preflight/environment.json')
    worlds = read(RAW/'E1_FREEZE.json')['worlds']
    source = GEOM/'data/commands.jsonl'
    source_hash = digest(source)
    cmds = list(map(json.loads, source.read_text().splitlines()))
    old = table(GEOM/'data/tables.csv',1680)
    need(len(worlds) == 40 and len(cmds) == 2240, 'DEV coverage')
    wr = table(G1/'worlds.csv',40)
    cr = table(G1/'commands.csv',2240)
    pr = iter(table(G1/'prefixes.csv'))
    tab = table(G1/'tables.csv',1680)
    for j,w in enumerate(worlds):
        world = w['world']
        name = world[-6:]
        folder, = (RAW/'runs').glob('e1_dev40_*/'+world)
        trusted(folder/'RESULTS.json')
        trusted(folder/'A_native.jsonl')
        tick = read(folder/'RESULTS.json')['trigger_tick']
        with (folder/'A_native.jsonl').open() as f:
            row = json.loads(next(it.islice(f,tick,None)))
        record = {k:row[k] for k in ('tick','token_ids','image_sha','pixel_tensor_sha','input_ids_sha')}
        phy = read(GEOM/'physics'/(world+'.json'))
        need(phy['world'] == world and tick == phy['tick'] == record['tick']
             and phy['design_sha256'] == source_hash, name)
        file, = [f for d in ['strict4','other36'] if (f:=STORE/d/(name+'.pt')).exists()]
        data = load(file,record)
        if name == '31_t01':
            expanded = load(STORE/'aliases'/file.name, record)
            common(data,expanded)
            need(data.keys() <= expanded.keys(), 'expanded keys')
            data = expanded
        tr = tree(data,name,pr)
        mass, ends, pred, gaps = tr
        expected, scores, hits = set(), {}, {}
        nominal = tuple(record['token_ids'])
        need(decode(nominal)==tuple(row['action']), ('nominal command',name))
        for k in range(56):
            a, r = cmds[j*56+k], cr[j*56+k]
            t = tuple(a['token_ids'])
            i = a['id']
            need(i == f'{world}/{k:02d}' and a['tick']==tick and a['world']==world
                 and decode(t)==tuple(a['action']) and (k or t==nominal), i)
            expected.update(it.product(*(ALIASES[v] for v in t[:6])))
            hits[i] = int(bool(phy['responses'][i]['touch']))
            verify(r, world=name, index=k, hit=hits[i], **dict(zip(AX,t)))
            scores[i] = check_event(tr,r,t)
        if name == MUG:
            grid = [r for r in table(GEOM/'results/mug.csv') if r['world']==world and int(r['ms'])==50]
            need(len(grid)==169,'mug data')
            for (u,v),r,a in zip(it.product(range(13),repeat=2),table(G1/'mug.csv',169),grid):
                t = nominal[:3]+(nominal[3]+u,nominal[4]-v)+nominal[5:]
                verify(a, tick=tick, rx_bins=-u, ry_bins=v, rx=decode(t)[3], ry=decode(t)[4])
                verify(r,u=u,v=v)
                expected.add(t[:6])
                check_event(tr,r,t)
            high_mass = check_high(data,record)
        need(expected == set(ends) and set(data) == {t[:i] for t in ends for i in range(7)},
             ('prefix support',name))
        nonzero, widths = 0, []
        for k in range(42*j,42*(j+1)):
            a, r = old[k], tab[k]
            verify(a,world=world,tick=tick)
            ids = [a['c'+b] for b in ('00','01','10','11')]
            p = [scores[i][0] for i in ids]
            interaction = sum(hits[i]*v for i,v in zip(ids,[1,-1,-1,1]))
            nonzero += int(bool(interaction))
            widths.append(abs(interaction)*(min(p[::3])+min(p[1:3])))
            verify(r,world=name,bins=a['bins'],i=a['i'],j=a['j'],I=interaction,
                   p00=p[0],p01=p[1],p10=p[2],p11=p[3],mass=sum(p),omega_absolute=widths[-1],
                   log_odds=math.log((p[0]*p[3])/(p[1]*p[2])))
        greedy = ()
        while greedy in pred:
            greedy += (pred[greedy],)
        COUNT['match'] += int(greedy==nominal)
        total = math.fsum(p for p,_ in scores.values())
        verify(wr[j],world=name,tick=tick,strict=int(phy['state_1e10']),local=int(phy['local_ok']),
               greedy_match=int(greedy==nominal),greedy_prefix=' '.join(map(str,greedy)),
               logged=' '.join(map(str,nominal)),min_logged_gap=min(gaps[nominal[:i]] for i in range(7)),
               menu_mass=total,menu_error_bound=0.,missed_mass=1-total,menu_band=sum(b for _,b in scores.values()),
               nominal=next(iter(scores.values()))[0],menu_touch_mass=sum(scores[i][0]*h for i,h in hits.items()),
               nonzero_interactions=nonzero,max_cell_omega=max(widths))
    need(next(pr,None) is None and COUNT['expanded']==42,'coverage')
    print('PASS | saved logits -> NumPy float64 | no new model or physics calls')
    print(f"DEV 40 worlds, 2240 commands, 1680 tables, {COUNT['prefixes']} prefixes, greedy agreement {COUNT['match']}/40")
    print(f"31_t01: {COUNT['expanded']} commands x 65 prefix aliases | all panels: {COUNT['overlap']} overlapping row pairs identical")
    print(f"26_t06: 169 mug cells, 288 high-grid commands, mass {high_mass:.15g}, 40 factorization rows")
    print(f"max |p - CSV| {ERR['absolute']:.3e}, max relative error {ERR['relative']:.3e}")


if __name__ == '__main__':
    run()
