import csv, json, time, sys
from pathlib import Path
import numpy as np
def mm(x,y):
    ops={(1,1):'i,i->',(1,2):'i,ij->j',(2,1):'ij,j->i',(2,2):'ij,jk->ik',(3,1):'ijk,k->ij'}
    z=np.einsum(ops[x.ndim,y.ndim],x,y,optimize=False)
    assert np.isfinite(z).all()
    return z

from scipy.optimize import minimize
from scipy.special import expit
ROOT = Path(__file__).resolve().parent
A = np.array(['NOOP', 'X_POS', 'X_NEG', 'Y_POS', 'Y_NEG', 'Z_POS', 'Z_NEG'])
F = ['Task', 'TaskClock', 'StateOnly', 'StateHistory', 'Current', 'History', 'CurrentRGB', 'HistoryRGB', 'TokenHistory']
GOALS = ['S', 'W', 'D', 'J', 'Jind']

def read(p):
    return json.loads(p.read_text())

def write(p, r):
    p.write_text(json.dumps(r, indent=2, ensure_ascii=False, default=lambda x: x.tolist()))

def csvout(p, rows):
    with p.open('w', newline='') as f:
        c = csv.DictWriter(f, fieldnames=rows[0].keys())
        c.writeheader()
        c.writerows(rows)

def data():
    a = dict(np.load(ROOT / 'panel/inputs.npz', allow_pickle=False))
    w = read(ROOT / 'WORLD_MATRIX.json')
    assert all(((x['world'], x['task'], x['trigger_tick'], x['seed']) == (i, j, k, l) for (x, i, j, k, l) in zip(w, a['world'], a['task'], a['clock'], a['seed'])))
    assert len(w) == len(set(a['world'])) == len(set(a['seed'])) == 40
    y = np.array([[x['outcomes'][c]['success'] for c in A] for x in w], int)
    assert np.array_equal(y[:, 0], [x['y0'] for x in w]) and np.isin(y, [0, 1]).all()
    nominal = a['action'][:, -1]
    assert np.array_equal(a['cmd'][:, 0], nominal)
    assert np.allclose(a['cmd'][:, :, :3] - nominal[:, None, :3], 0.05 * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]), atol=1e-15, rtol=0)
    return (a, y, w)

def splits(a):
    t = a['task']
    for (scope, ix) in [('all', np.arange(len(t))), ('no02', np.flatnonzero(t != 2))]:
        for split in ['world', 'task']:
            key = t if split == 'task' else np.arange(len(t))
            for u in np.unique(key[ix]):
                tr = ix[key[ix] != u]
                te = ix[key[ix] == u]
                assert not set(tr) & set(te)
                if split == 'task':
                    assert not set(t[tr]) & set(t[te])
                else:
                    assert len(te) == 1 and sum(t[tr] == t[te][0]) == 3
                yield (scope, split, str(int(u)), tr, te)

def weights(t):
    (_, idx, n) = np.unique(t, return_inverse=True, return_counts=True)
    return 1 / (len(n) * n[idx])

def stdd(x, tr, w):
    m = mm(w, x[tr])
    s = np.sqrt(mm(w, (x[tr] - m) ** 2))
    return (x - m) / np.where(s > 1e-07, s, 1.0) * (s > 1e-07)

def features(a, tr, feature, rank=8):
    t = a['task']
    w = weights(t[tr])
    task = np.eye(10)[t]
    clock = stdd(a['clock'][:, None].astype(float), tr, w)
    tc = np.c_[task, clock]
    if feature == 'Task':
        return task
    if feature == 'TaskClock':
        return tc
    if feature == 'Clock':
        return clock
    n = len(t)
    states = np.concatenate((a['proprio'], a['action']), 2)

    def block(x):
        x = stdd(x.reshape(n, -1).astype(float), tr, w)
        return x / np.sqrt(max(1.0, mm(w, (x[tr] ** 2).sum(1))))
    if feature == 'TokenHistory':
        B = [block(a['token_ids'])]
    else:
        B = [block(states[:, -1])]
        if 'History' in feature:
            B.append(block(states[:, :-1] - states[:, [-1]]))
        if 'RGB' in feature:
            B.append(block(a['rgb'][:, -1]))
            if 'History' in feature:
                B.append(block(a['rgb'][:, :-1] - a['rgb'][:, [-1]]))
        if 'Latent' in feature:
            B.append(block(a['latent']))
    b = np.column_stack(B)
    z = b[tr] * np.sqrt(w[:, None])
    (val, u) = np.linalg.eigh(mm(z, z.T))
    ix = np.flatnonzero(val > 1e-10)[-rank:][::-1]
    v = mm(z.T, u[:, ix]) / np.sqrt(val[ix])
    latent = stdd(mm(b, v), tr, w)
    if feature in ('StateOnly', 'StateHistory'):
        return latent
    return np.c_[tc, latent]

def desc(x):
    h = np.c_[np.ones(len(x)), x]
    k = 7
    eye = np.eye(k)
    ix = (h[:, None, :, None] * eye[None, :, None, :]).reshape(len(x), k, -1)
    return np.concatenate([ix, np.broadcast_to(h[:, None, 1:], (len(x), k, x.shape[1])), np.ones((len(x), k, 1))], 2)

def fit(x, y, w, logistic=True, reg=0.01):
    x = x.reshape(-1, x.shape[-1])
    y = y.ravel()
    w = w.ravel()
    assert w.sum() > 0 and len(y) == len(w) == len(x)

    def fun(b):
        v = mm(x, b)
        if logistic:
            (loss, d) = (np.logaddexp(0, v) - y * v, expit(v) - y)
        else:
            (loss, d) = (0.5 * (v - y) ** 2, v - y)
        e = b.copy()
        e[-1] = 0
        return (float(mm(w, loss) + 0.5 * reg * mm(e, e)), mm(x.T, w * d) + reg * e)
    opt = minimize(fun, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'ftol': 1e-12, 'gtol': 1e-08, 'maxiter': 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return (opt.x, [int(opt.nit), float(opt.fun), float(np.linalg.norm(opt.jac))])

def train(x, y, t, reg=0.01):
    x1 = desc(x)
    p = np.c_[x, np.ones(len(x))]
    w = weights(t)
    cw = np.broadcast_to(w[:, None] / 7, y.shape)
    y0 = y[:, 0]
    wt = (1 + y0)[:, None]
    non = x1[:, 1:]
    specs = {'S': (x1, y, cw, True), 'W': (x1, y, cw * wt / np.sum(cw * wt), True), 'D': (x1, (y - y0[:, None]) * wt, cw, False), 'p0': (p, y0, w, True), 'r': (non, y[:, 1:], np.broadcast_to(((1 - y0) * w / 6)[:, None], y[:, 1:].shape), True), 'h': (non, 1 - y[:, 1:], np.broadcast_to((y0 * w / 6)[:, None], y[:, 1:].shape), True)}
    model = {}
    receipt = {}
    for (head, (f, l, v, logistic)) in specs.items():
        assert len(np.unique(l[v > 0])) >= 2
        (model[head], info) = fit(f, l, v, logistic, reg)
        receipt[head] = dict(steps=info[0], loss=info[1], grad=info[2], n_params=len(model[head]))
    for (k, ev) in [('R', (1 - y0[:, None]) * y[:, 1:]), ('H', y0[:, None] * (1 - y[:, 1:])), ('FF', (1 - y0[:, None]) * (1 - y[:, 1:])), ('SS', y0[:, None] * y[:, 1:])]:
        ok = ev.any(1)
        receipt[k] = dict(worlds=int(ok.sum()), tasks=len(set(t[ok])))
    return (model, receipt)

def infer(x, m):
    X = desc(x)
    s = expit(mm(X, m['S']))
    w = expit(mm(X, m['W']))
    d = mm(X, m['D'])
    d[:, 0] = 0
    p = expit(mm(np.c_[x, np.ones(len(x))], m['p0']))[:, None]
    r = expit(mm(X, m['r']))
    h = expit(mm(X, m['h']))
    r[:, 0] = h[:, 0] = 0
    R = (1 - p) * r
    H = p * h
    pe = p + R - H
    ind = (1 + p) * pe - 2 * p
    ind[:, 0] = 0
    return dict(S=s, W=w, D=d, J=R - 2 * H, Jind=ind, p0=p, r=r, h=h, R=R, H=H, pe=pe)

def pick(score, mode):
    v = score - score[:, [0]]
    if mode == 'z':
        v[:, 1:6] = -np.inf
    return np.argmax(np.round(v, 12), axis=1)

def summary(y, c):
    z = y[:, 0]
    e = y[np.arange(len(c)), c]
    R = (1 - z) * e
    H = z * (1 - e)
    return dict(n=len(c), base=int(z.sum()), success=int(e.sum()), rate=e.mean(), R=int(R.sum()), H=int(H.sum()), delta=int((e - z).sum()), U=int((R - 2 * H).sum()), act=int((c > 0).sum()), goal=int(R.sum() >= 3 and H.sum() <= 1 and ((e - z).sum() >= 2)))

def transition(y, b, c):
    v = y[np.arange(len(y)), c] - y[np.arange(len(y)), b]
    u = v * (1 + y[:, 0])
    out = {}
    for (name, hit) in [('same', b == c), ('add', (b == 0) & (c > 0)), ('cancel', (b > 0) & (c == 0)), ('switch', (b != c) & (b > 0) & (c > 0))]:
        out[name + '_n'] = int(hit.sum())
        out[name + '_dS'] = int(v[hit].sum())
        out[name + '_dU'] = int(u[hit].sum())
    assert sum((vv for (k, vv) in out.items() if k.endswith('_dU'))) == u.sum()
    return out

def run(out):
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    (a, y, worlds) = data()
    splitlog = []
    pred = {}
    models = {}
    receipt = {}
    cost = []
    ti = a['task']
    for (scope, split, u, tr, te) in splits(a):
        tag = f'{scope}-{split}-{u}'
        splitlog.append(dict(id=tag, train=a['world'][tr], test=a['world'][te]))
        for feature in F:
            name = tag + '-' + feature
            t0 = time.perf_counter()
            x = features(a, tr, feature)
            t1 = time.perf_counter()
            (model, receipt[name]) = train(x[tr], y[tr], ti[tr])
            t2 = time.perf_counter()
            res = infer(x[te], model)
            t3 = time.perf_counter()
            for (k, v) in res.items():
                key = '|'.join([scope, split, feature, k])
                if key not in pred:
                    pred[key] = np.full((len(y), v.shape[1]), np.nan)
                assert np.isnan(pred[key][te]).all()
                pred[key][te] = v
            for (k, v) in model.items():
                models[name + '-' + k] = v
            cost.append(dict(fold=tag, feature=feature, context_dim=x.shape[1], preprocess_s=t1 - t0, fit_s=t2 - t1, score_s=t3 - t2, n_test=len(te)))
    np.savez_compressed(out / 'models.npz', **models)
    np.savez_compressed(out / 'oof.npz', **pred)
    csvout(out / 'cost.csv', cost)
    write(out / 'splits.json', splitlog)
    write(out / 'fit.json', receipt)
    write(out / 'run.json', dict(seconds=time.perf_counter() - start, models=len(models), n_folds=len(splitlog), numpy=np.__version__, python=sys.version))
    print(read(out / 'run.json'))
if __name__ == '__main__':
    run(Path(sys.argv[1]))