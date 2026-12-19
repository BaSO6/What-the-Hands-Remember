"""Predeclared extra latency audit. Times include feature construction.
Use old histories in fixed order. No evaluation labels are accessed.
"""
import sys,json,gc,time,platform
from pathlib import Path
import numpy as np
import sklearn
import baseline as B
from memory import read
from compact_policy import Compact
from cost_audit import describe

def audit():
    t=read('data/dev.npz');y=np.load('data/dev_y.npz')['y'].astype(float)
    h=read('data/legacy.npz')
    # Both runs repeated on a single worker, interleaving order across calls.
    start=time.perf_counter()
    tr=B.features(t);model=B.fit(tr,y);model.n_jobs=1
    switch=time.perf_counter()
    reader=Compact().fit(t,y)
    end=time.perf_counter()
    fn={'original':lambda hx:B.predict(B.features(hx),model).argmax(1),
        'compact':reader.choose}
    truth={k:f(h) for k,f in fn.items()}
    old=np.load('predictions_dev/legacy.npz')
    assert np.array_equal(truth['original'],old['original'])
    rows={k:dict(one=[],batch=[]) for k in fn}
    gc.collect()
    for j in range(20):
        i=3*(j*43%96);small=tuple(u[i:i+3] for u in h)
        for k in list(fn)[::1 if j%2 else -1]:
            f=fn[k]
            a=time.perf_counter_ns();pred=f(small)
            b=time.perf_counter_ns();full=f(h);c=time.perf_counter_ns()
            assert np.array_equal(pred,truth[k][i:i+3]) and np.array_equal(full,truth[k])
            rows[k]['one'].append(round((b-a)*1.e-6,6))
            rows[k]['batch'].append(round((c-b)*1.e-6/len(full),6))
    ans=dict(historical_targets=288,repeats=20,single_thread_inference=True,
        python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,
        fit_seconds_single_run={'original':round(switch-start,6),'compact':round(end-switch,6)},results={})
    for k,m in [('original',model),('compact',reader.model)]:
        row=rows[k]
        ans['results'][k]=dict(**describe([m]),three_queries_ms=round(float(np.median(row['one'])),6),
            batch_ms_per_target=round(float(np.median(row['batch'])),6),readings=row)
        print(k,ans['results'][k]['three_queries_ms'],ans['results'][k]['batch_ms_per_target'])
    return ans

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(audit(),sort_keys=True,indent=2)+'\n')
