"""Timing and tree-array accounting without confirmation data.

Three-slot end-to-end scoring from predecoded FP16 tables. Timing includes feature
construction and final argmax. Simulation, JPEG extraction, training and network
transfer are out of scope. A scene timing covers three returned actions.
"""
import numpy as np, time,json,gc,sys
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor as ET
from memory import read
import action_model as M
import baseline as B

def describe(forests):
    size=nodes=trees=0
    for ensemble in forests:
        for tree in ensemble.estimators_:
            state=tree.tree_.__getstate__()
            size+=state['values'].nbytes+state['nodes'].nbytes
            nodes+=tree.tree_.node_count;trees+=1
    return dict(tree_count=int(trees),nodes=int(nodes),tree_array_bytes=int(size))

def time_it(fn,h,nrep):
    chosen=fn(h)
    one=[];batch=[]
    for j in range(nrep):
        k=j*43%96
        hx=tuple(v[k*3:k*3+3] for v in h)
        ts=time.perf_counter()
        small=fn(hx)
        t=time.perf_counter()
        val=fn(h)
        e=time.perf_counter()
        assert (chosen==val).all() and (small==val[k*3:k*3+3]).all()
        one.append((t-ts)*1e3);batch.append((e-t)*1e3/len(val))
    return dict(archive_three_decisions_ms_median=round(float(np.median(one)),4),
                batch_288_ms_per_target_median=round(float(np.median(batch)),4),
                batch_range_ms_per_target=[round(min(batch),4),round(max(batch),4)])
def main(dest):
    t=read('data/dev.npz');y=np.load('data/dev_y.npz')['y'].astype(float)
    h=read('data/legacy.npz');ref=np.load('predictions_dev/legacy.npz')
    rows=B.features(t)
    nrep=7
    out={}
    for tag,T in [('original',200),('old6000',6000),('W1I1A1',200),('tiny195',8),('flat200',200)]:
        if tag in ('original','old6000'):
            b=ET(n_estimators=T,min_samples_leaf=2,max_features=.6,n_jobs=1,random_state=B.m.SEED)
            b.fit(B.m.tele_feature(rows,True),y)
            fn=lambda hist:B.predict(B.features(hist),b).argmax(1)
            forests=[b]
            traversals=T
        elif tag=='flat200':
            model=M.direct_model(M.inputs(t,True)[0],y,200)
            fn=lambda hist:M.score_direct(model,M.inputs(hist,True)[0]).argmax(1)
            forests=[model];traversals=T*15
        else:
            reader=M.Reader().fit(t,y)
            if tag=='tiny195':
                for f,n in [(reader.main,7),(reader.edge,1)]:
                    f.estimators_=f.estimators_[:n];f.n_estimators=n
            fn=reader.choose
            forests=[reader.main,reader.edge]
            traversals=15*reader.main.n_estimators+90*reader.edge.n_estimators
        assert (fn(h)==ref[tag]).all(),tag
        out[tag]=dict(traversals_per_target=int(traversals),**describe(forests),
                      **time_it(fn,h,nrep))
        print(tag,out[tag],flush=True)
        del forests,fn
        if tag in ('original','old6000'):del b
        elif tag=='flat200':del model
        else:del reader
        gc.collect()
    report=dict(repeats=nrep,scenes=96,workers=1,history_bytes=27254,cap_bytes=32768,
            training_scenes=60,training_targets=180,training_branch_labels=2700,readers=out)
    Path(dest).write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main(sys.argv[1])
