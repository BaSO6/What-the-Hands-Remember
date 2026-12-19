"""Record the pre-confirmation cost/procedure fixes using only old inputs."""
import sys,json,csv
import numpy as np
from pathlib import Path
import compact_policy as C
from compact_dev import get
from sklearn.ensemble import ExtraTreesRegressor as ET
from compact_predict import forest_stats

def differences(folder):
    a=np.load(Path(folder)/'legacy.npz')
    b=np.load(Path(folder)/('cloud' if 'updated' in folder else 'before_cloud')/'legacy.npz')
    assert set(a.files)==set(b.files)
    return {k:int(np.count_nonzero(a[k]!=b[k])) for k in a.files}

def main():
    t,y,_=get('dev'); X=C.features(t).reshape(540,-1)
    # Recreate pre-fix training targets at exactly the old precision.
    from contrast_dev import targets
    Y=targets(t,y,'witness','pos').reshape(540,-1)
    Z=C.labels(t,y).reshape(540,-1)
    result={'before':differences('compact/dev_checks'),'updated':differences('compact/updated'),
            'max_target_rounding':round(float(np.max(abs(Y-Z))),10),'screens':[]}
    assert sum(result['updated'].values())==0
    for n,depth,d in [(66,None,Y),(60,None,Y),(54,10,Y),(60,9,Y),(54,None,Y),(48,12,Y),(54,None,Z)]:
        m=C.Compact()
        m.model=ET(n_estimators=n,max_depth=depth,min_samples_leaf=3,max_features=.55,random_state=C.SEED,n_jobs=1).fit(X,d)
        row={'trees':n,'depth_cap':depth,'rounded':d is Z}
        for tag in ('legacy','design','tuning'):
            h,z,f=get(tag);ix=np.arange(len(z))
            a=m.choose(h);v=z[ix,a]
            _,_,q=forest_stats(m.model,C.features(h).reshape(-1,87))
            window=C.indices(h)
            cover=z[ix[:,None,None],window].any((1,2))
            row[tag]=dict(wins=int(v.sum()),four_fail_wins=int(v[f].sum()),mean_visits=round(float(q.sum()/len(z)),4),
                          cover=int(cover.sum()),solvable=int(z.any(1).sum()))
        result['screens'].append(row)
    print(result['screens'][-1])
    Path('compact/diagnostic.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
