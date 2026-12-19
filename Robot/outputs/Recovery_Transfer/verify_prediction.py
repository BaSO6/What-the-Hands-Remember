"""Independent workstation retraining from the archived compact tables. Test labels are not read."""
import sys,json
from pathlib import Path
import numpy as np
import baseline
import action_model as M
from memory import read,digest

def compare(tag,dest='predictions'):
    h=read('data/dev.npz');y=np.load('data/dev_y.npz')['y'].astype(float)
    z=read(f'data/{tag}.npz')
    a=np.load(Path(dest)/(tag+'.npz'))
    r=M.Reader().fit(h,y)
    q,(v,_,_)=r.scores(z)
    model=baseline.fit(baseline.features(h),y);model.n_jobs=1
    old=baseline.predict(baseline.features(z),model)
    s={}
    for name,values,key in [('W1I1A1',v,'primary_scores'),('flat160',q,'direct_scores'),('original',old,'base_scores')]:
        diff=int((values.argmax(1)!=a[name]).sum())
        s[name]={'actions_disagree':diff,'count':len(values),'max_score_difference':float(abs(values-a[key]).max())}
        assert np.array_equal(a[name],a[key].argmax(1))
    if tag=='legacy':
        orig=np.array(json.loads(Path('data/previous.json').read_text())['choices']).ravel()
        assert np.array_equal(a['original'],orig)
    print(tag,json.dumps(s),flush=True)
    assert all(v['actions_disagree']==0 for v in s.values()),s
    return s
if __name__=='__main__':compare(*sys.argv[1:])
