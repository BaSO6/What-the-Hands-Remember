"""Trace the locked policy back to every original miss. Descriptive only."""
import csv,json
from pathlib import Path
import numpy as np
def main():
    rows=list(csv.DictReader(open('audit/missed31.csv')))
    d=np.load('predictions_dev/legacy.npz')
    a=np.load('data/legacy.npz')['actions']
    y=np.load('data/legacy_y.npz')['y'].astype(bool)
    i=np.arange(len(a))
    fail=~np.take_along_axis(y,a,1).any(1)
    old=d['original'];w=d['W1I1A1']
    base=y[i,old]
    assert np.array_equal(old,np.array(json.loads(Path('data/previous.json').read_text())['choices']).ravel())
    ms=~base&fail&y.any(1)
    assert len(rows)==ms.sum()==31
    new=y[i,w]
    m={}
    for name in ['original','sorted','old6000','flat160','flat200','W0I1A1','W1I1A0','W1I0A1','W1I1A1','broken_binding']:
        pred=d[name];good=y[i,pred]
        m[name]=dict(total=int(good.sum()),all_failed=int((good&fail).sum()),
          from31=int((good&ms).sum()),harmed_after_failures=int((~good&base&fail).sum()),
          total_gains=int((good&~base).sum()),total_harms=int((~good&base).sum()))
    for r in rows:
        j=int(r['scene'])*3+int(r['slot'])
        assert ms[j]
        r.update(new=int(w[j]),rescued=int(new[j]),also_flat=int(y[j,d['flat160'][j]]),
             also_sorted=int(y[j,d['sorted'][j]]),also_6000=int(y[j,d['old6000'][j]]),
             wrong_profile_only=int((not new[j]) and y[j,w[j]%5::5].any()),
             position_alternative=int((not new[j]) and y[j,5*(w[j]//5):5*(w[j]//5+1)].any()))
    with open('audit/replay31.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    m['residual']=dict(n=int((ms&~new).sum()),
        position_alternative=sum(x['position_alternative'] for x in rows),
        profile_alternative=sum(x['wrong_profile_only'] for x in rows),
        either=sum(x['wrong_profile_only']*x['position_alternative'] for x in rows))
    Path('audit/replay.json').write_text(json.dumps(m,indent=2)+'\n')
    print(json.dumps(m,indent=2))
if __name__=='__main__':main()
