"""Which earlier misses can a different rule rescue, and what does it break?"""
import json
from pathlib import Path
import numpy as np
def main():
    y=np.load('data/legacy_y.npz')['y'].astype(bool)
    h=np.load('data/legacy.npz')
    pred=np.load('predictions_dev/legacy.npz')
    i=np.arange(len(y))
    win=lambda k:y[i,pred[k]]
    b=win('original');p=win('W1I1A1');geo=win('nearest')
    failed=~np.take_along_axis(y,h['actions'],1).any(1)
    missed=failed&~b&y.any(1)
    tests={'missed31':missed,'regained':missed&p,'still_missing':missed&~p}
    f=h['samples'][:,:,:,4:6].astype(float)
    out={}
    for title,mask in tests.items():
        out[title]=dict(n=int(mask.sum()),any_contact=int(((f.max((1,2,3))>.2)&mask).sum()),
            both_during_history=int(((f.min(3).max((1,2))>.2)&mask).sum()),
            both_at_end=int(((f[:,:,-1].min(2).max(1)>.2)&mask).sum()),
            wins={k:int((mask&win(k)).sum()) for k in ['sorted','nearest','old6000','W1I1A1','flat160','flat200','W0I1A1','W1I0A1','W1I1A0']})
    for title,mask in [('all',np.ones_like(b)),('all_failed',failed)]:
        out[title]={}
        for tag,reader in [('new',p),('geometry',geo)]:
            out[title][tag]=dict(n=int(mask.sum()),success=int((reader&mask).sum()),
                       gains=int((reader&mask&~b).sum()),harms=int((~reader&mask&b).sum()))
        out[title]['geometry_only_vs_new']=int((mask&geo&~p).sum())
        out[title]['new_only_vs_geometry']=int((mask&p&~geo).sum())
    assert out['missed31']['n']==31
    Path('audit/alternatives.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
