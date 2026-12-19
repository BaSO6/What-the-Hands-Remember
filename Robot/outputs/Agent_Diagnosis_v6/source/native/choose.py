"""Run before evaluate.py. The test position file is not opened by this module."""
from menu_score import *
def pick(T,raw,F):
    rows=[]
    for k in [1,2,4,96]:
        mask,num=exposure(T,raw,k)
        values=F[:,mask]
        code,score,h=predict(T,raw,mask,values)
        rows.append(dict(ids=code,scores=score,reads=num,bounds=coverage(T,raw,mask,values),hyp=h))
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}
def select():
    ref=np.load(root/'reference.npz')
    c=np.load(root/'census.npz')
    assert np.array_equal(ref['name'],c['name'])
    rows=[pick(T,raw,F) for T,raw,F in zip(ref['T'],ref['raw'],c['cond'])]
    np.savez_compressed(root/'selected.npz',**{key:np.stack([r[key] for r in rows]) for key in rows[0]})
if __name__=='__main__':select()
