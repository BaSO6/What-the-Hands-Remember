"""Verify recorded compressed FP32 and rounded output against MuJoCo tables."""
from check import D,read,obj,sha
import numpy as np
def check_precision():
    for line in (D/'precision.sha').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(p)==h
    audit=read('results/precision_audit.csv')
    assert len(audit)==220 and max(float(r[k]) for r in audit for k in ['round','fp32'])<1.e-10
    pairs=read('results/precision_pairs.csv')
    for stage,n in [('dev',26),('fresh',18)]:
        base=D/stage
        worlds=sorted(f.stem for f in (base/'design').glob('*.json'))
        assert len(worlds)==n
        for tag in ['fp32','round','cross']:
            results=read('results/'+stage+'/'+tag+'/states.csv')
            assert len(results)==n*4
            for w in worlds:
                a=np.load(base/tag/(w+'.npz'))
                assert a['T'].tolist()==obj(base/'design'/(w+'.json'))['T']
                rows=read(base/'physics'/w/'rows.csv')
                xyz=1000*np.array([[float(r[k]) for k in ['px','py','pz']] for r in rows]).reshape(96,5,3)
                d=np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)
                p=a['raw']/a['raw'].sum()
                ref=np.load(base/'stress'/(w+'.npz'))
                fp=np.load(base/'fp32'/(w+'.npz'))
                for k in ('fisher','transfer','phys','equal','raw'):
                    q=a[k]
                    assert q.min()>0 and q.sum()<=1+1.e-10
                    np.testing.assert_allclose(a[k+'_cond'].prod(1),q,atol=0,rtol=1e-12)
                    np.testing.assert_allclose(a[k+'_cond'][:,0],ref['raw_cond'][:,0],atol=0,rtol=1e-12)
                    if tag=='cross':
                        np.testing.assert_allclose(q,(ref if k=='raw' else fp)[k],atol=0,rtol=1e-12)
                    if k=='raw':continue
                    u=q/q.sum()-p
                    ed=np.sqrt(np.maximum(0.,-(np.outer(u,u)[:,:,None]*d).sum((0,1)))).mean()
                    row=next(r for r in results if r['world']==w and r['method']==k)
                    assert abs(float(row['position'])-ed)<1.e-9
            for r in pairs:
                if r['stage']!=stage or r['mode']!=tag:continue
                def vec(k):return np.array([float(t['position']) for t in results if t['method']==k])
                x,y=vec(r['method']),vec(r['baseline'])
                assert abs(1-x.mean()/y.mean()-float(r['reduction']))<1.e-12
                assert (x<y).sum()==int(r['wins'])
                ids=np.array([int(t['task']) for t in results if t['method']==r['method']])
                assert sum((x-y)[ids==t].mean()<0 for t in set(ids))==int(r['task_wins'])
                assert abs(max((x-y).sum()-(x-y))/(n-1)-float(r['worst_after_drop']))<1.e-11
    print('Verified 220 logit audit rows, 3 precision comparisons and 528 physics distances.')
if __name__=='__main__':check_precision()
