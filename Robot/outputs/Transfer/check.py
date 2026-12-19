"""Portable verification, standard Python and NumPy only."""
import numpy as np
from pathlib import Path
import json,csv,hashlib
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open() as s:return list(csv.DictReader(s))
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def obj(f):return json.loads((D/f).read_text())
def check():
    if (D/'SHA256SUMS').exists():
        lines=(D/'SHA256SUMS').read_text().splitlines()
        for line in lines:
            h,p=line.split('  ',1)
            assert sha(p)==h,p
        print('hashes',len(lines))
    for line in (D/'protocol.sha').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(p)==h
    trial='stress'
    old=read('results/old_split.csv')
    assert len(old)==26 and sum(int(r['win']) for r in old)==13
    for r in old:
        assert abs(sum(float(r[k]) for k in ['y','z','rx','ry','rz','grip'])-float(r['delta']))<1e-10
        assert abs(float(r['mass_term'])+float(r['geometry_term'])-float(r['delta']))<1e-10
    count=0;audit_count=0
    isolated={(r['stage'],r['method'],r['world']):float(r['ed']) for r in read('results/single.csv') if r['step']=='y'}
    assert len(isolated)==44*4
    for name,summary in [('y_real','y_real_summary'),('y_probe','y_summary')]:
        records=read('results/'+name+'.csv')
        for row in read('results/'+summary+'.csv'):
            stage=row['stage'];k=row['metric']
            def vector(m):
                return np.array([float(r[k]) for r in records if r['stage']==stage and r['method']==m])
            a=vector(row.get('method','transfer'));b=vector('fisher')
            assert len(a)==len(b)==int(row['n'])
            assert abs(a.mean()/b.mean()-float(row['ratio']))<1.e-10
            assert sum(a<b)==int(row['wins'])
        for r in records:
            assert abs(float(r['actual' if name=='y_real' else 'y_only'])-isolated[r['stage'],r['method'],r['world']])<1.e-10
    for stage,variants,n in [('dev',['stress'],26),('fresh',[trial],18)]:
        root=D/stage
        worlds=sorted(f.stem for f in (root/'design').glob('*.json'))
        assert len(worlds)==n
        for w in worlds:
            design=root/'design'/(w+'.json')
            folder=root/'physics'/w
            proof=obj(folder/'proof.json')
            assert proof['rows']==sha(folder/'rows.csv') and proof['design']==sha(design)
            assert proof['same_reverse'] and max(proof['worst'])<=1.e-10
            tree=obj(design);T=tree['T']
            phys=read(folder/'rows.csv')
            assert len(T)==96 and len(phys)==480
            XYZ=np.array([[float(row[k]) for k in ['px','py','pz']] for row in phys]).reshape(96,5,3)
            assert all(int(r['id'])==i//5 and int(r['ms'])==50*(1+i%5) for i,r in enumerate(phys))
            distance=1000*np.linalg.norm(XYZ[:,None]-XYZ[None],axis=-1)
            for variant in variants:
                z=np.load(root/variant/(w+'.npz'))
                assert np.array_equal(z['T'],T)
                entries=obj(root/variant/(w+'.json'))
                assert len(entries)==3
                for r in entries:
                    if r['method']=='raw':continue
                    assert r['total']==16384+4096*r['n'] and r['used']<=r['total']
                    count+=1
                other=D.parent/'Geometry'/stage/variant
                if (other/(w+'.npz')).exists():
                    g=np.load(other/(w+'.npz'))
                    for k in z.files:
                        if k=='T' or k.startswith(('raw','fisher')):assert np.array_equal(z[k],g[k])
                    old_fisher=next(r for r in obj(other/(w+'.json')) if r['method']=='fisher')
                    assert all(r['total']==old_fisher['total'] and r['src']==old_fisher['src'] for r in entries)
                p=z['raw'];assert abs(p.sum()-tree['coverage'][-1])<1.e-10
                p=p/p.sum()
                rows=[r for r in read('results/'+stage+'/'+variant+'/states.csv') if r['world']==w]
                assert len(rows)==4
                for r in rows:
                    k=r['method'];q=z[k]
                    a=z[k+'_cond']
                    assert (a>0).all() and (a<1+1e-13).all()
                    np.testing.assert_allclose(q,np.prod(a,axis=1),atol=0,rtol=1.e-12)
                    v=q/q.sum()-p
                    ed=np.sqrt(np.maximum(0.,-(np.outer(v,v)[:,:,None]*distance).sum((0,1)))).mean()
                    assert abs(ed-float(r['position']))<1.e-9
                    q=z['raw']*a[:,1]/z['raw_cond'][:,1]
                    v=q/q.sum()-p
                    ey=np.sqrt(np.maximum(0.,-(np.outer(v,v)[:,:,None]*distance).sum((0,1)))).mean()
                    assert abs(ey-isolated[stage,k,w])<1.e-9
        for variant in variants:
            base='results/'+stage+'/'+variant+'/'
            audit=read(base+'audit.csv')
            audit_count+=len(audit)
            assert len(audit)==n*3 and max(float(a['error']) for a in audit)<1.e-11
            means=read(base+'means.csv')
            states=read(base+'states.csv')
            def vec(m):return np.array([float(r['position']) for r in states if r['method']==m])
            for r in means:assert abs(vec(r['method']).mean()-float(r['position']))<1.e-12
            for r in read(base+'pairs.csv'):
                if r['metric']!='position':continue
                x=vec(r['method']);y=vec(r['baseline'])
                assert sum(x<y)==int(r['wins'])
                assert abs(1-x.mean()/y.mean()-float(r['reduction']))<1.e-12
    assert count==132 and audit_count==132
    print('Verified 26+18 states, 132 packets, 132 probability panels and all primary means/pairs.')
if __name__=='__main__':check()
