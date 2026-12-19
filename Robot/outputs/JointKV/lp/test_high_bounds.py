"""Independent checks of the global certificates and simultaneous 4-cell witness."""
from collections import Counter
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as F
import gzip
import itertools
import json
import unittest

if __package__:
    from . import high_bounds as hb, prefix_bounds as pb
else:
    import high_bounds as hb, prefix_bounds as pb

nb=hb.nb
D=hb.HERE/'high'


class GeometryTests(unittest.TestCase):
    def test_exp_brackets(self):
        with localcontext() as c:
            c.prec=80
            for x in ('0','-1e-24','-1','-2','-13.57','-113.603','-1200'):
                lo,hi=pb.exp_bounds(F(x))
                a=F(Decimal(x).exp())
                self.assertLessEqual(lo,a)
                self.assertLessEqual(a,hi)
                self.assertLessEqual(hi-lo,F('1e-25'))

    def test_unknown_tail_toy(self):
        # Model 3x3x2 physical space. A 2x2x2 interior grid is observed.
        # Both off-grid levels can occur simultaneously. The last axis is binary.
        grid=list(itertools.product(range(2),repeat=3))
        tail=[a for a in itertools.product(range(3),range(3),range(2)) if a not in grid]
        all_a=grid+tail
        for tail_mass in (F(0),F('0.011'),F('0.4')):
            p=[(1-tail_mass)*i/36 for i in range(1,9)]
            q=p+[tail_mass*i/55 for i in range(1,11)]
            tree={a[:a.index(2)]:(F(0),F(0)) for a in tail}
            for a,t in zip(tail,q[len(grid):]):
                k=a[:a.index(2)]
                value=tree[k][0]+t
                tree[k]=(value,value)
            for h in ([0]*8,[1]*8,[a[0]^a[1] for a in grid],
                      [int(sum(a)==2) for a in grid],[a[2] for a in grid]):
                _,s=nb.bound(grid,p,h,[])
                glob=hb.global_bounds(grid,s)
                s['global']=glob
                tight=pb.refine(grid,s,tree)
                self.assertLessEqual(tight['global_omega_cap'],glob['global_omega_cap'])
                for ht in ([0]*10,[1]*10,[sum(a)%2 for a in tail]):
                    _,v=nb.bound(all_a,q,h+ht,[])
                    lo,hi=[F(v[k]['hx'],v[k]['det']*v['denominator']) for k in ('lower','upper')]
                    self.assertLessEqual(tight['global_lower'],lo)
                    self.assertLessEqual(hi,tight['global_upper'])
                    self.assertLessEqual(F(s['omega_exact']),hi-lo)
                    self.assertLessEqual(hi-lo,tight['global_omega_cap'])
                    if not tail_mass:
                        self.assertEqual(hi-lo,tight['global_omega_cap'])

    def test_certificates_and_rectangle_counts(self):
        src=hb.HERE.parent/'high'
        A,p,labels=hb.load(src)
        data=json.loads((D/'exact.json').read_text())
        proof=json.loads((D/'prefix_exact.json').read_text())
        tree=pb.exit_tree(nb.read(src/'scores.csv'),F(proof['prefix_mass_pad']))
        self.assertEqual(tree,{tuple(r['prefix']):(F(r['lower']),F(r['upper']))
                              for r in proof['exit_tree']})
        with gzip.open(D/'rectangles.csv.gz','rt') as f:
            counts=Counter((int(row['ms']),row['event'],row['pair']) for row in csv.DictReader(f))
        self.assertEqual(sum(counts.values()),63360)
        for t,e in itertools.product(hb.TIMES,hb.EVENTS):
            key=f'{t}_{e}'
            s=data[key]
            self.assertEqual([labels[t,i][e] for i in range(288)],s['h'])
            self.assertEqual(list(map(F,p)),[F(x,s['denominator']) for x in s['base']])
            self.assertEqual(s['C'],nb.incidence(A))
            for k,sign in (('lower',-1),('upper',1)):
                endpoint=s[k]
                x,y,d=endpoint['x'],endpoint['y'],endpoint['det']
                self.assertGreaterEqual(min(x),0)
                for row in s['C']:
                    self.assertEqual(nb.dot(row,x),d*nb.dot(row,s['base']))
                self.assertTrue(all(sign*(nb.dot(y,col)-h*d)>=0 for h,col in zip(s['h'],zip(*s['C']))))
                self.assertEqual(nb.dot(y,[nb.dot(row,s['base']) for row in s['C']]),nb.dot(x,s['h']))
                self.assertEqual(endpoint['hx'],nb.dot(x,s['h']))
            self.assertEqual(hb.global_bounds(A,s),{k:F(v) for k,v in s['global'].items()})
            self.assertEqual(pb.refine(A,s,tree),{k:F(v) for k,v in proof[key].items()})
            for pair,n in [('rx_ry',792),('rx_rz',360),('rx_g',72),
                           ('ry_rz',3960),('ry_g',792),('rz_g',360)]:
                self.assertEqual(counts[t,e,pair],n)

    def test_fixed_symmetric_move(self):
        A,p,h=hb.load(hb.HERE.parent/'high')
        signed={28:F('-.1'),24:F('.1'),16:F('.1'),12:F('-.1')}
        q=[F(x)+signed.get(i,0) for i,x in enumerate(p)]
        self.assertGreaterEqual(min(q),0)
        for row in nb.incidence(A):
            self.assertEqual(nb.dot(row,q),nb.dot(row,map(F,p)))
        for t,expected in zip(hb.TIMES,[1,-1,0,-1,0]):
            for e in hb.EVENTS:
                self.assertEqual(sum(v*h[t,i][e] for i,v in signed.items()),F(expected,10))


if __name__=='__main__':
    unittest.main()
