"""Exact transport checks with no machine-precision feasibility tolerances."""
import itertools
import json
from fractions import Fraction
import unittest

if __package__:
    from . import native_bounds as nb
else:
    import native_bounds as nb


class ExactTests(unittest.TestCase):
    def test_extreme_imbalance(self):
        grid=list(itertools.product(range(2),repeat=2))
        p=['0.91','7e-50','2e-50','3e-70']
        vals,s=nb.bound(grid,p,[0.,1.,1.,0.],[[0,1,2,3]])
        self.assertEqual(Fraction(s['omega_exact']),2*(Fraction(p[2])+Fraction(p[3])))
        self.assertEqual(vals['down'],4e-50)
        self.assertEqual(vals['up'],6e-70)
        # Cancellations can erase a positive width if endpoints are subtracted as floats.
        vals,s=nb.bound(grid,p,[1,0,0,1],[[0,1,2,3]])
        self.assertEqual(vals['lower'],vals['upper'])
        self.assertGreater(vals['omega'],0)

    def test_independent_2x2(self):
        grid=list(itertools.product(range(2),repeat=2))
        for h in itertools.product((0,1),repeat=4):
            for p in (['.2','.12','.3','.1'],['0','.3','.3','0'],['.2','0','0','0']):
                vals,s=nb.bound(grid,p,h,[[0,1,2,3]])
                q=list(map(Fraction,p))
                slope=h[0]+h[3]-h[1]-h[2]
                target=abs(slope)*(min(q[0],q[3])+min(q[1],q[2]))
                self.assertEqual(Fraction(s['omega_exact']),target)
                self.assertEqual(vals['single_down'],vals['down'])
                self.assertEqual(vals['single_up'],vals['up'])

    def test_nonunit_determinant(self):
        # 7-point support excludes 111. With equal marginals 1/2, the largest
        # total pair mass is 3/4. A non-unimodular vertex has three half-units.
        grid=list(itertools.product(range(2),repeat=3))[:-1]
        h=[int(sum(r)==2) for r in grid]
        vals,s=nb.bound(grid,['0','0','.5','0','0','.5','0'],h,[])
        self.assertEqual(vals['upper'],.75)
        self.assertEqual(vals['lower'],.5)
        self.assertEqual(s['upper']['det'],2)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            nb.masses(['.7','.31'])
        with self.assertRaises(ValueError):
            nb.bound([[0],[1]],['.2','.5'],[0,1],[[0,1,1,0]])
        with self.assertRaises(ValueError):
            nb.bound([[0],[1]],['.2','.5'],[0,.5],[])

    def test_archived_menus_uniform(self):
        # Solve with decimal mass 1/58 times 0.58, no division by 58 required.
        # Nondistinct commands across levels are counted twice in the 58 draws.
        saved=json.loads((nb.HERE/'results/certificates.json').read_text())
        for world in nb.WORLDS:
            key,=[k for k in saved if k.endswith(world+'/scale-mixed')]
            source=saved[key]
            p=['.02' if i in (0,7) else '.01' for i in range(56)]
            vals,_=nb.bound(source['actions'],p,source['h'],[])
            self.assertAlmostEqual(vals['omega_over_mass'],source['omega'],places=12)


if __name__=="__main__":
    unittest.main()
