"""Numerical counterchecks including a solver-independent certificate audit."""
import csv
import itertools
import json
import unittest

if __package__:
    from . import omega
else:
    import omega
import numpy as np

RESULTS = omega.HERE / "results"


class OmegaTests(unittest.TestCase):
    def test_unequal_marginals(self):
        C = omega.incidence([[0,0],[0,1],[1,0],[1,1]])
        rng = np.random.default_rng(9417)
        for x,y in [(.5,.5),(0.,.3),(1.,.7),(.02,.95),(.9,.6)]:
            prior = np.outer([1-x,x],[1-y,y]).ravel()
            for h in ([0,1,1,0],rng.normal(size=4)):
                sol = omega.metrics(omega.solve(C,prior,h))
                np.testing.assert_allclose([sol[q] for q in ("lower","upper","omega")],
                                           omega.four_cell(h,x,y),rtol=0,atol=1e-12)
        self.assertEqual(omega.four_cell([0,1,1,0]), (0.,1.,1.))
        self.assertAlmostEqual(omega.four_cell([0,1,1,0],0.,.7)[2],0.)

    def test_additive_and_hidden_high_order(self):
        # h(x,y,z)=xyz vanishes on all observed single/pair edits around 000.
        a = np.array(list(itertools.product(range(2),repeat=3)))
        prior = np.ones(8)/8
        C = omega.incidence(a)
        self.assertAlmostEqual(omega.solve(C,prior,4+a@[1,3,-1])["omega"],0.)
        self.assertAlmostEqual(omega.solve(C,prior,a.prod(1))["omega"],.5)
        self.assertAlmostEqual(omega.solve(C[:,:7],np.ones(7)/7,a[:7].prod(1))["omega"],0.)
        # Same marginals on the expanded grid still permit the previously unobserved 111.
        self.assertAlmostEqual(omega.solve(C,np.r_[np.ones(7)/7,0],a.prod(1))["omega"],3/7)

    def test_aggregate_first(self):
        with self.assertRaises(ValueError):
            omega.incidence([[1,2],[1,2]])
        with self.assertRaises(ValueError):
            omega.four_cell([1,1,1,1],1.1,.2)
        with self.assertRaises(ValueError):
            omega.solve(omega.incidence([[1],[2]]),[.4,.5],[0,1])

    def test_matching_2x2(self):
        with (RESULTS/"four_cell.csv").open() as f:
            tables=list(csv.DictReader(f))
        self.assertEqual(len(tables),1680)
        for t in tables:
            h = list(map(int,t["h_bits"]))
            vals = sorted([(h[0]+h[3])/2,(h[1]+h[2])/2])
            self.assertEqual(vals,[float(t[k]) for k in ["lower","upper"]])
        strict = [r for r in tables if r["strict"]=="1"]
        self.assertEqual(len(strict),1302)
        self.assertEqual(sum(float(r["omega"])==.5 for r in strict),35)
        self.assertEqual(sum(float(r["omega"])==1 for r in strict),4)

    def test_saved_witnesses(self):
        # Verify without re-solving. Read actions and observations from the input
        # archive when available. The fallback below reconstructs action incidence
        # from the nominal / single / pair labels in the exported table.
        certs=json.loads((RESULTS/"certificates.json").read_text())
        self.assertEqual(len(certs),125)
        with (RESULTS/"four_cell.csv").open() as f:
            tables=list(csv.DictReader(f))
        symbolic, labels = {}, {}
        for row in tables:
            for idx,k in enumerate(("c00","c01","c10","c11")):
                coords=[0]*7
                for yes,name in ((idx&2,row["i"]),(idx&1,row["j"])):
                    if yes:
                        coords[omega.AXES.index(name)]=1 if name=="g" else int(row["bins"])
                self.assertEqual(symbolic.setdefault(row[k],coords),coords)
                hit=int(row["h_bits"][idx])
                self.assertEqual(labels.setdefault(row[k],hit),hit)
        has_source = (omega.SOURCE/"SHA256SUMS").is_file()
        if has_source:
            read,_ = omega.verified_source(omega.SOURCE)
            design,_ = omega.controls(read)
        for cid,s in certs.items():
            world = cid.split("/")[0]
            if "scale-" in cid:
                self.assertEqual(s["h"],[labels[k] for k in s["ids"]])
                signs=np.array([symbolic[k] for k in s["ids"]])
                self.assertEqual(len(signs),56 if cid.endswith("mixed") else 29)
                np.testing.assert_allclose(np.array(s["prior"])@(signs!=0),7/29,atol=1e-12)
                a=np.array(s["actions"])
                self.assertTrue(np.array_equal(a!=a[0],signs!=0))
                if has_source:
                    self.assertTrue(np.array_equal(a,[design[world][k]["action"] for k in s["ids"]]))
            else:
                a=np.array(s["ids"])
                for endpoint in ("lower","upper"):
                    perm=s[endpoint+"_permutation"]
                    self.assertEqual(sorted(perm),list(range(13)))
                    self.assertAlmostEqual(np.mean([s["h"][13*i+c] for i,c in enumerate(perm)]),
                                           s[endpoint]["value"])
            C=np.vstack([(a[:,i]==v).astype(float) for i in range(a.shape[1])
                         for v in sorted(set(a[:,i]))])
            m,h=np.array(s["m"]),np.array(s["h"])
            np.testing.assert_allclose(m,C@s["prior"],atol=1e-12)
            for endpoint,sign in (("lower",1),("upper",-1)):
                p=np.array(s[endpoint]["p"])
                lam=np.array(s[endpoint]["dual"])
                np.testing.assert_allclose(C@p,m,rtol=0,atol=1e-12)
                self.assertGreaterEqual(p.min(),-1e-12)
                self.assertLessEqual(np.max(sign*(C.T@lam-h)),1e-12)
                self.assertAlmostEqual(m@lam,p@h,places=12)
                self.assertAlmostEqual(p@h,s[endpoint]["value"],places=12)


if __name__=="__main__":
    unittest.main()
