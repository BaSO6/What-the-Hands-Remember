import unittest
import numpy as np

if __package__:
    from . import project, solve, marginal_matrix, check_steps
    from .demo import problem
else:
    from __init__ import project, solve, marginal_matrix, check_steps
    from demo import problem


class TestGeometry(unittest.TestCase):
    def test_project_matches_independent_least_squares(self):
        rng = np.random.default_rng(4)
        A = rng.normal(size=(6,11))
        A[-1] = A[0] + 3*A[3]
        g = rng.normal(size=11)
        v = g - A.T @ np.linalg.lstsq(A.T, g, rcond=None)[0]
        r = project(g,A,epsilon=.25)
        self.assertEqual((r['rank'],r['nullity']),(5,6))
        np.testing.assert_allclose(v,r['projected'],atol=1e-13)
        self.assertAlmostEqual(np.linalg.norm(r['u']),.25)
        self.assertAlmostEqual(g@r['u'],r['gain'])
        self.assertLess(np.linalg.norm(A@r['u']),1e-14)

    def test_local_control_not_global(self):
        p,J,x,h,_ = problem()
        local = solve(p[:4], J[:4], x[:4], h[:4])
        self.assertEqual((local['rank'],local['nullity']), (1,1))
        self.assertAlmostEqual(local['gain'],.08)
        self.assertAlmostEqual(np.max(np.abs(marginal_matrix(x)@J@local['u'])),.03)
        cond = solve(p[:4],J[:4],x[:4],h[:4],scope='conditional')
        self.assertEqual(cond['rank'],0)
        self.assertAlmostEqual(cond['gain'],.16)
        global_fit = solve(p,J,x,h,scope='full')
        self.assertEqual(global_fit['nullity'],0)
        self.assertEqual(global_fit['gain'],0.)
        np.testing.assert_array_equal(global_fit['u'],np.zeros(2))

    def test_global_control_and_even_order_changes(self):
        p,J,x,h,model = problem(True)
        r = solve(p,J,x,h,scope='full')
        self.assertEqual(r['nullity'],1)
        self.assertAlmostEqual(r['gain'],.08/np.sqrt(2))
        u = np.array([1.,0.,-1.])/np.sqrt(2)
        np.testing.assert_allclose(u,r['u'],atol=1e-14)
        a,b = [check_steps(p,model(t*u),model(-t*u),x,h,t,'full') for t in [.1,.01]]
        self.assertLess(b['marginal_slope_inf'],1e-12)
        self.assertAlmostEqual(b['slope'],r['gain'],delta=1e-7)
        self.assertGreater(b['plus_drift_inf'],1e-8)
        self.assertAlmostEqual(a['plus_drift_inf']/b['plus_drift_inf'],100.,delta=.01)

    def test_alias_pooling_and_extra(self):
        p,J,x,h,model = problem(True)
        # Split the same command into multiple disjoint token paths.
        i = [0,0,1,2,3,4,5]
        f = np.array([.4,.6,1,1,1,1,1])
        r = solve(f*p[i], J[i]*f[:,None], x[i], h[i], scope='full')
        self.assertAlmostEqual(r['gain'],.08/np.sqrt(2))
        k = solve(p,J,x,h,scope='full',extra=[[1.,0.,0.]])
        self.assertEqual(k['gain'],0)

    def test_event_scale_and_constraint_equilibration(self):
        p,J,x,h,_ = problem()
        factor = 1e-200
        r = solve(p[:4]*factor, J[:4]*factor, x[:4], h[:4])
        self.assertEqual(r['rank'],1)
        self.assertAlmostEqual(r['unit_gain']/factor,.08)
        q = solve(p[:4]*factor, J[:4]*factor, x[:4], h[:4], 'conditional')
        self.assertAlmostEqual(q['unit_gain'],.16)
        rc = project([1.,2.,3.],[[1.,0.,0.],[0.,1e-200,0.]])
        self.assertEqual(rc['rank'],2)
        self.assertAlmostEqual(rc['gain'],3.)

    def test_additive_response_zero_and_zero_budget(self):
        p,J,x,_,_ = problem(True)
        r = solve(p,J,x,2*x[:,0]-4*x[:,1]+3,scope='full')
        self.assertEqual(r['gain'],0.)
        np.testing.assert_array_equal(r['u'],np.zeros(3))
        self.assertEqual(project([4.,2.],[[0.,0.]],epsilon=0)['gain'],0.)

    def test_general_conditional_quotient(self):
        p,J,x,h,model = problem()
        h = np.array([2.,-1.,3.,8.])
        J = J.copy()
        J[0,1] += .005
        J[1,1] -= .005
        r = solve(p[:4],J[:4],x[:4],h,scope='conditional')
        slope = []
        for d in J[:4].T:
            a = p[:4]+1e-6*d
            b = p[:4]-1e-6*d
            slope.append(h @ (a/a.sum() - b/b.sum()) / 2e-6)
        np.testing.assert_allclose(r['gradient'],slope,atol=1e-9)

    def test_singular_tolerance_and_input_guards(self):
        r = project([0.,1.],[[1.,0.],[1.,1e-10]])
        self.assertEqual([s['rank'] for s in r['sensitivity']],[2,1,1])
        p,J,x,h,_ = problem()
        for args in [(p[:4],J[:4],x[:4],h[:4],'full'),(p,J+1,x,h,'full'),
                     (p[:-1],J,x,h,'absolute'),(p,J,x,h,'invalid'),(p*0,J,x,h,'conditional')]:
            with self.assertRaises(ValueError):
                solve(*args)
        for g,A in [([0],[[]]),([1],[[np.nan]]),([1,2],[[1]])]:
            with self.assertRaises(ValueError):
                project(g,A)


if __name__ == '__main__':
    unittest.main()
