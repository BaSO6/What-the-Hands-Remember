import unittest

import numpy as np

if __package__:
    from .four_cell import project_four_cell
else:
    from four_cell import project_four_cell


class FourCellTests(unittest.TestCase):
    def test_full_softmax_with_outside_mass(self):
        p = np.array([.02, .08, .04, .26, .25, .35])
        v = np.array([1., -2., .5, 3., -1.2, .6])
        h = np.array([[0., 1.], [2., 1.], [3., 0.], [7., 1.], [5., 0.], [9., 1.]])
        c = np.array([1., -1., -1., 1.])
        score = v - p @ v
        r = project_four_cell(np.log(p[:4]), score[:4], h[:4])

        def policy(t):
            weights = p * np.exp(t * v)
            return weights / weights.sum()

        eps = 1e-5
        dp = (policy(eps) - policy(-eps)) / (2 * eps)
        self.assertAlmostEqual(r["cell_mass"], .4)
        self.assertAlmostEqual(r["mass_derivative"], dp[:4].sum())
        np.testing.assert_allclose(r["four_cell_total"], dp[:4] @ h[:4])
        self.assertFalse(np.allclose(r["four_cell_total"], dp @ h))
        np.testing.assert_allclose(r["projected"] + r["residual"], r["four_cell_total"])

        # Independent weighted least squares on the finite-difference tangent.
        w = np.sqrt(p[:4])
        alpha = np.linalg.lstsq((c / w)[:, None], dp[:4] / w, rcond=None)[0][0]
        self.assertAlmostEqual(r["alpha"], alpha)
        d = np.r_[alpha * c, 0., 0.]
        for axis in (0, 1):
            np.testing.assert_allclose(d[:4].reshape(2, 2).sum(axis), 0.)
        slope = ((p + eps * d) @ h - (p - eps * d) @ h) / (2 * eps)
        np.testing.assert_allclose(r["projected"], slope)
        self.assertAlmostEqual(r["projected_fisher"], (d**2 / p).sum())
        self.assertAlmostEqual(r["four_cell_fisher"], (dp[:4]**2 / p[:4]).sum())
        self.assertLess(r["projected_fisher"], r["four_cell_fisher"])

    def test_same_mean_different_risk(self):
        # p_t = (1 + t*X*R)/4, displacement Y = X + R.
        lp = np.log(np.full(4, .25))
        score = [1., -1., -1., 1.]
        y = np.array([-2., 0., 0., 2.])
        mean = project_four_cell(lp, score, y)
        risk = project_four_cell(lp, score, abs(y) == 2)
        self.assertEqual(mean["contrast"], 0.)
        self.assertEqual(mean["projected"], 0.)
        self.assertEqual(risk["contrast"], 2.)
        self.assertEqual(risk["projected"], .5)
        self.assertEqual(risk["residual"], 0.)
        self.assertEqual(risk["projected_fisher"], 1.)

    def test_additive_score_has_no_interaction(self):
        r = project_four_cell(np.log([.1, .2, .25, .05]), [1, 2, 3, 4], [0, 0, 0, 1])
        self.assertEqual(r["alpha"], 0.)
        self.assertGreater(r["four_cell_total"], 0.)

    def test_small_absolute_probability(self):
        r = project_four_cell([-708.3] * 4, [1, -1, -1, 1], [1, 0, 0, 0])
        self.assertAlmostEqual(r["projected"] / np.exp(-708.3), 1.)

    def test_invalid_inputs(self):
        valid = [np.full(4, -2.), np.ones(4), np.ones(4)]
        for index, value in [(0, [-np.inf] * 4), (0, [-800.] * 4), (0, [-1.] * 4),
                             (1, [1, 2, 3]), (1, [np.nan] * 4), (2, [1, 2, 3]),
                             (2, np.empty((4, 0))), (2, [0., 0., 1., np.nan])]:
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                args = list(valid)
                args[index] = value
                project_four_cell(*args)


if __name__ == "__main__":
    unittest.main()
