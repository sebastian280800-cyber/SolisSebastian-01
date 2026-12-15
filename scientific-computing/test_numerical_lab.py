import unittest
import numpy as np
from numerical_lab import heat, poisson_fem, run


class NumericalTests(unittest.TestCase):
    def test_boundaries_and_finiteness(self):
        for solver in (heat, poisson_fem):
            _, u, error = solver(40)
            np.testing.assert_allclose(u[[0,-1]], 0)
            self.assertTrue(np.isfinite(u).all())
            self.assertLess(error, 0.002)

    def test_convergence(self):
        report = run()
        for name in ('heat_fd','poisson_fem'):
            self.assertTrue(all(1.8 < p < 2.2 for p in report[name]['observed_orders']))

    def test_reject_unstable_step(self):
        with self.assertRaises(ValueError):
            heat(cfl=0.6)


if __name__ == '__main__':
    unittest.main()
