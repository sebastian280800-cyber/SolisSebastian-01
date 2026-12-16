import unittest
from topology import weight_null,example


class NullTests(unittest.TestCase):
    def test_reproducible(self):
        self.assertEqual(example(),example())

    def test_p_bounds(self):
        r=weight_null([[0,1,2],[1,0,3],[2,3,0]],19,7)
        self.assertGreaterEqual(r["upper_tail_monte_carlo_p"],.05)
        self.assertLessEqual(r["upper_tail_monte_carlo_p"],1)

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):
            weight_null([[0,1],[1,0]])


if __name__=="__main__":
    unittest.main()
