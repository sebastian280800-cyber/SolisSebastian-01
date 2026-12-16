import unittest
import numpy as np
from meta import log_risk_ratios, random_effects, synthetic_example


class MetaTests(unittest.TestCase):
    def test_known_risk_ratio(self):
        y,v,omitted = log_risk_ratios([(10,100,20,100)])
        self.assertAlmostEqual(y[0],np.log(.5))
        self.assertAlmostEqual(v[0],.13)
        self.assertEqual(omitted,[])

    def test_zero_events(self):
        y,v,omitted = log_risk_ratios([(0,10,2,10),(0,10,0,10)])
        self.assertEqual(omitted,[1])
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue((v>0).all())

    def test_identical_effects(self):
        result = random_effects([-.5]*4,[.1]*4)
        self.assertAlmostEqual(result["tau_squared"],0,places=7)
        self.assertAlmostEqual(result["log_rr"],-.5)
        self.assertEqual(result["inference"],"modified Hartung-Knapp")
        self.assertIsNotNone(result["prediction_interval_rr"])

    def test_two_studies(self):
        result = random_effects([-.5,-.2],[.1,.1])
        self.assertEqual(result["inference"],"Wald")
        self.assertIsNone(result["prediction_interval_rr"])

    def test_invalid_variance(self):
        with self.assertRaises(ValueError):
            random_effects([-.5,-.2],[.1,0])

    def test_demo(self):
        self.assertEqual(synthetic_example()["pooled"]["k"],5)


if __name__ == "__main__":
    unittest.main()
