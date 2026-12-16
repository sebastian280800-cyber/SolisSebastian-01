import unittest
import numpy as np
from pipeline import region_fingerprint,matched_contrast,analyze,example


class LongitudinalTests(unittest.TestCase):
    def test_occupancy(self):
        atlas=np.array([1,1,2,2]).reshape(2,2,1)
        mask=np.array([1,1,1,0]).reshape(2,2,1)
        np.testing.assert_allclose(region_fingerprint(mask,atlas,[1,2]),[2/3,1/3])

    def test_unmapped_rejected(self):
        with self.assertRaises(ValueError):
            region_fingerprint(np.ones((1,1,1)),np.zeros((1,1,1)),[1])

    def test_geometry_known_answer(self):
        p,q=[1,0,0],[0,1,0]
        xyz=[[0,0,0],[1,0,0],[-1,0,0]]
        w=[[0,2,1],[2,0,0],[1,0,0]]
        r=matched_contrast(p,q,xyz,w,0)
        self.assertAlmostEqual(r["matched_target_mass"],1)
        self.assertAlmostEqual(r["expected_minus_observed"],.5)

    def test_unreachable(self):
        r=matched_contrast([1,0,0],[0,1,0],[[0,0,0],[1,0,0],[-1,0,0]],
                           [[0,0,1],[0,0,0],[1,0,0]],0)
        self.assertEqual(r["matched_target_mass"],0)
        self.assertIsNone(r["expected_minus_observed"])

    def test_empty_novel(self):
        atlas=np.array([1,2]).reshape(2,1,1)
        b=atlas==1
        r=analyze(b,b,atlas,[1,2],[[0,0,0],[1,0,0]],[[0,1],[1,0]])
        self.assertTrue(all(x["contrast"] is None for x in r))

    def test_sensitivity_nested(self):
        rows=example()["sensitivity"]
        counts=[r["novel_voxels"] for r in rows]
        self.assertGreater(counts[0],0)
        self.assertEqual(counts,sorted(counts,reverse=True))
        self.assertGreater(rows[0]["contrast"]["matched_target_mass"],0)


if __name__=="__main__":
    unittest.main()
