import unittest
import numpy as np
from spatial import spatial_evolution, dose_escape, mask_on_grid, synthetic_example as spatial_demo
from networks import compare_networks, resection_perturbation, synthetic_example as network_demo


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.b = np.zeros((3,3,3), bool)
        self.b[0,0,0] = True
        self.f = self.b.copy()
        self.f[1,0,0] = True
        self.a = np.diag([2.,1.,1.,1.])

    def test_anisotropic_distance_and_volume(self):
        result = spatial_evolution(self.b, self.f, self.a, self.a, (1,2))
        self.assertEqual(result["voxel_counts"]["new"], 1)
        self.assertAlmostEqual(result["volumes_ml"]["new"], .002)
        self.assertAlmostEqual(result["median_new_voxel_distance_mm"], 2)
        self.assertEqual([x["new_voxels_beyond"] for x in result["distance_sensitivity"]], [1,0])

    def test_mismatched_grid(self):
        with self.assertRaises(ValueError):
            spatial_evolution(self.b, self.f, self.a, np.eye(4))

    def test_nonbinary_mask_rejected(self):
        with self.assertRaises(ValueError):
            mask_on_grid(self.b.astype(int)*2, self.a, self.b.shape, self.a)

    def test_dose_escape(self):
        dose = np.zeros(self.b.shape)
        dose[1,0,0] = 20
        rows = dose_escape(self.b, self.f, dose, self.a, self.a, self.a, (10,30))
        self.assertEqual([x["fraction_of_new"] for x in rows], [0.,1.])

    def test_no_new_territory(self):
        result = spatial_evolution(self.b, self.b, self.a, self.a)
        self.assertIsNone(result["median_new_voxel_distance_mm"])
        self.assertEqual(result["dice"], 1)

    def test_demo(self):
        result = spatial_demo()
        self.assertGreater(result["evolution"]["voxel_counts"]["new"], 0)


class NetworkTests(unittest.TestCase):
    def test_identical_network(self):
        w = [[0,1,2],[1,0,3],[2,3,0]]
        result = compare_networks(w,w)
        self.assertAlmostEqual(result["edge_jaccard"],1)
        self.assertAlmostEqual(result["shared_edge_spearman"],1)
        self.assertAlmostEqual(result["median_abs_normalized_path_cost_difference"],0)

    def test_complete_intersection(self):
        w = [[0,1],[1,0]]
        result = resection_perturbation(w,[(0,1,1,[(-2,0,0),(2,0,0)])],(0,0,0),1)
        self.assertEqual(result["lost_reachability"],[1])

    def test_demo(self):
        result = network_demo()
        self.assertEqual(len(result["resection_radius_sensitivity"]),3)


if __name__ == "__main__":
    unittest.main()
