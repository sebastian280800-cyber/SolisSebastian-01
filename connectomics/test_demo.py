import math
import unittest

from demo import (
    geometry_matched_distance, lesion_edge_burden, shortest_paths,
    synthetic_example,
)


class ConnectomicsTests(unittest.TestCase):
    def test_indirect_path_can_be_cheaper(self):
        w = [[0, 4, 1], [4, 0, 4], [1, 4, 0]]
        self.assertEqual(shortest_paths(w, [0]), [0, .25, .5])

    def test_unreachable(self):
        self.assertTrue(math.isinf(shortest_paths([[0, 0], [0, 0]], [0])[1]))

    def test_asymmetric_rejected(self):
        with self.assertRaises(ValueError):
            shortest_paths([[0, 1], [0, 0]], [0])

    def test_geometry_matching(self):
        coords = [(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
        w = [[0, 2, 1], [2, 0, 0], [1, 0, 0]]
        row = geometry_matched_distance(coords, w, [0], [1], 0)[0]
        self.assertEqual(row["matched_control_nodes"], [2])
        self.assertAlmostEqual(row["expected_minus_observed"], .5)

    def test_no_match(self):
        row = geometry_matched_distance([(0, 0, 0), (1, 0, 0)], [[0, 1], [1, 0]], [0], [1], 0)[0]
        self.assertEqual(row["status"], "no_matches")
        self.assertIsNone(row["expected_minus_observed"])

    def test_intersection_between_vertices_and_edge_orientation(self):
        tracts = [(0, 1, 2, [(-2, 0, 0), (2, 0, 0)]),
                  (1, 0, 1, [(-2, 2, 0), (2, 2, 0)])]
        row = lesion_edge_burden(tracts, (0, 0, 0), .5)[0]
        self.assertAlmostEqual(row["intersection_fraction"], 2/3)

    def test_demo(self):
        result = synthetic_example()
        self.assertTrue(all(r["status"] == "ok" for r in result["distance_analysis"]))
        self.assertEqual(result["lesion_edge_burden"][1]["intersection_fraction"], 0)


if __name__ == "__main__":
    unittest.main()
