import unittest
import numpy as np
from models import network_metrics,virtual_lesion,heat_diffusion,reaction_diffusion,spatial_weight_null,synthetic_graph,example


class NetworkModelTests(unittest.TestCase):
    def test_two_node_efficiency(self):
        r=network_metrics([[0,2],[2,0]])
        self.assertAlmostEqual(r["global_efficiency"],2)
        self.assertEqual(r["degree"],[1,1])

    def test_disconnected_eigenvector_not_unique(self):
        w=[[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]]
        self.assertIsNone(network_metrics(w)["eigenvector_centrality_l2"])

    def test_virtual_lesion(self):
        r=virtual_lesion([[0,1,0],[1,0,1],[0,1,0]],[1])
        self.assertAlmostEqual(r["post_lesion_efficiency"],0)
        self.assertAlmostEqual(r["relative_efficiency_loss"],1)

    def test_two_node_heat_analytic(self):
        t=np.array([0,.5,1.])
        x=heat_diffusion([[0,1],[1,0]],[1,0],t)
        np.testing.assert_allclose(x[:,0],(1+np.exp(-2*t))/2,atol=1e-12)
        np.testing.assert_allclose(x.sum(axis=1),1,atol=1e-12)

    def test_heat_disconnected(self):
        x=heat_diffusion([[0,0],[0,0]],[1,0],[0,10])
        np.testing.assert_allclose(x,[[1,0],[1,0]])

    def test_logistic_without_diffusion(self):
        x=reaction_diffusion([[0,1],[1,0]],[.2,.4],2,10,diffusivity=0,growth=.3)
        expected=1/(1+(1/np.array([.2,.4])-1)*np.exp(-.6))
        np.testing.assert_allclose(x[-1],expected,atol=1e-12)

    def test_reaction_bounds(self):
        w,_=synthetic_graph()
        x=np.zeros(len(w));x[0]=1
        states=reaction_diffusion(w,x,5,40)
        self.assertTrue(np.all((states>=0)&(states<=1)))
        self.assertGreater(states[-1].sum(),1)

    def test_null_reproducibility(self):
        w,xyz=synthetic_graph()
        a=spatial_weight_null(w,xyz,[1.5,3.5],19,42)
        self.assertEqual(a,spatial_weight_null(w,xyz,[1.5,3.5],19,42))
        self.assertGreaterEqual(a["upper_tail_p"],.05)
        self.assertLessEqual(a["upper_tail_p"],1)
        self.assertEqual(sum(a["edges_per_bin"]),int(np.count_nonzero(w)/2))

    def test_degenerate_null(self):
        with self.assertRaises(ValueError):
            spatial_weight_null([[0,1],[1,0]],[[0,0,0],[1,0,0]],[1.5])

    def test_invalid_matrix(self):
        with self.assertRaises(ValueError):
            network_metrics([[0,1],[0,0]])

    def test_example(self):
        r=example()
        self.assertEqual(len(r["coordinates"]),16)
        self.assertEqual(len(r["heat_states"]),21)


if __name__=="__main__":
    unittest.main()
