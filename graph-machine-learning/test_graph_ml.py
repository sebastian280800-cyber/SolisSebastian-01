import unittest
import numpy as np
from graph_ml import normalize_adjacency,synthetic_subjects,split_groups,batch,initialize,forward,loss_gradient,masked_edges,example


class GraphTests(unittest.TestCase):
    def test_normalization(self):
        np.testing.assert_allclose(normalize_adjacency([[0,1],[1,0]]),np.full((2,2),.5))

    def test_isolated_nodes(self):
        np.testing.assert_allclose(normalize_adjacency([[0,0],[0,0]]),np.eye(2))

    def test_invalid_adjacency(self):
        with self.assertRaises(ValueError):
            normalize_adjacency([[0,1],[0,0]])

    def test_group_split(self):
        records=synthetic_subjects(20)
        splits=split_groups(records)
        ids=[set(r["group"] for r in s) for s in splits]
        self.assertEqual(len(set.union(*ids)),20)
        self.assertFalse(ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
        self.assertEqual(sum(map(len,splits)),len(records))
        for s in splits:
            self.assertEqual(set(r["label"] for r in s),{0,1})

    def test_permutation_invariance(self):
        r=synthetic_subjects(12)[0]
        s,x,_=batch([r]);p=initialize()
        order=np.random.default_rng(7).permutation(len(r["w"]))
        other={**r,"w":r["w"][np.ix_(order,order)],"x":r["x"][order]}
        a,b,_=batch([other])
        np.testing.assert_allclose(forward(s,x,p)[0],forward(a,b,p)[0],atol=1e-12)

    def test_gradient_finite_difference(self):
        s,x,y=batch(synthetic_subjects(12)[:4])
        p=initialize();_,g=loss_gradient(s,x,y,p)
        eps=1e-6
        for k,index in [(0,(0,0)),(2,(0,0)),(4,(0,)),(5,(0,))]:
            original=p[k][index]
            p[k][index]=original+eps; a=loss_gradient(s,x,y,p)[0]
            p[k][index]=original-eps; b=loss_gradient(s,x,y,p)[0]
            p[k][index]=original
            self.assertAlmostEqual(g[k][index],(a-b)/(2*eps),places=5)

    def test_heldout_edge_removal(self):
        w=synthetic_subjects(12)[0]["w"]
        a,pairs,y=masked_edges(w)
        for (i,j),label in zip(pairs,y):
            self.assertEqual(a[i,j],0)
            self.assertEqual(int(w[i,j]>0),label)
        np.testing.assert_allclose(a,a.T)

    def test_smoke(self):
        r=example(groups=20,epochs=8)
        for m in r["classification"]["subject_metrics"].values():
            self.assertTrue(all(0<=v<=1 for v in m.values()))
        self.assertGreater(r["link_prediction"]["test_pairs"],0)

    def test_reproducibility(self):
        a=example(groups=20,epochs=5)
        b=example(groups=20,epochs=5)
        self.assertEqual(a,b)


if __name__=="__main__":
    unittest.main()
