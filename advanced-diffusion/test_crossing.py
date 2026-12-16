import tempfile
import unittest
from pathlib import Path
import numpy as np
import nibabel as nib
from crossing import phantom,reconstruct,sample_direction,track,endpoint_counts,run


class CrossingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.signals,cls.bvals,cls.bvecs,cls.response,cls.tissue,cls.labels=phantom()
        cls.vertices,cls.fod,cls.peaks,cls.fa,cls.tensor_dirs=reconstruct(cls.signals,cls.bvals,cls.bvecs,cls.response)

    def test_signal_mixture(self):
        np.testing.assert_allclose(self.signals[2],(self.signals[0]+self.signals[1])/2)

    def test_crossing_peaks(self):
        directions=np.asarray(self.peaks[2]["directions"])
        self.assertGreaterEqual(len(directions),2)
        for axis in ([1,0,0],[0,1,0]):
            self.assertGreater(np.max(np.abs(directions @ axis)),np.cos(np.deg2rad(20)))

    def test_single_fiber_peak(self):
        directions=np.asarray(self.peaks[0]["directions"])
        self.assertGreater(np.max(np.abs(directions[:,0])),np.cos(np.deg2rad(20)))

    def test_direction_constraint(self):
        vertices=np.array([[1,0,0],[-1,0,0],[0,1,0]])
        r=sample_direction(vertices,[1,1,10],np.random.default_rng(1),[1,0,0],30,0)
        np.testing.assert_array_equal(r,[1,0,0])

    def test_zero_fod(self):
        self.assertIsNone(sample_direction([[1,0,0]],[0],np.random.default_rng(1)))

    def test_seed_reproducibility(self):
        args=(self.tissue,self.vertices,self.fod)
        a,b=track(*args,n_tracks=8,seed=9),track(*args,n_tracks=8,seed=9)
        self.assertEqual(len(a),len(b))
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)

    def test_endpoint_bookkeeping(self):
        labels=np.array([1,0,2]).reshape(3,1,1)
        w,r=endpoint_counts([np.array([[0,0,0],[2,0,0]]),np.array([[0,0,0],[1,0,0]])],labels)
        self.assertEqual(w.sum(),2)
        self.assertEqual(r,1)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            r=run(root,n_tracks=24)
            self.assertGreater(r["generated_tracks"],0)
            self.assertEqual(r["generated_tracks"],r["assigned_tracks"]+r["rejected_tracks"])
            self.assertEqual(len(nib.streamlines.load(str(root/"tracks.tck")).streamlines),r["generated_tracks"])
            self.assertTrue((root/"fod_samples.npz").exists())


if __name__=="__main__":
    unittest.main()
