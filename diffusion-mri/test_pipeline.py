import tempfile
import unittest
from pathlib import Path
import numpy as np
import nibabel as nib
from pipeline import phantom,run,endpoint_matrix,graph_summary,load_inputs


class DiffusionTests(unittest.TestCase):
    def test_phantom_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=phantom(root/"input")
            paths=[folder/x for x in ("dwi.nii.gz","dwi.bval","dwi.bvec","mask.nii.gz","seeds.nii.gz","labels.nii.gz")]
            qc=run(paths,root/"output",source="synthetic test")
            self.assertEqual(qc["tracked_streamlines"],9)
            self.assertEqual(qc["assigned_streamlines"],9)
            self.assertAlmostEqual(qc["mean_md_mm2_s"],.0007,places=6)
            self.assertAlmostEqual(qc["mean_fa"],.7698,places=3)
            self.assertTrue((root/"output"/"tracks.tck").exists())
            self.assertEqual(len(nib.streamlines.load(str(root/"output"/"tracks.tck")).streamlines),9)
            self.assertEqual(qc["graph"]["edges"],1)
            self.assertAlmostEqual(qc["graph"]["global_efficiency"],9)

    def test_endpoint_rejection_and_label_order(self):
        labels=np.array([7,0,3]).reshape(3,1,1)
        tracks=[np.array([[0,0,0],[2,0,0]]),np.array([[0,0,0],[1,0,0]])]
        ids,w,rejected=endpoint_matrix(tracks,labels)
        np.testing.assert_array_equal(ids,[3,7])
        np.testing.assert_array_equal(w,[[0,1],[1,0]])
        self.assertEqual(rejected["unlabeled"],1)

    def test_disconnected_graph(self):
        result=graph_summary([[0,2,0],[2,0,0],[0,0,0]])
        self.assertAlmostEqual(result["global_efficiency"],2/3)

    def test_grid_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=phantom(tmp)
            m=nib.load(str(f/"mask.nii.gz"))
            a=m.affine.copy();a[0,3]=3
            nib.save(nib.Nifti1Image(m.get_fdata(),a),f/"mask.nii.gz")
            paths=[f/x for x in ("dwi.nii.gz","dwi.bval","dwi.bvec","mask.nii.gz","seeds.nii.gz","labels.nii.gz")]
            with self.assertRaisesRegex(ValueError,"grids"):
                load_inputs(*paths)


if __name__=="__main__":
    unittest.main()
