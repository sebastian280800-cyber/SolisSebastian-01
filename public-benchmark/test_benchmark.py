import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark import annex_key,verify,synthetic_fixture,benchmark,canonical_image,roundtrip


class BenchmarkTests(unittest.TestCase):
    def test_annex_key(self):
        d="a"*32
        self.assertEqual(annex_key(f"../../.git/annex/objects/MD5E-s12--{d}.nii.gz"),(12,"md5",d))

    def test_sha_key(self):
        d="b"*64
        self.assertEqual(annex_key(f"SHA256E-s24--{d}.nii.gz"),(24,"sha256",d))

    def test_invalid_pointer(self):
        with self.assertRaises(ValueError):
            annex_key("not a pointer")

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"data";p.write_bytes(b"test")
            key=(4,"md5",hashlib.md5(b"test").hexdigest())
            self.assertEqual(verify(p,key)["sha256"],hashlib.sha256(b"test").hexdigest())
            p.write_bytes(b"fail")
            with self.assertRaises(ValueError):verify(p,key)

    def test_linear_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths,_=synthetic_fixture(tmp)
            img,a=canonical_image(paths[0])
            self.assertLess(roundtrip(img,a)["normalized_rmse"],1e-6)

    def test_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths,meta=synthetic_fixture(tmp)
            r=benchmark(paths,meta)
            self.assertEqual(len(r["sessions"]),2)
            self.assertEqual(r["sessions"][0]["qc"]["orientation"],["R","A","S"])
            np.testing.assert_allclose(r["sessions"][0]["qc"]["voxel_spacing_mm"],[1.2,1.2,1.5])
            self.assertEqual(r["provenance"]["dataset"],"synthetic linear intensity fixture")


if __name__=="__main__":
    unittest.main()
