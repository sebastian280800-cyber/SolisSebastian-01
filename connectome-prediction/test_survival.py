import unittest
import numpy as np
from survival import (fit_preprocessor,transform,fit_cox,predict_risk,concordance,
                      km_curve,step_value,ipcw_brier,synthetic_cohort,nested_evaluation)


class SurvivalTests(unittest.TestCase):
    def test_train_only_preprocessing(self):
        p=fit_preprocessor([[1,4],[3,np.nan],[5,4]])
        np.testing.assert_allclose(p[0],[3,4])
        np.testing.assert_allclose(transform([[np.nan,4]],p),[[0,0]])
        self.assertGreater(transform([[100,4]],p)[0,0],10)

    def test_all_missing_rejected(self):
        with self.assertRaises(ValueError):
            fit_preprocessor([[np.nan],[np.nan]])

    def test_breslow_ties(self):
        m=fit_cox(np.zeros((3,1)),[1,1,2],[1,1,0],.1)
        np.testing.assert_allclose(m["beta"],[0])
        np.testing.assert_allclose(predict_risk(m,[[0]],1),[1-np.exp(-2/3)])
        np.testing.assert_allclose(predict_risk(m,[[0]],.5),[0])

    def test_concordance(self):
        self.assertEqual(concordance([1,2,3],[1,1,0],[3,2,1]),1)
        self.assertEqual(concordance([1,2,3],[1,1,0],[1,2,3]),0)
        self.assertEqual(concordance([1,2,3],[1,1,0],[1,1,1]),.5)

    def test_km_left_limit(self):
        c=km_curve([1,2,3],[1,0,1])
        self.assertAlmostEqual(float(step_value(c,1,left=True)),1)
        self.assertAlmostEqual(float(step_value(c,1)),2/3)

    def test_ipcw_no_censor(self):
        b=ipcw_brier([1,2,3],[1,1,1],[1,3],[1,1],[.8,.2],2)
        self.assertAlmostEqual(b,.04)

    def test_ipcw_unsupported(self):
        self.assertIsNone(ipcw_brier([1,2,3],[0,0,0],[1,3],[1,1],[.8,.2],3))

    def test_nested_smoke(self):
        x,t,e=synthetic_cohort(90,42)
        r=nested_evaluation(x,t,e,outer_folds=3,inner_folds=2,penalties=(.1,1.))
        self.assertEqual(len(r["outer_fold"]),90)
        self.assertEqual(set(r["outer_fold"]),{0,1,2})
        self.assertEqual(len(r["paired_increment_vs_clinical_imaging"]),3)
        for m in r["models"].values():
            self.assertEqual(len(m["folds"]),3)
            self.assertEqual(len(m["oof_risk"]),90)
            self.assertTrue(all(0<=v<=1 for v in m["oof_risk"]))
            self.assertTrue(0<=m["mean_fold_harrell_c"]<=1)


if __name__=="__main__":
    unittest.main()
