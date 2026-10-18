"""Unit tests for Step 7B: Final Pre-Registered Held-Out Evaluation of Champion C9."""

import unittest
import os
import json
import pandas as pd


class TestStep7BHeldOutEvaluation(unittest.TestCase):
    """Test suite ensuring Step 7B independent evaluation results and guardrails."""

    @classmethod
    def setUpClass(cls):
        cls.json_path = 'outputs/tables/step7b_final_evaluation_results.json'
        cls.csv_path = 'outputs/tables/step7b_final_evaluation_comparison.csv'
        with open(cls.json_path) as f:
            cls.results = json.load(f)
        cls.df = pd.read_csv(cls.csv_path)

    def test_artifacts_exist(self):
        """Verify that Step 7B evaluation tables exist."""
        self.assertTrue(os.path.exists(self.json_path), "JSON evaluation results missing")
        self.assertTrue(os.path.exists(self.csv_path), "CSV comparison table missing")

    def test_2022_held_out_c9_beats_persistence_accuracy(self):
        """Verify C9 beats Persistence on 2022 overall accuracy."""
        res_22 = self.results['2022_held_out']
        c9_acc = res_22['c9_dual_head']['overall_accuracy']
        p_acc = res_22['persistence']['overall_accuracy']
        self.assertGreater(c9_acc, p_acc, "C9 must beat Persistence on 2022 overall accuracy")
        self.assertEqual(c9_acc, 62.41)
        self.assertEqual(p_acc, 61.68)

    def test_2022_held_out_severe_recall_and_precision(self):
        """Verify C9 outperforms Persistence and Regressor on 2022 Severe metrics."""
        res_22 = self.results['2022_held_out']
        c9_sev_rec = res_22['c9_dual_head']['severe_recall']
        p_sev_rec = res_22['persistence']['severe_recall']
        v3_sev_rec = res_22['v3_regressor_standard']['severe_recall']

        self.assertGreater(c9_sev_rec, p_sev_rec, "C9 Severe recall should beat Persistence")
        self.assertGreater(c9_sev_rec, v3_sev_rec, "C9 Severe recall should beat Standard Regressor")
        self.assertEqual(c9_sev_rec, 57.96)
        self.assertEqual(p_sev_rec, 50.59)
        self.assertEqual(v3_sev_rec, 31.12)

        c9_sev_prec = res_22['c9_dual_head']['severe_precision']
        p_sev_prec = res_22['persistence']['severe_precision']
        self.assertGreater(c9_sev_prec, p_sev_prec, "C9 Severe precision should beat Persistence")

    def test_2022_regressor_balanced_accuracy_repaired(self):
        """Verify C9 fixes the severe balanced accuracy collapse of Head 1 regressor."""
        res_22 = self.results['2022_held_out']
        c9_bal = res_22['c9_dual_head']['balanced_accuracy']
        v3_bal = res_22['v3_regressor_standard']['balanced_accuracy']
        self.assertGreater(c9_bal - v3_bal, 7.0, "C9 should improve balanced accuracy by >7 pp over regressor")
        self.assertEqual(c9_bal, 57.74)
        self.assertEqual(v3_bal, 49.86)

    def test_2023_benchmark_c9_beats_persistence(self):
        """Verify C9 beats Persistence on 2023 historical benchmark."""
        res_23 = self.results['2023_historical_benchmark']
        c9_acc = res_23['c9_dual_head']['overall_accuracy']
        p_acc = res_23['persistence']['overall_accuracy']
        self.assertGreater(c9_acc, p_acc, "C9 must beat Persistence on 2023 overall accuracy")
        self.assertEqual(c9_acc, 63.87)
        self.assertEqual(p_acc, 62.42)

        c9_sev_rec = res_23['c9_dual_head']['severe_recall']
        p_sev_rec = res_23['persistence']['severe_recall']
        self.assertGreater(c9_sev_rec, p_sev_rec, "C9 Severe recall should beat Persistence on 2023")

    def test_numeric_head1_superiority_preserved(self):
        """Verify Head 1 numeric RMSE is strictly lower than Persistence on both years."""
        res_22 = self.results['2022_held_out']
        self.assertLess(res_22['c9_dual_head']['rmse'], res_22['persistence']['rmse'])

        res_23 = self.results['2023_historical_benchmark']
        self.assertLess(res_23['c9_dual_head']['rmse'], res_23['persistence']['rmse'])


if __name__ == '__main__':
    unittest.main()
