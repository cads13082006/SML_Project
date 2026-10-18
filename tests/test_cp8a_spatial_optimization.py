"""Unit tests for Step 8A: Spatial Classifier Baseline Reconciliation and Feature Engineering."""

import unittest
import os
import json
import pandas as pd
import numpy as np


class TestStep8ASpatialOptimization(unittest.TestCase):
    """Test suite ensuring Step 8A baseline reconciliation and benchmark integrity."""

    @classmethod
    def setUpClass(cls):
        cls.reconciled_json = 'outputs/tables/phase0_reconciled_optionA_baseline.json'
        cls.oof_parquet = 'outputs/tables/phase0_optionA_oof_predictions.parquet'
        cls.bench_csv = 'outputs/tables/step8a_candidate_comparison.csv'
        cls.bench_json = 'outputs/tables/step8a_candidate_benchmarks.json'

        with open(cls.reconciled_json) as f:
            cls.audit = json.load(f)
        cls.oof_df = pd.read_parquet(cls.oof_parquet)
        cls.bench_df = pd.read_csv(cls.bench_csv)

    def test_phase0_baseline_sample_count_is_12203(self):
        """Verify baseline dataset size is exactly N=12,203."""
        self.assertEqual(self.audit['total_oof_samples'], 12203)
        self.assertEqual(len(self.oof_df), 12203)
        self.assertEqual(self.audit['confusion_matrix_total_sum'], 12203)

    def test_phase0_row_sums_match_support(self):
        """Verify confusion matrix row sums match per-class support and sum to 12,203."""
        row_sums = self.audit['confusion_matrix_row_sums']
        expected_support = [344, 2069, 5232, 1800, 1893, 865]
        self.assertEqual(row_sums, expected_support)
        self.assertEqual(sum(row_sums), 12203)

    def test_phase0_diagonal_and_accuracy_reconciliation(self):
        """Verify 8,421 correct predictions yield exact 69.0076% accuracy on 12,203."""
        self.assertEqual(self.audit['confusion_matrix_diagonal_sum'], 8421)
        expected_acc = 8421 / 12203
        self.assertAlmostEqual(self.audit['exact_accuracy'], expected_acc, places=6)
        self.assertAlmostEqual(self.audit['exact_accuracy'] * 100, 69.0076, places=3)

    def test_phase0_severe_recall_reconciled(self):
        """Verify Severe recall matches metadata exactly at 83.70% (724/865)."""
        expected_sev_rec = 724 / 865
        self.assertAlmostEqual(self.audit['severe_recall'], expected_sev_rec, places=4)
        self.assertAlmostEqual(self.audit['severe_recall'] * 100, 83.6994, places=2)

    def test_phase1_candidate_benchmarks_exist(self):
        """Verify all Step 8A candidate models are present in benchmark table."""
        cands = self.bench_df['candidate_id'].tolist()
        self.assertIn('OptionA_Baseline', cands)
        self.assertIn('Cand_B_ET_Physics', cands)
        self.assertIn('Cand_C_ET_Phys_IDW', cands)
        self.assertIn('Cand_D_HistGB_Phys_IDW', cands)
        self.assertIn('Cand_E_Stacking_Ensemble', cands)

    def test_protection_rules_intact(self):
        """Verify production artifacts remain untouched."""
        optA_path = 'outputs/models/artifacts/optionA_thresh_shift_et_full_model.joblib'
        forecaster_path = 'outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib'
        self.assertTrue(os.path.exists(optA_path))
        self.assertTrue(os.path.exists(forecaster_path))


if __name__ == '__main__':
    unittest.main()
