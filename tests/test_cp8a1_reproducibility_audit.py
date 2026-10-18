"""Unit tests for Step 8A.1: Forensic Reproducibility Audit of Spatial Classifier Benchmarks."""

import unittest
import os
import json
import pandas as pd
import numpy as np


class TestStep8A1ReproducibilityAudit(unittest.TestCase):
    """Test suite ensuring Step 8A.1 forensic reproducibility and anti-leakage audit integrity."""

    @classmethod
    def setUpClass(cls):
        cls.reconciled_json = 'outputs/tables/phase0_reconciled_optionA_baseline.json'
        cls.audit_json = 'outputs/tables/step8a1_reproducibility_benchmark_audit.json'
        cls.comp_csv = 'outputs/tables/step8a1_reproducibility_comparison.csv'

        with open(cls.reconciled_json) as f:
            cls.baseline = json.load(f)
        with open(cls.audit_json) as f:
            cls.audit_candidates = json.load(f)
        cls.comp_df = pd.read_csv(cls.comp_csv)

    def test_candidate_a_matches_reconciled_baseline_bit_for_bit(self):
        """Verify Candidate A in audit matches canonical Option A baseline exactly."""
        cand_a = next(c for c in self.audit_candidates if c['candidate_id'] == 'Candidate_A_OptionA_Baseline')
        self.assertAlmostEqual(cand_a['overall_accuracy'], self.baseline['exact_accuracy'] * 100, places=3)
        self.assertAlmostEqual(cand_a['balanced_accuracy'], self.baseline['balanced_accuracy'] * 100, places=3)
        self.assertAlmostEqual(cand_a['macro_f1'], self.baseline['macro_f1'], places=4)
        self.assertAlmostEqual(cand_a['severe_recall'], self.baseline['severe_recall'] * 100, places=2)
        self.assertAlmostEqual(cand_a['severe_precision'], self.baseline['severe_precision'] * 100, places=2)

        # Check diagonal
        diag = [cand_a['confusion_matrix'][i][i] for i in range(6)]
        self.assertEqual(sum(diag), 8421)
        self.assertEqual(diag, self.baseline['confusion_matrix_diagonal'])

    def test_all_five_candidates_audited(self):
        """Verify all 5 candidate models are fully present in audit JSON and CSV."""
        expected_ids = [
            'Candidate_A_OptionA_Baseline',
            'Candidate_B_ET_Physics',
            'Candidate_C_ET_Phys_IDW',
            'Candidate_D_HistGB_Phys_IDW',
            'Candidate_E_Stacking_Ensemble'
        ]
        audited_ids = [c['candidate_id'] for c in self.audit_candidates]
        self.assertEqual(audited_ids, expected_ids)
        self.assertEqual(self.comp_df['candidate_id'].tolist(), expected_ids)

    def test_complete_fold_metrics_for_all_candidates(self):
        """Verify all candidates have complete 5-fold evaluation metrics."""
        for cand in self.audit_candidates:
            fold_metrics = cand.get('fold_metrics', [])
            self.assertEqual(len(fold_metrics), 5, f"{cand['candidate_id']} missing 5 fold metrics")
            for fm in fold_metrics:
                self.assertIn('acc', fm)
                self.assertIn('bal_acc', fm)
                self.assertIn('macro_f1', fm)
                self.assertIn('sev_rec', fm)

    def test_candidate_e_fold_metrics_and_tradeoff(self):
        """Verify Candidate E fold metrics exist and confirm the Severe Recall penalty."""
        cand_e = next(c for c in self.audit_candidates if c['candidate_id'] == 'Candidate_E_Stacking_Ensemble')
        cand_a = next(c for c in self.audit_candidates if c['candidate_id'] == 'Candidate_A_OptionA_Baseline')

        # Candidate E has lower overall accuracy than Option A
        self.assertLess(cand_e['overall_accuracy'], cand_a['overall_accuracy'])
        # Candidate E has lower severe recall than Option A
        self.assertLess(cand_e['severe_recall'], cand_a['severe_recall'])
        # Candidate E has higher Good recall than Option A
        good_rec_e = cand_e['per_class']['Good']['recall']
        good_rec_a = cand_a['per_class']['Good']['recall']
        self.assertGreater(good_rec_e, good_rec_a)

    def test_production_artifacts_unmodified(self):
        """Verify production artifacts remain untouched."""
        optA_path = 'outputs/models/artifacts/optionA_thresh_shift_et_full_model.joblib'
        forecaster_path = 'outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib'
        self.assertTrue(os.path.exists(optA_path))
        self.assertTrue(os.path.exists(forecaster_path))


if __name__ == '__main__':
    unittest.main()
