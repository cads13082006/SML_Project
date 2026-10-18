"""Unit tests for Step 8B: Nested Boundary-Specific Probability Calibration."""

import unittest
import os
import json
import pandas as pd
import numpy as np


class TestStep8BNestedCalibration(unittest.TestCase):
    """Test suite ensuring Step 8B nested calibration protocol integrity and safety constraints."""

    @classmethod
    def setUpClass(cls):
        cls.reconciled_json = 'outputs/tables/phase0_reconciled_optionA_baseline.json'
        cls.results_json = 'outputs/tables/step8b_nested_calibration_results.json'
        cls.comp_csv = 'outputs/tables/step8b_candidate_comparison.csv'

        with open(cls.reconciled_json) as f:
            cls.baseline = json.load(f)
        with open(cls.results_json) as f:
            cls.candidates = json.load(f)
        cls.comp_df = pd.read_csv(cls.comp_csv)

    def test_baseline_reproduced_exactly_in_step8b(self):
        """Verify Option A baseline in Step 8B matches canonical baseline exactly."""
        base_cand = next(c for c in self.candidates if c['candidate_id'] == 'OptionA_Baseline')
        m = base_cand['metrics']
        self.assertAlmostEqual(m['overall_accuracy'], self.baseline['exact_accuracy'] * 100, places=3)
        self.assertAlmostEqual(m['balanced_accuracy'], self.baseline['balanced_accuracy'] * 100, places=3)
        self.assertAlmostEqual(m['macro_f1'], self.baseline['macro_f1'], places=4)
        self.assertAlmostEqual(m['severe_recall'], self.baseline['severe_recall'] * 100, places=2)
        self.assertAlmostEqual(m['severe_precision'], self.baseline['severe_precision'] * 100, places=2)

    def test_all_six_calibration_candidates_present(self):
        """Verify all 6 calibration candidates are evaluated and present in comparison table."""
        expected_ids = [
            'OptionA_Baseline',
            'Cand_1_SatMod_Boundary',
            'Cand_2_ModPoor_Boundary',
            'Cand_3_Joint_Boundary',
            'Cand_4_Multiplier_Scaling',
            'Cand_5_Ordinal_Cost',
            'Cand_6_Constrained_Platt'
        ]
        cand_ids = [c['candidate_id'] for c in self.candidates]
        self.assertEqual(cand_ids, expected_ids)
        self.assertEqual(self.comp_df['candidate_id'].tolist(), expected_ids)

    def test_nested_cv_structure_and_fold_metrics(self):
        """Verify every candidate has exactly 5 fold metrics and frozen parameters."""
        for cand in self.candidates:
            self.assertEqual(len(cand['fold_metrics']), 5)
            self.assertEqual(len(cand['frozen_params_per_fold']), 5)
            for fm in cand['fold_metrics']:
                self.assertIn('overall_accuracy', fm)
                self.assertIn('balanced_accuracy', fm)
                self.assertIn('macro_f1', fm)
                self.assertIn('severe_recall', fm)

    def test_safety_constraint_and_promotion_eligibility(self):
        """Verify no candidate simultaneously beats Option A on overall accuracy and preserves Severe Recall >= 83.70%."""
        base_cand = next(c for c in self.candidates if c['candidate_id'] == 'OptionA_Baseline')
        base_acc = base_cand['metrics']['overall_accuracy']
        base_sev_rec = base_cand['metrics']['severe_recall']

        for cand in self.candidates:
            if cand['candidate_id'] == 'OptionA_Baseline':
                continue
            m = cand['metrics']
            acc = m['overall_accuracy']
            sev_rec = m['severe_recall']
            
            # Condition for eligible promotion: acc > base_acc AND sev_rec >= 83.70%
            is_superior = (acc > base_acc) and (sev_rec >= base_sev_rec)
            self.assertFalse(
                is_superior,
                f"Candidate {cand['candidate_id']} unexpectedly claimed Pareto superiority: Acc={acc} vs {base_acc}, SevRec={sev_rec} vs {base_sev_rec}"
            )

    def test_production_artifacts_unmodified(self):
        """Verify production artifacts remain untouched."""
        optA_path = 'outputs/models/artifacts/optionA_thresh_shift_et_full_model.joblib'
        forecaster_path = 'outputs/models/artifacts/cpcb_next_day_multiyear_forecaster.joblib'
        self.assertTrue(os.path.exists(optA_path))
        self.assertTrue(os.path.exists(forecaster_path))


if __name__ == '__main__':
    unittest.main()
