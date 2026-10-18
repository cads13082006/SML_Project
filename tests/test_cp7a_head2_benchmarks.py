"""Unit tests for Step 7A: Dual-Head Forecaster Candidate Benchmarking."""

import unittest
import os
import json
import pandas as pd


class TestStep7ADualHeadBenchmark(unittest.TestCase):
    """Test suite ensuring Step 7A candidate benchmarking protocol and results."""

    @classmethod
    def setUpClass(cls):
        cls.table_csv = 'outputs/tables/step7a_head2_candidates_validation_2020_2021.csv'
        cls.table_json = 'outputs/tables/step7a_head2_candidates_validation_2020_2021.json'
        cls.df = pd.read_csv(cls.table_csv)

    def test_benchmark_artifacts_exist(self):
        """Verify that Step 7A validation tables exist and are non-empty."""
        self.assertTrue(os.path.exists(self.table_csv), "CSV benchmark table missing")
        self.assertTrue(os.path.exists(self.table_json), "JSON benchmark table missing")
        self.assertGreater(len(self.df), 5, "Expected at least 6 candidates in benchmark")

    def test_candidates_include_persistence_and_regressors(self):
        """Verify baseline candidates C0, C1, and C2 are present."""
        candidates = self.df['candidate_id'].tolist()
        self.assertIn('C0', candidates, "Persistence baseline C0 missing")
        self.assertIn('C1', candidates, "Standard regressor C1 missing")
        self.assertIn('C2', candidates, "Advisory regressor C2 missing")

    def test_dualhead_champion_beats_persistence_on_balanced_acc(self):
        """Verify Champion C9 beats Persistence on Balanced Accuracy and Accuracy."""
        c0 = self.df[self.df['candidate_id'] == 'C0'].iloc[0]
        c9 = self.df[self.df['candidate_id'] == 'C9'].iloc[0]

        # Overall accuracy
        self.assertGreater(c9['accuracy'], c0['accuracy'], "C9 should beat C0 on overall accuracy")
        # Balanced accuracy
        self.assertGreater(c9['balanced_accuracy'], c0['balanced_accuracy'], "C9 should beat C0 on balanced accuracy")
        # Macro F1
        self.assertGreater(c9['macro_f1'], c0['macro_f1'], "C9 should beat C0 on Macro F1")
        # Severe recall
        self.assertGreater(c9['severe_recall'], c0['severe_recall'], "C9 should beat C0 on Severe recall")
        # Severe precision
        self.assertGreater(c9['severe_precision'], c0['severe_precision'], "C9 should beat C0 on Severe precision")

    def test_regressor_tail_collapse_documented(self):
        """Verify that C1 regressor exhibits the documented regression-to-mean tail collapse."""
        c1 = self.df[self.df['candidate_id'] == 'C1'].iloc[0]
        self.assertLess(c1['good_recall'], 15.0, "C1 good recall should be collapsed (<15%)")
        self.assertLess(c1['severe_recall'], 45.0, "C1 severe recall should be collapsed (<45%)")
        self.assertLess(c1['balanced_accuracy'], 52.0, "C1 balanced accuracy should be collapsed (<52%)")

    def test_2022_test_split_preserved_and_untouched(self):
        """Verify that 2022 data is strictly present in parquet and untouched."""
        parquet_path = 'data/processed/ground_observations_multiyear/delhi_cpcb_forecasting_pairs_2018_2023.parquet'
        pairs = pd.read_parquet(parquet_path)
        pairs['Date'] = pd.to_datetime(pairs['Date'])
        pairs['year'] = pairs['Date'].dt.year
        valid_2022 = pairs[(pairs['year'] == 2022) & (pairs['target_next_day_valid'] == True)]
        self.assertEqual(len(valid_2022), 11219, "2022 test set size must remain exactly 11,219 pairs")


if __name__ == '__main__':
    unittest.main()
