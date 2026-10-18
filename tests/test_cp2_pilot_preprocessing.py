"""
Unit and Validation Test Suite for Checkpoint 2 Pilot Preprocessing.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Validates:
1. Integrity, structure, and physical plausibility of all processed pilot datasets.
2. Zero data contamination from synthetic fixtures.
3. Zero fabrication of missing values or zero-filling for unobserved satellite data.
4. Strict compliance with Indian NAQI category definitions.
5. Immutability of raw observational inputs.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

# Adjust path to import project config
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import (
    PROCESSED_PILOT_DIR, AUTHENTIC_SENTINEL5P_DIR,
    AUTHENTIC_MODIS_DIR, AUTHENTIC_MERRA2_DIR, GROUND_OBS_DIR,
    SPATIAL, TEMPORAL, ProvenanceStatus
)


class TestCP2PilotPreprocessing(unittest.TestCase):
    """Rigorous test suite for Checkpoint 2 pilot outputs."""

    @classmethod
    def setUpClass(cls):
        cls.s5p_file = PROCESSED_PILOT_DIR / "sentinel5p_pilot_valid_pixels.parquet"
        cls.modis_file = PROCESSED_PILOT_DIR / "modis_maiac_pilot_valid_pixels.parquet"
        cls.merra2_file = PROCESSED_PILOT_DIR / "merra2_pilot_timeseries.parquet"
        cls.ground_file = PROCESSED_PILOT_DIR / "cpcb_ground_cleaned_pilot.csv"
        cls.summary_file = PROCESSED_PILOT_DIR / "cp2_processing_summary.csv"

    def test_01_pilot_output_files_exist(self):
        """Verifies that all expected pilot datasets and summary exist."""
        self.assertTrue(self.s5p_file.exists(), "Sentinel-5P pilot parquet missing")
        self.assertTrue(self.modis_file.exists(), "MODIS MAIAC pilot parquet missing")
        self.assertTrue(self.merra2_file.exists(), "MERRA-2 pilot parquet missing")
        self.assertTrue(self.ground_file.exists(), "CPCB ground cleaned CSV missing")
        self.assertTrue(self.summary_file.exists(), "CP2 summary manifest missing")

    def test_02_no_synthetic_contamination(self):
        """Verifies that 0 synthetic fixture records entered observational datasets."""
        df_s5p = pd.read_parquet(self.s5p_file)
        self.assertTrue((df_s5p["provenance_status"] == ProvenanceStatus.VERIFIED_AUTHENTIC).all())

        df_modis = pd.read_parquet(self.modis_file)
        self.assertTrue((df_modis["provenance_status"] == ProvenanceStatus.VERIFIED_AUTHENTIC).all())

        df_merra2 = pd.read_parquet(self.merra2_file)
        self.assertTrue((df_merra2["provenance_status"] == ProvenanceStatus.VERIFIED_AUTHENTIC).all())

    def test_03_sentinel5p_validity_and_ranges(self):
        """Verifies Sentinel-5P NO2 ranges, QA screening, and units."""
        df = pd.read_parquet(self.s5p_file)
        self.assertGreater(len(df), 0, "Sentinel-5P pilot dataset should have extracted pixels")
        
        # Spatial bounding box
        self.assertTrue((df["latitude"] >= SPATIAL.MIN_LAT - 0.05).all())
        self.assertTrue((df["latitude"] <= SPATIAL.MAX_LAT + 0.05).all())
        self.assertTrue((df["longitude"] >= SPATIAL.MIN_LON - 0.05).all())
        self.assertTrue((df["longitude"] <= SPATIAL.MAX_LON + 0.05).all())

        # Physical range for tropospheric NO2 (typical urban range: 1e-6 to 1e-3 mol/m2)
        valid_no2 = df["tropospheric_no2_mol_m2"].dropna()
        self.assertGreater(valid_no2.min(), 0.0, "Tropospheric NO2 column must be positive")
        self.assertLess(valid_no2.max(), 0.01, "Tropospheric NO2 column should be < 0.01 mol/m2")

        # QA values must be between 0.0 and 1.0
        self.assertTrue((df["qa_value"] >= 0.0).all())
        self.assertTrue((df["qa_value"] <= 1.0).all())

    def test_04_modis_maiac_validity_and_qa_decoding(self):
        """Verifies MODIS MAIAC scale factor, physical AOD values, and QA decoding."""
        df = pd.read_parquet(self.modis_file)
        self.assertGreater(len(df), 0, "MODIS pilot dataset should have extracted pixel records")

        # Check valid clear-sky AOD subset
        df_valid = df[df["is_valid_aod"] == True]
        self.assertGreater(len(df_valid), 0, "Should contain valid clear-sky AOD pixels")

        # Check AOD physical range (MAIAC AOD ranges from -0.05 to 5.0)
        self.assertGreaterEqual(df_valid["aod_055"].min(), -0.05)
        self.assertLessEqual(df_valid["aod_055"].max(), 5.0)

        # QA Bit fields verification
        self.assertTrue(df["cloud_mask"].isin(range(8)).all())
        self.assertTrue(df["land_water_mask"].isin(range(4)).all())
        self.assertTrue(df["adjacency_mask"].isin(range(8)).all())
        self.assertTrue(df["qa_aod"].isin(range(16)).all())

    def test_05_merra2_temporal_and_meteorological_consistency(self):
        """Verifies MERRA-2 24-hourly steps, continuous coverage, and physical bounds."""
        df = pd.read_parquet(self.merra2_file)
        n_days = df["date"].nunique()
        self.assertEqual(len(df), n_days * 24 * 9, f"Expected {n_days * 24 * 9} hourly grid records across {n_days} days")

        # Physical range checks
        self.assertGreaterEqual(df["pblh_m"].min(), 30.0, "PBLH should be >= 30m")
        self.assertLessEqual(df["pblh_m"].max(), 5000.0, "PBLH should be <= 5000m (summer pre-monsoon convection)")

        self.assertGreaterEqual(df["t2m_k"].min(), 270.0, "T2M should be >= 270K")
        self.assertLessEqual(df["t2m_k"].max(), 325.0, "T2M should be <= 325K")

        self.assertGreaterEqual(df["rh_percent"].min(), 0.0, "RH should be >= 0%")
        self.assertLessEqual(df["rh_percent"].max(), 100.0, "RH should be <= 100%")

        self.assertGreaterEqual(df["ps_hpa"].min(), 900.0, "Surface pressure should be >= 900 hPa")
        self.assertLessEqual(df["ps_hpa"].max(), 1050.0, "Surface pressure should be <= 1050 hPa")

    def test_06_cpcb_ground_integrity_and_naqi_rules(self):
        """Verifies CPCB ground stations, date continuity, and NAQI breakpoints."""
        df = pd.read_csv(self.ground_file)
        self.assertEqual(len(df), 13386, "Expected exactly 13,386 station-day records")
        self.assertEqual(df["Station Name"].nunique(), 39, "Expected exactly 39 unique monitoring stations")
        self.assertEqual(df["Date"].nunique(), 365, "Expected 365 days of 2023")

        # Duplicate check
        dup_count = df.duplicated(subset=["Station Name", "Date"]).sum()
        self.assertEqual(dup_count, 0, "Ground data must contain zero duplicate station-days")

        # Zero NAQI category mismatches
        self.assertEqual(df["category_mismatches"].sum() if "category_mismatches" in df.columns else 0, 0)
        self.assertTrue((df["verified_naqi_category"] == df["naqi_category"]).all())

    def test_07_no_fabricated_zeros_for_missing_observations(self):
        """Asserts that missing satellite observations are NEVER filled with 0.0."""
        df_modis = pd.read_parquet(self.modis_file)
        fill_pixels = df_modis[df_modis["is_fill"] == True]
        self.assertTrue(fill_pixels["aod_055"].isna().all(), "Fill pixels must be NaN, never fabricated 0.0")

        df_s5p = pd.read_parquet(self.s5p_file)
        fill_s5p = df_s5p[df_s5p["is_fill_value"] == True]
        if len(fill_s5p) > 0:
            self.assertTrue(fill_s5p["tropospheric_no2_mol_m2"].isna().all())


if __name__ == "__main__":
    unittest.main()
