"""
Automated Test Suite for Checkpoint 3-B.1 (CP3-B.1).
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Verifies:
1. Git baseline and protected file integrity
2. Complete 1-to-1 corner reconciliation across all 430 granules (32,138 observations)
3. Footprint geometry finiteness and centroid-center agreement
4. Explicit accounting of missing orbital dates
5. Master Grid daily panel shape (1,137,340 rows) and NaN semantics
6. Footprint-grid intersection area bounds and coverage fractions in [0, 1]
7. Storage limits and artifact completeness
"""

import os
import sys
import json
import hashlib
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR

FOOTPRINTS_DIR = PROCESSED_DATA_DIR / "satellite_attribution" / "sentinel5p_footprints"
SAFETY_MANIFEST = FOOTPRINTS_DIR / "cp3b1_safety_manifest.json"
CORNERS_PARQUET = FOOTPRINTS_DIR / "recovered_pixel_corners.parquet"
DAILY_PARQUET = FOOTPRINTS_DIR / "sentinel5p_grid_daily.parquet"
INTER_PARQUET = FOOTPRINTS_DIR / "sentinel5p_grid_intersections.parquet"
RECON_CSV = FOOTPRINTS_DIR / "sentinel5p_granule_reconciliation.csv"
MISSING_CSV = FOOTPRINTS_DIR / "sentinel5p_missing_coverage.csv"
VALIDATION_JSON = FOOTPRINTS_DIR / "sentinel5p_footprint_validation.json"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


class TestCP3B1FootprintRecovery(unittest.TestCase):

    def test_01_protected_files_integrity(self):
        """Verifies that all protected CP1, CP2, and CP3-A baseline files remain bitwise identical."""
        self.assertTrue(SAFETY_MANIFEST.exists(), "Safety manifest must exist")
        with open(SAFETY_MANIFEST, "r") as f:
            manifest = json.load(f)
        
        for rel_path, info in manifest.get("protected_files_baseline", {}).items():
            full_p = BASE_DIR / rel_path
            self.assertTrue(full_p.exists(), f"Protected file missing: {rel_path}")
            curr_sha = compute_sha256(full_p)
            self.assertEqual(
                curr_sha, info["sha256"],
                f"Protected file altered: {rel_path}! Expected {info['sha256']} got {curr_sha}"
            )

    def test_02_corner_reconciliation_exactness(self):
        """Verifies exact 1-to-1 reconciliation across all 430 granules and 32,138 observations."""
        self.assertTrue(RECON_CSV.exists(), "Reconciliation CSV missing")
        df_recon = pd.read_csv(RECON_CSV)
        self.assertEqual(len(df_recon), 430, "Reconciliation must cover exactly 430 granules")
        
        self.assertEqual(df_recon["cp2_pixels"].sum(), 32138, "Total CP2 observations must equal 32,138")
        self.assertEqual(df_recon["recovered_pixels"].sum(), 32138, "Total recovered observations must equal 32,138")
        self.assertEqual(df_recon["matched_pixels"].sum(), 32138, "Total matched observations must equal 32,138")
        self.assertEqual(df_recon["unmatched_pixels"].sum(), 0, "Unmatched observations must be exactly 0")
        self.assertEqual(df_recon["duplicate_pixels"].sum(), 0, "Duplicate observations must be exactly 0")

    def test_03_corners_dataset_and_geometry(self):
        """Verifies that recovered corners are finite, unique, and centroids match center within 0.001 deg."""
        self.assertTrue(CORNERS_PARQUET.exists(), "Recovered corners parquet missing")
        df = pd.read_parquet(CORNERS_PARQUET)
        self.assertEqual(len(df), 32138, "Corners dataset must contain exactly 32,138 rows")
        
        # Finite checks
        lat_cols = ["lat_corner_0", "lat_corner_1", "lat_corner_2", "lat_corner_3"]
        lon_cols = ["lon_corner_0", "lon_corner_1", "lon_corner_2", "lon_corner_3"]
        self.assertTrue(np.isfinite(df[lat_cols].values).all(), "All latitude corners must be finite")
        self.assertTrue(np.isfinite(df[lon_cols].values).all(), "All longitude corners must be finite")
        
        # Center coordinate agreement
        max_diff = max(df["center_lat_diff"].max(), df["center_lon_diff"].max())
        self.assertLess(max_diff, 0.001, f"Max centroid-center difference {max_diff} must be < 0.001 deg")
        
        # Key uniqueness
        keys = df["granule_id"] + "_" + df["scanline"].astype(str) + "_" + df["ground_pixel"].astype(str)
        self.assertEqual(keys.nunique(), 32138, "All 32,138 observation keys must be unique")

    def test_04_missing_coverage_accounting(self):
        """Verifies that missing orbital swath dates (e.g. April 20, Nov 24) are explicitly accounted for."""
        self.assertTrue(MISSING_CSV.exists(), "Missing coverage CSV missing")
        df_missing = pd.read_csv(MISSING_CSV)
        missing_dates = set(df_missing["date"])
        self.assertIn("2023-04-20", missing_dates, "April 20 orbital gap must be documented")
        self.assertIn("2023-11-24", missing_dates, "November 24 orbital gap must be documented")

    def test_05_daily_panel_shape_and_semantics(self):
        """Verifies daily panel dimensions (1,137,340 rows), bounded coverage fraction, and NaN semantics."""
        self.assertTrue(DAILY_PARQUET.exists(), "Daily grid parquet missing")
        df_daily = pd.read_parquet(DAILY_PARQUET)
        self.assertEqual(len(df_daily), 1137340, "Daily panel must have exactly 1,137,340 rows (3,116 * 365)")
        self.assertEqual(df_daily["date"].nunique(), 365, "Must cover all 365 calendar days of 2023")
        self.assertEqual(df_daily["cell_id"].nunique(), 3116, "Must cover all 3,116 master grid cells")
        
        # Coverage fraction bounds [0, 1]
        self.assertTrue(
            ((df_daily["s5p_valid_coverage_fraction"] >= 0.0) & (df_daily["s5p_valid_coverage_fraction"] <= 1.0)).all(),
            "Valid coverage fraction must be strictly within [0.0, 1.0]"
        )
        
        # NaN preservation for unobserved cells
        unobserved = df_daily[~df_daily["is_observed_s5p"]]
        self.assertTrue(
            unobserved["s5p_area_weighted_no2_mol_m2"].isna().all(),
            "Unobserved cells must have NaN NO2 column, never zero"
        )
        self.assertTrue(
            (unobserved["s5p_valid_coverage_fraction"] == 0.0).all(),
            "Unobserved cells must have 0.0 valid coverage fraction"
        )

    def test_06_grid_intersections_properties(self):
        """Verifies intersection properties: area <= footprint, area <= cell, valid cell IDs."""
        self.assertTrue(INTER_PARQUET.exists(), "Intersections parquet missing")
        df_inter = pd.read_parquet(INTER_PARQUET)
        self.assertGreater(len(df_inter), 0, "Intersections table must not be empty")
        
        # Intersection area bounds
        self.assertTrue(
            (df_inter["intersection_area_m2"] >= 0.0).all(),
            "Intersection area must be non-negative"
        )
        self.assertTrue(
            (df_inter["intersection_area_m2"] <= df_inter["footprint_area_m2"] + 1.0).all(),
            "Intersection area cannot exceed footprint area"
        )
        self.assertTrue(
            (df_inter["intersection_area_m2"] <= 858634.69 + 1.0).all(),
            "Intersection area cannot exceed 1km master grid cell area"
        )
        
        # Cell IDs must belong to master grid
        df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
        master_cids = set(df_grid["cell_id"])
        self.assertTrue(
            set(df_inter["cell_id"]).issubset(master_cids),
            "All intersection cell IDs must belong to the approved 3,116 Master Grid"
        )

    def test_07_validation_manifest_pass(self):
        """Verifies that the independent validation JSON reports overall PASS."""
        self.assertTrue(VALIDATION_JSON.exists(), "Validation JSON missing")
        with open(VALIDATION_JSON, "r") as f:
            val_data = json.load(f)
        self.assertEqual(val_data.get("overall_validation_verdict"), "PASS", "Independent validation must report PASS")

    def test_08_missingness_exhaustive_taxonomy(self):
        """Verifies exact 4-tier mutually exclusive and collectively exhaustive missingness sum of 1,137,340."""
        self.assertTrue(DAILY_PARQUET.exists(), "Daily parquet missing")
        df_daily = pd.read_parquet(DAILY_PARQUET)
        
        gap_dates = ["2023-04-20", "2023-11-24"]
        m_clear = (df_daily["is_observed_s5p"] == True) & (df_daily["is_swath_pass"] == True)
        m_cloud = (df_daily["is_observed_s5p"] == False) & (df_daily["is_swath_pass"] == True)
        m_domain_gap = (df_daily["is_swath_pass"] == False) & (df_daily["date"].isin(gap_dates))
        m_edge_miss = (df_daily["is_swath_pass"] == False) & (~df_daily["date"].isin(gap_dates))
        
        n_clear = int(m_clear.sum())
        n_cloud = int(m_cloud.sum())
        n_domain_gap = int(m_domain_gap.sum())
        n_edge_miss = int(m_edge_miss.sum())
        
        self.assertEqual(n_clear, 794279, "Clear-sky observed cell-days must equal 794,279")
        self.assertEqual(n_cloud, 301903, "Cloud-screened cell-days must equal 301,903")
        self.assertEqual(n_domain_gap, 6232, "Domain-wide orbital gap cell-days must equal 6,232 (2 dates * 3,116)")
        self.assertEqual(n_edge_miss, 34926, "Partial swath boundary edge miss cell-days must equal 34,926")
        
        # Exact sum
        total_sum = n_clear + n_cloud + n_domain_gap + n_edge_miss
        self.assertEqual(total_sum, 1137340, "Sum of all 4 taxonomy tiers must exactly equal 1,137,340")
        
        # Pairwise mutual exclusivity
        overlaps = (
            int((m_clear & m_cloud).sum()) +
            int((m_clear & m_domain_gap).sum()) +
            int((m_clear & m_edge_miss).sum()) +
            int((m_cloud & m_domain_gap).sum()) +
            int((m_cloud & m_edge_miss).sum()) +
            int((m_domain_gap & m_edge_miss).sum())
        )
        self.assertEqual(overlaps, 0, "All 4 missingness categories must be strictly mutually exclusive")


if __name__ == "__main__":
    unittest.main()
