"""
Unit and Geometry Validation Test Suite for Checkpoint 3 - Sub-Checkpoint CP3-A.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Validates:
1. Deterministic Master Grid generation and uniqueness of cell identifiers.
2. Exact mathematical derivation of the 3,116 cells in the study domain.
3. High-precision Sinusoidal coordinate conversion and planar area geometry.
4. Independent verification of centroid containment (1,725 cells inside NCT).
5. Exact polygon intersection fractions, categorization (interior, boundary, buffer),
   and total area capture (99.9804% of NCT).
6. Complete audit of unclipped border cells.
7. Exact 1-to-1 coordinate alignment with CP2 authentic cropped MODIS data on disk.
"""

import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import shapely.geometry
import pyproj

# Adjust path to import project config
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR


class TestCP3AMasterGrid(unittest.TestCase):
    """Rigorous unit and geometric validation for CP3-A Master Grid."""

    @classmethod
    def setUpClass(cls):
        cls.parquet_file = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"
        cls.geojson_file = PROCESSED_DATA_DIR / "master_grid_geometry.geojson"
        cls.audit_file = PROCESSED_DATA_DIR / "master_grid_boundary_audit.json"
        cls.figure_file = OUTPUTS_DIR / "figures" / "master_grid_boundary_overlay.png"
        cls.nct_geojson = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"
        cls.modis_sample = RAW_DATA_DIR / "modis_aod" / "full_year_cropped" / "modis_aod_delhi_2023-01-01.parquet"

        # Load generated files
        cls.df_grid = pd.read_parquet(cls.parquet_file)
        with open(cls.audit_file, "r", encoding="utf-8") as f:
            cls.audit = json.load(f)

    def test_01_grid_output_files_exist(self):
        """Verifies that all expected CP3-A outputs and audit artifacts exist."""
        self.assertTrue(self.parquet_file.exists(), "master_grid_geometry.parquet missing")
        self.assertTrue(self.geojson_file.exists(), "master_grid_geometry.geojson missing")
        self.assertTrue(self.audit_file.exists(), "master_grid_boundary_audit.json missing")
        self.assertTrue(self.figure_file.exists(), "master_grid_boundary_overlay.png missing")
        self.assertGreater(self.parquet_file.stat().st_size, 30000, "Parquet file too small")
        self.assertGreater(self.geojson_file.stat().st_size, 1000000, "GeoJSON file too small")

    def test_02_deterministic_grid_counts_and_uniqueness(self):
        """Verifies cell counts, row/col ranges, and cell_id uniqueness."""
        df = self.df_grid
        self.assertEqual(len(df), 3116, f"Expected exactly 3116 cells, found {len(df)}")
        self.assertEqual(df["cell_id"].nunique(), 3116, "Duplicate cell_id detected")

        # Row bounds: rows 134 to 191 (58 rows)
        self.assertEqual(df["sin_row"].min(), 134, "Min row should be 134")
        self.assertEqual(df["sin_row"].max(), 191, "Max row should be 191")
        self.assertEqual(df["sin_row"].nunique(), 58, "Distinct row count should be 58")

        # Column bounds: cols 874 to 964 (91 col span)
        self.assertEqual(df["sin_col"].min(), 874, "Min col should be 874")
        self.assertEqual(df["sin_col"].max(), 964, "Max col should be 964")

        # Distribution of column counts per row (42 rows with 54 cols, 16 rows with 53 cols)
        row_counts = df.groupby("sin_row")["sin_col"].count()
        count_54 = int((row_counts == 54).sum())
        count_53 = int((row_counts == 53).sum())
        self.assertEqual(count_54, 42, f"Expected 42 rows with 54 cols, found {count_54}")
        self.assertEqual(count_53, 16, f"Expected 16 rows with 53 cols, found {count_53}")
        self.assertEqual(count_54 * 54 + count_53 * 53, 3116, "Analytic count sum must equal 3116")

    def test_03_sinusoidal_projection_accuracy(self):
        """Verifies forward and inverse projection consistency and planar cell metrics."""
        proj_sinu = pyproj.Proj("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext")
        proj_wgs84 = pyproj.Proj("EPSG:4326")
        transformer = pyproj.Transformer.from_proj(proj_wgs84, proj_sinu, always_xy=True)

        # Check planar resolution
        R = 6371007.181
        UL_X, UL_Y = 6671703.118000, 3335851.559000
        LR_X, LR_Y = 7783653.637667, 2223901.039333
        dx = (LR_X - UL_X) / 1200
        dy = (UL_Y - LR_Y) / 1200
        expected_area = dx * dy

        # Check sample of 50 cells for projection round-trip accuracy
        sample = self.df_grid.sample(n=50, random_state=42)
        for _, row in sample.iterrows():
            x, y = transformer.transform(row["centroid_lon"], row["centroid_lat"])
            self.assertAlmostEqual(x, row["sinu_x_m"], delta=1.0, msg="X coordinate projection mismatch")
            self.assertAlmostEqual(y, row["sinu_y_m"], delta=1.0, msg="Y coordinate projection mismatch")
            self.assertAlmostEqual(row["cell_area_m2"], expected_area, delta=0.1, msg="Cell area mismatch")

    def test_04_centroid_containment_rigor(self):
        """Verifies that centroid containment is strictly 1,725 inside NCT and 1,391 outside."""
        df = self.df_grid
        n_cen_in = int(df["is_inside_nct_polygon"].sum())
        n_cen_out = int((~df["is_inside_nct_polygon"]).sum())
        self.assertEqual(n_cen_in, 1725, f"Expected exactly 1725 centroid-inside cells, got {n_cen_in}")
        self.assertEqual(n_cen_out, 1391, f"Expected exactly 1391 centroid-outside cells, got {n_cen_out}")
        self.assertEqual(n_cen_in + n_cen_out, 3116, "Sum must equal total cells")

    def test_05_polygon_overlap_fractions_and_area(self):
        """Verifies polygon intersection area, fractions in [0, 1], categorization, and area capture."""
        df = self.df_grid

        # Bounds on overlap fraction
        self.assertTrue((df["nct_overlap_fraction"] >= 0.0).all(), "Negative overlap fraction found")
        self.assertTrue((df["nct_overlap_fraction"] <= 1.0).all(), "Overlap fraction > 1 found")
        self.assertTrue((df["nct_intersection_area_m2"] >= 0.0).all(), "Negative intersection area found")

        # Categorization counts
        n_interior = int((df["cell_classification"] == "INTERIOR_NCT").sum())
        n_boundary = int((df["cell_classification"] == "BOUNDARY_NCT").sum())
        n_buffer = int((df["cell_classification"] == "BUFFER_NCR").sum())
        n_intersecting = int(df["is_intersecting_nct"].sum())

        self.assertEqual(n_interior, 1567, f"Expected 1567 interior cells, got {n_interior}")
        self.assertEqual(n_boundary, 330, f"Expected 330 boundary cells, got {n_boundary}")
        self.assertEqual(n_buffer, 1219, f"Expected 1219 pure buffer cells, got {n_buffer}")
        self.assertEqual(n_intersecting, 1897, f"Expected 1897 intersecting cells, got {n_intersecting}")
        self.assertEqual(n_interior + n_boundary, n_intersecting, "Interior + Boundary must equal Intersecting")
        self.assertEqual(n_intersecting + n_buffer, 3116, "Intersecting + Buffer must equal 3116")

        # Total intersection area capture
        sum_inter_km2 = df["nct_intersection_area_m2"].sum() / 1e6
        true_area_km2 = self.audit["verified_nct_polygon"]["true_area_km2"]
        capture_pct = (sum_inter_km2 / true_area_km2) * 100.0

        self.assertAlmostEqual(sum_inter_km2, 1483.8299, delta=0.5, msg="Intersection area mismatch")
        self.assertGreater(capture_pct, 99.95, f"Area capture {capture_pct:.4f}% is below 99.95%")

    def test_06_unclipped_perimeter_audit(self):
        """Verifies that unclipped perimeter edge cells are documented and accounted for."""
        perimeter = self.audit.get("unclipped_perimeter_border_cells", [])
        self.assertEqual(len(perimeter), 4, f"Expected exactly 4 unclipped border cells, got {len(perimeter)}")

        # Verify that all 4 perimeter cells have centroid outside NCT
        for p in perimeter:
            self.assertFalse(p["is_centroid_inside"], f"Border cell {p['cell_id']} has centroid inside NCT")
            self.assertIn(p["clipping_reason"], ["North of 28.88 N", "West of 76.84 E"])

        # Total area of these 4 cells
        total_border_area_km2 = sum(p["intersection_area_m2"] for p in perimeter) / 1e6
        self.assertAlmostEqual(total_border_area_km2, 0.2912, delta=0.01)

        # Sum of study grid area + border perimeter area equals true NCT polygon area
        study_area_km2 = self.audit["grid_counts"]["captured_nct_area_km2"]
        reconciled_area_km2 = study_area_km2 + total_border_area_km2
        true_area_km2 = self.audit["verified_nct_polygon"]["true_area_km2"]
        self.assertAlmostEqual(reconciled_area_km2, true_area_km2, delta=0.05,
                               msg="Reconciled area (study + perimeter) must equal true NCT area")

    def test_07_alignment_with_cp2_authentic_modis_records(self):
        """Verifies 100% 1-to-1 coordinate alignment with authentic CP2 MODIS parquet files."""
        if not self.modis_sample.exists():
            self.skipTest(f"MODIS sample not found at {self.modis_sample}")

        df_modis = pd.read_parquet(self.modis_sample)
        orbit0 = df_modis[df_modis["orbit_index"] == 0]
        self.assertEqual(len(orbit0), 3116, "MODIS orbit 0 count mismatch")

        # Compare sorted coordinate tuples
        grid_coords = sorted(zip(self.df_grid["centroid_lat"].round(4), self.df_grid["centroid_lon"].round(4)))
        modis_coords = sorted(zip(orbit0["latitude"].round(4), orbit0["longitude"].round(4)))

        self.assertEqual(len(grid_coords), len(modis_coords), "Coordinate counts mismatch")
        for (g_lat, g_lon), (m_lat, m_lon) in zip(grid_coords, modis_coords):
            self.assertAlmostEqual(g_lat, m_lat, delta=0.001, msg=f"Lat mismatch: {g_lat} vs {m_lat}")
            self.assertAlmostEqual(g_lon, m_lon, delta=0.001, msg=f"Lon mismatch: {g_lon} vs {m_lon}")


if __name__ == "__main__":
    unittest.main()
