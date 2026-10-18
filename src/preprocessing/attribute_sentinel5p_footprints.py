"""
Full-Year Sentinel-5P Footprint Spatial Attribution Pipeline.
Milestone: Checkpoint 3-B.1 (CP3-B.1)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Performs rigorous polygon area-weighted spatial attribution of authentic
Sentinel-5P TROPOMI NO2 observations across the full year 2023 onto the
accepted 3,116-cell Master Grid.

Outputs:
1. data/processed/satellite_attribution/sentinel5p_footprints/sentinel5p_grid_intersections.parquet
   - Granular footprint-grid intersection records with exact intersection areas.
2. data/processed/satellite_attribution/sentinel5p_footprints/sentinel5p_grid_daily.parquet
   - Full-year daily panel on the 3,116-cell master grid (exactly 1,137,340 rows).
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import shapely.geometry
import shapely.ops
import pyproj

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("CP3B1_FootprintAttribution")

FOOTPRINTS_DIR = PROCESSED_DATA_DIR / "satellite_attribution" / "sentinel5p_footprints"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"
RECOVERED_CORNERS_PARQUET = FOOTPRINTS_DIR / "recovered_pixel_corners.parquet"

# Sinusoidal Projection Constants for MODIS Tile h24v06
R_SPHERE = 6371007.181000
UL_X = 6671703.118000
UL_Y = 3335851.559000
LR_X = 7783653.637667
LR_Y = 2223901.039333
DX = (LR_X - UL_X) / 1200.0  # 926.6254330558 m
DY = (UL_Y - LR_Y) / 1200.0  # 926.6254330558 m
CELL_AREA_M2 = DX * DY        # 858,634.69 m^2


def setup_projections():
    proj_sinu = pyproj.Proj("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext")
    proj_wgs84 = pyproj.Proj("EPSG:4326")
    transformer_to_sinu = pyproj.Transformer.from_proj(proj_wgs84, proj_sinu, always_xy=True)
    return transformer_to_sinu


def build_grid_cell_boxes(df_grid: pd.DataFrame):
    """Constructs Sinusoidal polygon bounding boxes for all 3,116 master grid cells."""
    cell_boxes = {}
    for _, row in df_grid.iterrows():
        r, c = int(row["sin_row"]), int(row["sin_col"])
        cid = row["cell_id"]
        left_x = UL_X + c * DX
        right_x = UL_X + (c + 1) * DX
        top_y = UL_Y - r * DY
        bot_y = UL_Y - (r + 1) * DY
        cell_boxes[cid] = shapely.geometry.box(left_x, bot_y, right_x, top_y)
    return cell_boxes


def attribute_full_year_sentinel5p():
    """Main execution function for full-year footprint attribution."""
    logger.info("Starting Full-Year Sentinel-5P Footprint Spatial Attribution...")
    
    if not RECOVERED_CORNERS_PARQUET.exists():
        raise RuntimeError(f"Recovered corners file missing: {RECOVERED_CORNERS_PARQUET}")
    
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    logger.info(f"Loaded Master Grid: {len(df_grid)} cells")
    
    df_corners = pd.read_parquet(RECOVERED_CORNERS_PARQUET)
    logger.info(f"Loaded Recovered Corners: {len(df_corners):,} observations")
    
    transformer_to_sinu = setup_projections()
    cell_boxes = build_grid_cell_boxes(df_grid)
    grid_cell_ids = df_grid["cell_id"].tolist()
    
    # Pre-generate 365 calendar dates of 2023
    dates_2023 = pd.date_range("2023-01-01", "2023-12-31").strftime("%Y-%m-%d").tolist()
    
    # Group observations by date
    grouped_by_date = dict(tuple(df_corners.groupby("date")))
    
    all_intersections = []
    daily_grid_records = []
    
    t_start = time.time()
    
    for day_idx, date_str in enumerate(dates_2023, 1):
        doy = int(pd.Timestamp(date_str).dayofyear)
        
        if date_str not in grouped_by_date:
            # Orbital gap / no satellite swath on this date (e.g. April 20, Nov 24)
            for cid in grid_cell_ids:
                daily_grid_records.append({
                    "cell_id": cid,
                    "date": date_str,
                    "day_of_year": np.int16(doy),
                    "orbit_number": np.int32(0),
                    "s5p_area_weighted_no2_mol_m2": np.float32(np.nan),
                    "s5p_valid_coverage_fraction": np.float32(0.0),
                    "s5p_contributing_footprints_count": np.uint8(0),
                    "s5p_mean_qa": np.float32(np.nan),
                    "is_observed_s5p": False,
                    "s5p_raw_coverage_fraction": np.float32(0.0),
                    "s5p_total_footprints_count": np.uint8(0),
                    "is_swath_pass": False,
                    "provenance": "AUTHENTIC_S5P_RECOVERED_FOOTPRINTS"
                })
            continue
        
        df_day = grouped_by_date[date_str]
        orbits_present = sorted(list(df_day["orbit_number"].unique()))
        primary_orbit = int(orbits_present[0]) if orbits_present else 0
        
        # Build footprint geometries in Sinusoidal coordinates
        raw_footprints = []
        valid_qa_footprints = []
        
        for _, row in df_day.iterrows():
            c_lons = [row["lon_corner_0"], row["lon_corner_1"], row["lon_corner_2"], row["lon_corner_3"]]
            c_lats = [row["lat_corner_0"], row["lat_corner_1"], row["lat_corner_2"], row["lat_corner_3"]]
            poly_wgs = shapely.geometry.Polygon(zip(c_lons, c_lats))
            
            if not poly_wgs.is_valid:
                poly_wgs = poly_wgs.buffer(0)
            
            if not poly_wgs.is_valid or poly_wgs.is_empty:
                continue
            
            poly_sinu = shapely.transform(
                poly_wgs,
                lambda coords: np.column_stack(transformer_to_sinu.transform(coords[:, 0], coords[:, 1]))
            )
            fp_area_m2 = float(poly_sinu.area)
            
            val_no2 = float(row["tropospheric_no2_mol_m2"])
            qa = float(row["qa_value"])
            
            fp_item = {
                "granule_id": row["granule_id"],
                "orbit_number": int(row["orbit_number"]),
                "scanline": int(row["scanline"]),
                "ground_pixel": int(row["ground_pixel"]),
                "poly": poly_sinu,
                "area_m2": fp_area_m2,
                "no2": val_no2,
                "qa": qa,
                "qa_passed_075": bool(row["qa_passed_075"])
            }
            raw_footprints.append(fp_item)
            
            if row["qa_passed_075"] and not np.isnan(val_no2) and val_no2 > -1e-2:
                valid_qa_footprints.append(fp_item)
        
        # Build spatial indices
        tree_raw = shapely.STRtree([f["poly"] for f in raw_footprints]) if raw_footprints else None
        tree_valid = shapely.STRtree([f["poly"] for f in valid_qa_footprints]) if valid_qa_footprints else None
        
        for cid in grid_cell_ids:
            cbox = cell_boxes[cid]
            
            # 1. Total swath coverage (raw footprints regardless of QA)
            raw_inter_polys = []
            total_raw_count = 0
            if tree_raw is not None:
                raw_cand_indices = tree_raw.query(cbox, predicate="intersects")
                for r_idx in raw_cand_indices:
                    rfp = raw_footprints[r_idx]
                    inter = cbox.intersection(rfp["poly"])
                    if inter.area > 0:
                        raw_inter_polys.append(inter)
                        total_raw_count += 1
            
            if raw_inter_polys:
                raw_union = shapely.ops.unary_union(raw_inter_polys)
                raw_cov_frac = min(1.0, float(raw_union.area / CELL_AREA_M2))
                is_swath = True
            else:
                raw_cov_frac = 0.0
                is_swath = False
            
            # 2. QA >= 0.75 valid attribution
            if tree_valid is None:
                daily_grid_records.append({
                    "cell_id": cid,
                    "date": date_str,
                    "day_of_year": np.int16(doy),
                    "orbit_number": np.int32(primary_orbit),
                    "s5p_area_weighted_no2_mol_m2": np.float32(np.nan),
                    "s5p_valid_coverage_fraction": np.float32(0.0),
                    "s5p_contributing_footprints_count": np.uint8(0),
                    "s5p_mean_qa": np.float32(np.nan),
                    "is_observed_s5p": False,
                    "s5p_raw_coverage_fraction": np.float32(round(raw_cov_frac, 4)),
                    "s5p_total_footprints_count": np.uint8(total_raw_count),
                    "is_swath_pass": is_swath,
                    "provenance": "AUTHENTIC_S5P_RECOVERED_FOOTPRINTS"
                })
                continue
            
            cand_indices = tree_valid.query(cbox, predicate="intersects")
            inter_areas = []
            inter_no2 = []
            inter_qa = []
            inter_polys = []
            
            for v_idx in cand_indices:
                vfp = valid_qa_footprints[v_idx]
                inter = cbox.intersection(vfp["poly"])
                a_inter = float(inter.area)
                if a_inter > 0:
                    inter_areas.append(a_inter)
                    inter_no2.append(vfp["no2"])
                    inter_qa.append(vfp["qa"])
                    inter_polys.append(inter)
                    
                    # Record granular intersection record
                    all_intersections.append({
                        "cell_id": cid,
                        "date": date_str,
                        "orbit_number": np.int32(vfp["orbit_number"]),
                        "granule_id": vfp["granule_id"],
                        "scanline": np.int16(vfp["scanline"]),
                        "ground_pixel": np.int16(vfp["ground_pixel"]),
                        "footprint_area_m2": np.float64(vfp["area_m2"]),
                        "intersection_area_m2": np.float64(a_inter),
                        "cell_coverage_fraction": np.float32(round(a_inter / CELL_AREA_M2, 6)),
                        "footprint_overlap_fraction": np.float32(round(a_inter / vfp["area_m2"], 6)),
                        "tropospheric_no2_mol_m2": np.float32(vfp["no2"]),
                        "qa_value": np.float32(vfp["qa"])
                    })
            
            if inter_areas:
                sum_a = sum(inter_areas)
                area_weighted_no2 = sum(a * v for a, v in zip(inter_areas, inter_no2)) / sum_a
                mean_qa = sum(inter_qa) / len(inter_qa)
                valid_union = shapely.ops.unary_union(inter_polys)
                valid_cov_frac = min(1.0, float(valid_union.area / CELL_AREA_M2))
                
                daily_grid_records.append({
                    "cell_id": cid,
                    "date": date_str,
                    "day_of_year": np.int16(doy),
                    "orbit_number": np.int32(primary_orbit),
                    "s5p_area_weighted_no2_mol_m2": np.float32(area_weighted_no2),
                    "s5p_valid_coverage_fraction": np.float32(round(valid_cov_frac, 4)),
                    "s5p_contributing_footprints_count": np.uint8(len(inter_areas)),
                    "s5p_mean_qa": np.float32(round(mean_qa, 4)),
                    "is_observed_s5p": True,
                    "s5p_raw_coverage_fraction": np.float32(round(raw_cov_frac, 4)),
                    "s5p_total_footprints_count": np.uint8(total_raw_count),
                    "is_swath_pass": is_swath,
                    "provenance": "AUTHENTIC_S5P_RECOVERED_FOOTPRINTS"
                })
            else:
                daily_grid_records.append({
                    "cell_id": cid,
                    "date": date_str,
                    "day_of_year": np.int16(doy),
                    "orbit_number": np.int32(primary_orbit),
                    "s5p_area_weighted_no2_mol_m2": np.float32(np.nan),
                    "s5p_valid_coverage_fraction": np.float32(0.0),
                    "s5p_contributing_footprints_count": np.uint8(0),
                    "s5p_mean_qa": np.float32(np.nan),
                    "is_observed_s5p": False,
                    "s5p_raw_coverage_fraction": np.float32(round(raw_cov_frac, 4)),
                    "s5p_total_footprints_count": np.uint8(total_raw_count),
                    "is_swath_pass": is_swath,
                    "provenance": "AUTHENTIC_S5P_RECOVERED_FOOTPRINTS"
                })
        
        if day_idx % 30 == 0 or day_idx == len(dates_2023):
            elapsed = time.time() - t_start
            logger.info(f"Processed Day {day_idx}/365 ({date_str}) - {elapsed:.1f}s elapsed")
    
    # Assemble and save daily panel
    logger.info("Assembling and saving sentinel5p_grid_daily.parquet...")
    df_s5p_daily = pd.DataFrame(daily_grid_records)
    if len(df_s5p_daily) != 1137340:
        raise RuntimeError(f"Expected 1,137,340 daily rows, got {len(df_s5p_daily)}")
    
    out_daily_parquet = FOOTPRINTS_DIR / "sentinel5p_grid_daily.parquet"
    df_s5p_daily.to_parquet(out_daily_parquet, index=False, engine="pyarrow", compression="snappy")
    daily_sz_mb = out_daily_parquet.stat().st_size / (1024.0 * 1024.0)
    logger.info(f"Saved: {out_daily_parquet} ({daily_sz_mb:.2f} MB, {len(df_s5p_daily):,} rows)")
    
    # Assemble and save intersections parquet
    logger.info("Assembling and saving sentinel5p_grid_intersections.parquet...")
    df_inter = pd.DataFrame(all_intersections)
    out_inter_parquet = FOOTPRINTS_DIR / "sentinel5p_grid_intersections.parquet"
    df_inter.to_parquet(out_inter_parquet, index=False, engine="pyarrow", compression="snappy")
    inter_sz_mb = out_inter_parquet.stat().st_size / (1024.0 * 1024.0)
    logger.info(f"Saved: {out_inter_parquet} ({inter_sz_mb:.2f} MB, {len(df_inter):,} rows)")
    
    total_elapsed = time.time() - t_start
    logger.info("=== Full-Year Footprint Spatial Attribution Complete ===")
    logger.info(f"  Total Days Processed: 365")
    logger.info(f"  Total Grid Cells: {len(grid_cell_ids)}")
    logger.info(f"  Total Daily Grid Rows: {len(df_s5p_daily):,}")
    logger.info(f"  Total Intersections Recorded: {len(df_inter):,}")
    logger.info(f"  Elapsed Time: {total_elapsed:.1f}s")
    
    return df_s5p_daily, df_inter


if __name__ == "__main__":
    attribute_full_year_sentinel5p()
