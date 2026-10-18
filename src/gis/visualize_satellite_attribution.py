"""
Visualization script for CP3-B: Satellite Spatial Attribution.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Produces high-resolution publication-quality maps illustrating:
1. MODIS MAIAC Seasonal Clear-Sky AOD 550nm spatial patterns across all 4 seasons.
2. Sentinel-5P TROPOMI Tropospheric NO2 seasonal footprint-attributed columns.
3. Satellite observation coverage fraction and cloud screening distribution.

Outputs:
outputs/figures/modis_seasonal_attribution_maps.png
outputs/figures/sentinel5p_benchmark_attribution_maps.png
outputs/figures/satellite_coverage_and_screening_distribution.png
"""

import sys
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import geopandas as gpd
import pandas as pd
import numpy as np

# Adjust path to import project config
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR

FIGURES_DIR = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ATTRIBUTION_DIR = PROCESSED_DATA_DIR / "satellite_attribution"
MASTER_GRID_GEOJSON = PROCESSED_DATA_DIR / "master_grid_geometry.geojson"
DELHI_BOUNDARY_GEOJSON = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"


def plot_modis_seasonal_attribution():
    modis_parquet = ATTRIBUTION_DIR / "modis_aod_grid_daily.parquet"
    if not modis_parquet.exists():
        print(f"MODIS daily grid parquet not found: {modis_parquet}")
        return

    print("Loading MODIS daily grid parquet and Master Grid GeoJSON...")
    df_modis = pd.read_parquet(modis_parquet)
    gdf_grid = gpd.read_file(MASTER_GRID_GEOJSON)
    gdf_boundary = gpd.read_file(DELHI_BOUNDARY_GEOJSON)

    # 4 representative seasonal dates
    seasonal_dates = [
        ("2023-01-01", "Winter (Jan 01, 2023)"),
        ("2023-04-25", "Pre-Monsoon / Summer (Apr 25, 2023)"),
        ("2023-07-20", "Monsoon (Jul 20, 2023)"),
        ("2023-11-05", "Post-Monsoon (Nov 05, 2023)")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=300)
    axes = axes.flatten()

    for idx, (dt_str, title_str) in enumerate(seasonal_dates):
        ax = axes[idx]
        df_sub = df_modis[df_modis["date"] == dt_str][["cell_id", "modis_mean_aod_055", "is_observed_clear_sky"]]
        gdf_plot = gdf_grid.merge(df_sub, on="cell_id")

        # Plot cloudy / unobserved cells in light grey
        cloudy_cells = gdf_plot[gdf_plot["is_observed_clear_sky"] == False]
        if len(cloudy_cells) > 0:
            cloudy_cells.plot(ax=ax, color="#e0e0e0", edgecolor="#cccccc", linewidth=0.2, label="Cloudy / No Retrieval")

        # Plot clear-sky AOD
        clear_cells = gdf_plot[gdf_plot["is_observed_clear_sky"] == True]
        if len(clear_cells) > 0:
            clear_cells.plot(
                column="modis_mean_aod_055",
                ax=ax,
                cmap="YlOrRd",
                vmin=0.1,
                vmax=1.8,
                legend=True,
                legend_kwds={"label": "MODIS AOD (550 nm)", "shrink": 0.65},
                edgecolor="#444444",
                linewidth=0.2
            )

        gdf_boundary.boundary.plot(ax=ax, color="#1f77b4", linewidth=2.0, label="Delhi NCT Boundary")

        n_clear = len(clear_cells)
        pct_clear = (n_clear / len(gdf_plot)) * 100.0
        mean_val = clear_cells["modis_mean_aod_055"].mean() if n_clear > 0 else np.nan
        mean_str = f"Mean AOD: {mean_val:.3f}" if not np.isnan(mean_val) else "No Clear Retrievals"

        ax.set_title(f"{title_str}\nClear Coverage: {pct_clear:.1f}% ({n_clear}/3,116 cells) | {mean_str}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude (deg E)", fontsize=9)
        ax.set_ylabel("Latitude (deg N)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_png = FIGURES_DIR / "modis_seasonal_attribution_maps.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved MODIS seasonal attribution maps: {out_png}")


def plot_sentinel5p_benchmark_attribution():
    s5p_parquet = ATTRIBUTION_DIR / "sentinel5p_no2_seasonal_benchmark_footprint_grid.parquet"
    if not s5p_parquet.exists():
        print(f"Sentinel-5P benchmark parquet not found: {s5p_parquet}")
        return

    print("Loading Sentinel-5P benchmark footprint parquet...")
    df_s5p = pd.read_parquet(s5p_parquet)
    gdf_grid = gpd.read_file(MASTER_GRID_GEOJSON)
    gdf_boundary = gpd.read_file(DELHI_BOUNDARY_GEOJSON)

    benchmark_dates = [
        ("2023-01-01", "Winter (Jan 01, 2023)"),
        ("2023-04-25", "Pre-Monsoon (Apr 25, 2023)"),
        ("2023-07-20", "Monsoon (Jul 20, 2023)"),
        ("2023-11-05", "Post-Monsoon (Nov 05, 2023)")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14), dpi=300)
    axes = axes.flatten()

    for idx, (dt_str, title_str) in enumerate(benchmark_dates):
        ax = axes[idx]
        df_sub = df_s5p[df_s5p["date"] == dt_str][["cell_id", "s5p_area_weighted_no2_mol_m2", "is_observed_s5p"]]
        gdf_plot = gdf_grid.merge(df_sub, on="cell_id")

        unobserved = gdf_plot[gdf_plot["is_observed_s5p"] == False]
        if len(unobserved) > 0:
            unobserved.plot(ax=ax, color="#e0e0e0", edgecolor="#cccccc", linewidth=0.2)

        observed = gdf_plot[gdf_plot["is_observed_s5p"] == True]
        if len(observed) > 0:
            # Scale to umol/m^2 (multiply mol/m^2 by 1e6) for publication readability
            gdf_plot["no2_umol_m2"] = gdf_plot["s5p_area_weighted_no2_mol_m2"] * 1e6
            gdf_plot[gdf_plot["is_observed_s5p"] == True].plot(
                column="no2_umol_m2",
                ax=ax,
                cmap="magma",
                legend=True,
                legend_kwds={"label": "Tropospheric NO2 (umol/m^2)", "shrink": 0.65},
                edgecolor="#444444",
                linewidth=0.2
            )

        gdf_boundary.boundary.plot(ax=ax, color="#00ffff", linewidth=2.0)

        n_obs = len(observed)
        pct_obs = (n_obs / len(gdf_plot)) * 100.0
        mean_no2 = observed["s5p_area_weighted_no2_mol_m2"].mean() * 1e6 if n_obs > 0 else np.nan
        mean_str = f"Mean NO2: {mean_no2:.1f} umol/m^2" if not np.isnan(mean_no2) else "Swath Gap / No Observed Pixels"

        ax.set_title(f"Sentinel-5P TROPOMI NO2: {title_str}\nFootprint Area-Weighted Coverage: {pct_obs:.1f}% | {mean_str}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude (deg E)", fontsize=9)
        ax.set_ylabel("Latitude (deg N)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_png = FIGURES_DIR / "sentinel5p_benchmark_attribution_maps.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Sentinel-5P benchmark attribution maps: {out_png}")


def plot_coverage_and_screening_distribution():
    summary_csv = ATTRIBUTION_DIR / "satellite_attribution_quality_summary.csv"
    if not summary_csv.exists():
        return

    df_sum = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    seasons = df_sum["season"].tolist()
    cov_pct = df_sum["clear_sky_coverage_pct"].tolist()
    mean_aod = df_sum["mean_aod_055"].tolist()

    x = np.arange(len(seasons))
    width = 0.35

    color_cov = "#1f77b4"
    color_aod = "#d62728"

    rects1 = ax.bar(x - width/2, cov_pct, width, label="Clear-Sky Valid Coverage (%)", color=color_cov, alpha=0.85)

    ax2 = ax.twinx()
    rects2 = ax2.bar(x + width/2, mean_aod, width, label="Mean AOD (550 nm)", color=color_aod, alpha=0.85)

    ax.set_ylabel("Clear-Sky Coverage (%)", color=color_cov, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean AOD at 550 nm (unitless)", color=color_aod, fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(seasons, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 100)
    ax2.set_ylim(0, 1.5)

    # Values on bars
    for r in rects1:
        h = r.get_height()
        ax.annotate(f"{h:.1f}%", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold", color=color_cov)
    for r in rects2:
        h = r.get_height()
        ax2.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold", color=color_aod)

    plt.title("MODIS MAIAC Seasonal Clear-Sky Coverage & Mean Aerosol Optical Depth\n(Delhi-NCR 1 km Master Grid, 2023)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png = FIGURES_DIR / "satellite_coverage_and_screening_distribution.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved seasonal distribution chart: {out_png}")


if __name__ == "__main__":
    plot_modis_seasonal_attribution()
    plot_sentinel5p_benchmark_attribution()
    plot_coverage_and_screening_distribution()
