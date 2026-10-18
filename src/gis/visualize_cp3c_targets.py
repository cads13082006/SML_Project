"""
Visualization Suite for Ground Targets & IDW Spatial Validation (Checkpoint CP3-C).
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Generates:
1. outputs/figures/ground_stations_master_grid_overlay.png
   - 38 eligible Delhi stations + Aya Nagar overlaid on 3,116-cell Master Grid & Delhi NCT polygon.
2. outputs/figures/ground_target_aqi_distributions.png
   - Overpass target vs 24-hr daily mean AQI distribution & NAQI category frequencies.
3. outputs/figures/ground_station_temporal_coverage.png
   - Data completeness and valid-hour proportions across all 39 CAAQMS stations.
4. outputs/figures/idw_loso_actual_vs_predicted.png
   - Leave-One-Station-Out (LOSO) cross-validation scatter plot with 1:1 line & error metrics.
5. outputs/figures/idw_loso_error_distribution.png
   - Residual error distribution (histogram + boxplot) across seasons.
6. outputs/figures/idw_spatial_interpolation_benchmark_map.png
   - Seasonal IDW benchmark spatial surface vs discrete ground station observations.
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import shape

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3C_Visualizations")

FIGURES_DIR = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
META_PARQUET = TARGETS_DIR / "ground_stations_metadata.parquet"
TARGETS_PARQUET = TARGETS_DIR / "ground_station_targets_daily.parquet"
LOSO_PARQUET = TARGETS_DIR / "idw_loso_validation_predictions.parquet"
SURFACES_PARQUET = TARGETS_DIR / "idw_seasonal_benchmark_surfaces.parquet"
MASTER_GRID_PARQUET = PROCESSED_DATA_DIR / "master_grid_geometry.parquet"
DELHI_BOUNDARY_GEOJSON = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"
METRICS_JSON = OUTPUTS_DIR / "metrics" / "idw_validation_metrics.json"


def load_delhi_polygon():
    with open(DELHI_BOUNDARY_GEOJSON, "r") as f:
        gj = json.load(f)
    return shape(gj["features"][0]["geometry"])


def plot_ground_stations_master_grid_overlay():
    logger.info("Generating Figure 1: Ground Stations / Master Grid Overlay...")
    df_meta = pd.read_parquet(META_PARQUET)
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    delhi_poly = load_delhi_polygon()
    
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    
    # Plot Master Grid centroids
    nct_grid = df_grid[df_grid["is_inside_nct_polygon"]]
    buffer_grid = df_grid[~df_grid["is_inside_nct_polygon"]]
    ax.scatter(buffer_grid["centroid_lon"], buffer_grid["centroid_lat"], color="lightgray", s=3, alpha=0.5, label="NCR Buffer Master Cells (N=1,391)")
    ax.scatter(nct_grid["centroid_lon"], nct_grid["centroid_lat"], color="skyblue", s=3, alpha=0.6, label="Delhi NCT Master Cells (N=1,725)")
    
    # Plot Delhi NCT Boundary
    if delhi_poly.geom_type == "Polygon":
        x, y = delhi_poly.exterior.xy
        ax.plot(x, y, color="black", linewidth=2.0, label="Official Delhi NCT Boundary", zorder=4)
    elif delhi_poly.geom_type == "MultiPolygon":
        for p in delhi_poly.geoms:
            x, y = p.exterior.xy
            ax.plot(x, y, color="black", linewidth=2.0, zorder=4)
            
    # Plot Eligible Delhi Stations
    delhi_stations = df_meta[df_meta["is_eligible_delhi_evaluation"]]
    ax.scatter(delhi_stations["longitude"], delhi_stations["latitude"], color="darkgreen", s=45, marker="o", edgecolors="white", linewidths=1.0, label="Eligible Delhi CAAQMS (N=38)", zorder=5)
    
    # Plot Aya Nagar (Excluded)
    aya_nagar = df_meta[~df_meta["is_eligible_delhi_evaluation"]]
    ax.scatter(aya_nagar["longitude"], aya_nagar["latitude"], color="crimson", s=90, marker="X", edgecolors="black", linewidths=1.2, label="Aya Nagar IMD (Excluded, Haryana)", zorder=6)
    
    ax.set_title("Ground Air Quality Monitoring Network (CPCB/DPCC/IMD/IITM)\nAssociated to CP3-A Master Grid Cells & Delhi NCT Boundary", fontsize=12, fontweight="bold")
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°N)", fontsize=10)
    ax.set_xlim(76.75, 77.45)
    ax.set_ylim(28.35, 28.95)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    
    out_fig = FIGURES_DIR / "ground_stations_master_grid_overlay.png"
    plt.tight_layout()
    plt.savefig(out_fig, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_fig}")


def plot_target_aqi_distributions():
    logger.info("Generating Figure 2: Target AQI Distributions & Categories...")
    df_targets = pd.read_parquet(TARGETS_PARQUET)
    delhi_targets = df_targets[df_targets["is_eligible_delhi_evaluation"]].copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # 1. Continuous Distribution: Overpass vs 24-hr Mean
    valid_op = delhi_targets["target_aqi_overpass"].dropna()
    valid_dy = delhi_targets["target_aqi_daily_mean"].dropna()
    
    bins = np.linspace(0, 500, 51)
    ax1.hist(valid_op, bins=bins, color="coral", alpha=0.6, density=True, label=f"Overpass Target (12-14h, N={len(valid_op):,})")
    ax1.hist(valid_dy, bins=bins, color="teal", alpha=0.5, density=True, label=f"Daily 24-hr Mean (>=16h, N={len(valid_dy):,})")
    ax1.axvline(valid_op.median(), color="darkred", linestyle="--", label=f"Overpass Median ({valid_op.median():.1f})")
    ax1.axvline(valid_dy.median(), color="darkblue", linestyle="--", label=f"Daily Median ({valid_dy.median():.1f})")
    
    ax1.set_title("Continuous Ground Target AQI Distributions (2023)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Air Quality Index (AQI)", fontsize=10)
    ax1.set_ylabel("Probability Density", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)
    
    # 2. NAQI Category Frequency (Overpass Target)
    cat_order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    cat_colors = ["#00e400", "#92d050", "#ffff00", "#ff7e00", "#ff0000", "#7e0023"]
    cat_counts = delhi_targets["target_aqi_overpass_category"].value_counts().reindex(cat_order).fillna(0)
    
    bars = ax2.bar(cat_order, cat_counts.values, color=cat_colors, edgecolor="black", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 100, f"{int(h):,}\n({h/len(valid_op)*100:.1f}%)", ha="center", va="bottom", fontsize=8)
        
    ax2.set_title("Overpass Target NAQI Category Distribution", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Number of Station-Days", fontsize=10)
    ax2.set_ylim(0, max(cat_counts.values) * 1.2)
    ax2.grid(True, linestyle="--", alpha=0.3, axis="y")
    
    plt.tight_layout()
    out_fig = FIGURES_DIR / "ground_target_aqi_distributions.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_fig}")


def plot_ground_station_temporal_coverage():
    logger.info("Generating Figure 3: Station Temporal Completeness...")
    df_meta = pd.read_parquet(META_PARQUET).sort_values("overpass_completeness_pct", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 11), dpi=300)
    
    y_pos = np.arange(len(df_meta))
    colors = ["crimson" if not elig else "royalblue" for elig in df_meta["is_eligible_delhi_evaluation"]]
    
    bars = ax.barh(y_pos, df_meta["overpass_completeness_pct"], color=colors, alpha=0.8, edgecolor="black", height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_meta["station_name"], fontsize=8)
    ax.set_xlabel("Valid Overpass Target Completeness (% of 365 days in 2023)", fontsize=10)
    ax.set_xlim(0, 105)
    ax.axvline(75.0, color="gray", linestyle="--", alpha=0.7, label="75% Completeness Benchmark")
    
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height()/2., f"{w:.1f}%", ha="left", va="center", fontsize=7)
        
    ax.set_title("CAAQMS Station Data Completeness (Overpass Window: 12-14h IST)\n(Blue: Delhi Eligible Stations, Red: Aya Nagar Outside NCT)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3, axis="x")
    ax.legend(loc="lower right", fontsize=9)
    
    plt.tight_layout()
    out_fig = FIGURES_DIR / "ground_station_temporal_coverage.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_fig}")


def plot_idw_loso_actual_vs_predicted():
    logger.info("Generating Figure 4: IDW LOSO Actual vs Predicted...")
    df_loso = pd.read_parquet(LOSO_PARQUET)
    with open(METRICS_JSON, "r") as f:
        metrics = json.load(f)["standard_loso_metrics"]
        
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    
    # 2D Density hexbin
    hb = ax.hexbin(
        df_loso["actual_aqi_overpass"], df_loso["predicted_aqi_overpass_loso"],
        gridsize=50, cmap="viridis", mincnt=1, bins="log"
    )
    cb = plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Log10(Count of Station-Days)", fontsize=10)
    
    # 1:1 Identity Line
    lims = [0, 500]
    ax.plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="1:1 Identity Line")
    
    # Linear fit
    m, b = np.polyfit(df_loso["actual_aqi_overpass"], df_loso["predicted_aqi_overpass_loso"], 1)
    x_vals = np.array(lims)
    ax.plot(x_vals, m * x_vals + b, color="orange", linewidth=1.2, label=f"Linear Fit (y={m:.2f}x + {b:.1f})")
    
    # Annotation box
    text_str = (
        f"Leave-One-Station-Out (LOSO)\n"
        f"N = {len(df_loso):,} station-days\n"
        f"MAE = {metrics['mae']} AQI\n"
        f"RMSE = {metrics['rmse']} AQI\n"
        f"Bias = {metrics['bias']} AQI\n"
        f"R² = {metrics['r2']}"
    )
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))
    
    ax.set_title("IDW Spatial Interpolation Benchmark: Leave-One-Station-Out Validation\nActual vs Predicted Overpass AQI (38 Delhi Stations, 2023)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Actual Ground Overpass AQI (CPCB/DPCC)", fontsize=10)
    ax.set_ylabel("IDW Predicted Overpass AQI (LOSO)", fontsize=10)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 500)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    
    plt.tight_layout()
    out_fig = FIGURES_DIR / "idw_loso_actual_vs_predicted.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_fig}")


def plot_idw_loso_error_distribution():
    logger.info("Generating Figure 5: IDW Residual Error Distribution...")
    df_loso = pd.read_parquet(LOSO_PARQUET).copy()
    df_loso["month"] = pd.to_datetime(df_loso["date"]).dt.month
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # 1. Error Histogram
    errors = df_loso["loso_error"]
    ax1.hist(errors, bins=60, range=(-150, 150), color="purple", alpha=0.7, edgecolor="black", density=True)
    ax1.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero Error")
    ax1.axvline(errors.mean(), color="cyan", linestyle="-", linewidth=1.2, label=f"Mean Error ({errors.mean():.2f})")
    ax1.axvline(errors.median(), color="orange", linestyle=":", linewidth=1.2, label=f"Median Error ({errors.median():.2f})")
    
    ax1.set_title("IDW LOSO Residual Error Distribution", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Residual Error (Predicted - Actual AQI)", fontsize=10)
    ax1.set_ylabel("Probability Density", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)
    
    # 2. Monthly Error Boxplot
    months = sorted(df_loso["month"].unique())
    month_data = [df_loso[df_loso["month"] == m]["loso_error"].values for m in months]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    
    bp = ax2.boxplot(month_data, tick_labels=month_names, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("mediumseagreen")
        patch.set_alpha(0.7)
    ax2.axhline(0, color="red", linestyle="--", alpha=0.7)
    
    ax2.set_title("Monthly Variation in IDW LOSO Prediction Errors", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Month of 2023", fontsize=10)
    ax2.set_ylabel("Residual Error (AQI Points)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    out_fig = FIGURES_DIR / "idw_loso_error_distribution.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_fig}")


def plot_idw_spatial_interpolation_benchmark_map():
    logger.info("Generating Figure 6: Seasonal IDW Benchmark Surfaces...")
    df_surfaces = pd.read_parquet(SURFACES_PARQUET)
    df_grid = pd.read_parquet(MASTER_GRID_PARQUET)
    df_targets = pd.read_parquet(TARGETS_PARQUET)
    delhi_poly = load_delhi_polygon()
    
    merged = df_surfaces.merge(df_grid[["cell_id", "centroid_lat", "centroid_lon"]], on="cell_id")
    sample_dates = ["2023-01-15", "2023-05-10", "2023-08-15", "2023-11-05"]
    season_titles = ["Winter (2023-01-15)", "Pre-Monsoon (2023-05-10)", "Monsoon (2023-08-15)", "Post-Monsoon (2023-11-05)"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 13), dpi=300)
    axes = axes.flatten()
    
    vmin, vmax = 0, 450
    cmap = plt.cm.plasma
    
    for ax, s_date, title in zip(axes, sample_dates, season_titles):
        day_grid = merged[merged["date"] == s_date]
        day_obs = df_targets[(df_targets["date"] == s_date) & df_targets["is_eligible_delhi_evaluation"] & df_targets["target_aqi_overpass"].notna()]
        
        # Plot IDW surface
        sc = ax.scatter(
            day_grid["centroid_lon"], day_grid["centroid_lat"],
            c=day_grid["idw_benchmark_aqi"], cmap=cmap, vmin=vmin, vmax=vmax,
            s=8, marker="s", alpha=0.85
        )
        
        # Overlay boundary
        if delhi_poly.geom_type == "Polygon":
            x, y = delhi_poly.exterior.xy
            ax.plot(x, y, color="black", linewidth=1.5, zorder=5)
        elif delhi_poly.geom_type == "MultiPolygon":
            for p in delhi_poly.geoms:
                x, y = p.exterior.xy
                ax.plot(x, y, color="black", linewidth=1.5, zorder=5)
                
        # Overlay discrete ground station observations
        ax.scatter(
            day_obs["longitude"], day_obs["latitude"],
            c=day_obs["target_aqi_overpass"], cmap=cmap, vmin=vmin, vmax=vmax,
            s=50, marker="o", edgecolors="white", linewidths=1.2, zorder=6
        )
        
        ax.set_title(f"{title}\nActive Stations: {len(day_obs)} | Mean AQI: {day_obs['target_aqi_overpass'].mean():.1f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Longitude (°E)", fontsize=9)
        ax.set_ylabel("Latitude (°N)", fontsize=9)
        ax.set_xlim(76.75, 77.45)
        ax.set_ylim(28.35, 28.95)
        ax.grid(True, linestyle="--", alpha=0.3)
        
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    cbar.set_label("IDW Interpolated Overpass AQI Benchmark Surface", fontsize=12)
    fig.suptitle("IDW Spatial Interpolation Benchmark Surface vs Discrete Station Ground Truth\n(Circles = Real CAAQMS Monitors, Squares = IDW Grid Benchmark Estimate)", fontsize=13, fontweight="bold")
    
    out_fig = FIGURES_DIR / "idw_spatial_interpolation_benchmark_map.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {out_fig}")


def generate_all_visualizations():
    plot_ground_stations_master_grid_overlay()
    plot_target_aqi_distributions()
    plot_ground_station_temporal_coverage()
    plot_idw_loso_actual_vs_predicted()
    plot_idw_loso_error_distribution()
    plot_idw_spatial_interpolation_benchmark_map()
    logger.info("All 6 CP3-C visualizations successfully generated.")


if __name__ == "__main__":
    generate_all_visualizations()
