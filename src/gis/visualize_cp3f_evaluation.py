"""
Scientific Visualization Suite for Spatial Evaluation Protocols & Baseline Benchmarks.
Milestone: Checkpoint 3-F (CP3-F)
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)

Generates:
1. outputs/figures/spatial_fold_map.png
   - Station-Grouped 5-Fold Cross-Validation geographic partition map.
2. outputs/figures/spatial_block_map.png
   - Contiguous Geographic Spatial Block map (5 zones: Central, East, North, South, West).
3. outputs/figures/buffer_holdout_map.png
   - Buffered Spatial Block Holdout illustration (5.0 km & 10.0 km exclusion zones).
4. outputs/figures/evaluation_class_distribution.png
   - NAQI Category class distributions across folds, spatial blocks, and seasons.
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import shape, Point, MultiPolygon, Polygon
import pyproj

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CP3F_Visualizations")

FIGURES_DIR = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = PROCESSED_DATA_DIR / "evaluation"
TARGETS_DIR = PROCESSED_DATA_DIR / "ground_targets"
METRICS_DIR = OUTPUTS_DIR / "metrics"
DELHI_BOUNDARY_GEOJSON = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"

NAQI_COLORS = {
    "Good": "#00B050",          # Green
    "Satisfactory": "#92D050",  # Light Green
    "Moderate": "#FFD966",      # Soft Yellow
    "Poor": "#F4B183",          # Soft Orange
    "Very Poor": "#E06666",     # Soft Red
    "Severe": "#990000"         # Dark Maroon
}

FOLD_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
BLOCK_COLORS = {
    "Block_Central": "#e377c2",
    "Block_East": "#17becf",
    "Block_North": "#2ca02c",
    "Block_South": "#ff7f0e",
    "Block_West": "#1f77b4"
}


def load_delhi_polygon():
    with open(DELHI_BOUNDARY_GEOJSON, "r") as f:
        gj = json.load(f)
    return shape(gj["features"][0]["geometry"])


def plot_delhi_boundary(ax, color="#444444", lw=1.5, ls="--"):
    delhi_poly = load_delhi_polygon()
    if isinstance(delhi_poly, MultiPolygon):
        for poly in delhi_poly.geoms:
            x, y = poly.exterior.xy
            ax.plot(x, y, color=color, linewidth=lw, linestyle=ls, label="Delhi NCT Boundary")
    else:
        x, y = delhi_poly.exterior.xy
        ax.plot(x, y, color=color, linewidth=lw, linestyle=ls, label="Delhi NCT Boundary")


def plot_spatial_fold_map():
    logger.info("Generating Figure 1: Spatial Fold Map (Protocol A)...")
    df_manifest = pd.read_parquet(EVAL_DIR / "evaluation_population_manifest.parquet")
    df_splits = pd.read_parquet(EVAL_DIR / "station_grouped_splits.parquet")

    # Map station to fold
    stn_fold_map = df_splits.set_index("station_id")["fold"].to_dict()
    df_unique = df_manifest.drop_duplicates(subset=["station_id"]).copy()
    df_unique["fold"] = df_unique["station_id"].map(stn_fold_map)

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    plot_delhi_boundary(ax, color="#333333", lw=1.8, ls="-")

    for f in range(5):
        sub = df_unique[df_unique["fold"] == f]
        ax.scatter(
            sub["longitude"], sub["latitude"],
            c=FOLD_COLORS[f],
            s=120,
            edgecolors="black",
            linewidth=1.2,
            label=f"Fold {f} ({len(sub)} stations, N={len(df_splits[df_splits['fold'] == f]):,})",
            zorder=4
        )

    # Highlight collocated pairs
    colloc_pairs = [
        ("CPCB_DEL_017", "CPCB_DEL_018", "Lodhi Road (Collocated)"),
        ("CPCB_DEL_030", "CPCB_DEL_031", "Pusa (Collocated)")
    ]
    for s1, s2, label_txt in colloc_pairs:
        p1 = df_unique[df_unique["station_id"] == s1].iloc[0]
        ax.annotate(
            label_txt,
            xy=(p1["longitude"], p1["latitude"]),
            xytext=(p1["longitude"] + 0.03, p1["latitude"] - 0.02),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#888888")
        )

    ax.set_title("Protocol A: Station-Grouped 5-Fold Cross-Validation\n(Zero Spatial Autocorrelation & Collocation Leakage)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude (°E)", fontsize=11)
    ax.set_ylabel("Latitude (°N)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Cross-Validation Folds", loc="upper left", frameon=True, fontsize=9, title_fontsize=10)

    plt.tight_layout()
    out_path = FIGURES_DIR / "spatial_fold_map.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_path}")


def plot_spatial_block_map():
    logger.info("Generating Figure 2: Spatial Block Map (Protocol B)...")
    df_manifest = pd.read_parquet(EVAL_DIR / "evaluation_population_manifest.parquet")
    df_unique = df_manifest.drop_duplicates(subset=["station_id"]).copy()

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    plot_delhi_boundary(ax, color="#222222", lw=2.0, ls="-")

    blocks = sorted(df_unique["geo_block"].unique())
    for blk in blocks:
        sub = df_unique[df_unique["geo_block"] == blk]
        c = BLOCK_COLORS.get(blk, "#333333")
        ax.scatter(
            sub["longitude"], sub["latitude"],
            c=c,
            s=140,
            edgecolors="black",
            linewidth=1.2,
            label=f"{blk.replace('Block_', '')} ({len(sub)} stations, N={len(df_manifest[df_manifest['geo_block'] == blk]):,})",
            zorder=4
        )

    # Station labels
    for _, row in df_unique.iterrows():
        short_name = row["station_name"].replace(" Delhi DPCC", "").replace(" Delhi IMD", "").replace(" Delhi CPCB", "")
        ax.text(row["longitude"] + 0.008, row["latitude"] + 0.003, short_name, fontsize=7.5, alpha=0.85)

    ax.set_title("Protocol B: Contiguous Geographic Spatial Blocks (5 Zones)\n(Out-of-Region Spatial Generalization Assessment)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude (°E)", fontsize=11)
    ax.set_ylabel("Latitude (°N)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Geographic Blocks", loc="upper left", frameon=True, fontsize=9.5, title_fontsize=10.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "spatial_block_map.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_path}")


def plot_buffer_holdout_map():
    logger.info("Generating Figure 3: Buffer Holdout Map (Protocol C)...")
    df_buf = pd.read_parquet(EVAL_DIR / "buffered_holdout_splits.parquet")
    df_meta = pd.read_parquet(TARGETS_DIR / "ground_stations_metadata.parquet")
    coords_dict = df_meta.set_index("station_id")[["sin_x", "sin_y", "latitude", "longitude"]].to_dict(orient="index")

    # Take Block_Central 5km & 10km as representative illustration
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), dpi=300)

    for ax_idx, d_km in enumerate([5.0, 10.0]):
        ax = axes[ax_idx]
        plot_delhi_boundary(ax, color="#444444", lw=1.5, ls="--")

        sub = df_buf[(df_buf["heldout_block"] == "Block_Central") & (df_buf["buffer_km"] == d_km)]
        stn_roles = sub.drop_duplicates(subset=["station_id"]).set_index("station_id")["split_role"].to_dict()

        test_stns = [sid for sid, r in stn_roles.items() if r == "TEST"]
        excluded_stns = [sid for sid, r in stn_roles.items() if r == "TRAIN_EXCLUDED_BUFFER"]
        retained_stns = [sid for sid, r in stn_roles.items() if r == "TRAIN_RETAINED"]

        # Plot Test stations
        tx = [coords_dict[s]["longitude"] for s in test_stns]
        ty = [coords_dict[s]["latitude"] for s in test_stns]
        ax.scatter(tx, ty, c="#d62728", s=130, marker="o", edgecolors="black", linewidth=1.2, label=f"Held-Out Test ({len(test_stns)} stations)", zorder=5)

        # Plot Buffer Excluded stations
        if excluded_stns:
            ex = [coords_dict[s]["longitude"] for s in excluded_stns]
            ey = [coords_dict[s]["latitude"] for s in excluded_stns]
            ax.scatter(ex, ey, c="#ff7f0e", s=110, marker="^", edgecolors="black", linewidth=1.2, label=f"Buffer-Excluded ({len(excluded_stns)} stations)", zorder=4)

        # Plot Retained Training stations
        rx = [coords_dict[s]["longitude"] for s in retained_stns]
        ry = [coords_dict[s]["latitude"] for s in retained_stns]
        ax.scatter(rx, ry, c="#2ca02c", s=110, marker="s", edgecolors="black", linewidth=1.2, label=f"Train Retained ({len(retained_stns)} stations)", zorder=3)

        ax.set_title(f"Protocol C: Block_Central with {d_km:.0f} km Buffer\n(Min Distance: {5.49 if d_km==5.0 else 10.51} km > {d_km:.0f} km)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Longitude (°E)", fontsize=10.5)
        ax.set_ylabel("Latitude (°N)", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True, fontsize=9)

    plt.suptitle("Buffered Spatial Block Holdout Protocol (Eliminating Spatial Autocorrelation Leakage)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_path = FIGURES_DIR / "buffer_holdout_map.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_path}")


def plot_evaluation_class_distribution():
    logger.info("Generating Figure 4: Evaluation Class Distribution...")
    df_cd = pd.read_parquet(METRICS_DIR / "evaluation_class_distribution.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=300)

    # Panel A: Protocol A Folds
    ax_a = axes[0]
    sub_a = df_cd[df_cd["split_context"] == "Protocol_A_Station_Grouped"].copy()
    folds = [f"Fold_{i}" for i in range(5)]
    bar_width = 0.14
    x = np.arange(len(folds))

    for idx, cat in enumerate(["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]):
        cat_data = [sub_a[(sub_a["partition_name"] == f) & (sub_a["naqi_category"] == cat)]["percentage"].values[0] for f in folds]
        ax_a.bar(x + idx * bar_width, cat_data, width=bar_width, color=NAQI_COLORS[cat], label=cat, edgecolor="black", linewidth=0.5)

    ax_a.set_xticks(x + 2.5 * bar_width)
    ax_a.set_xticklabels([f"Fold {i}" for i in range(5)], fontsize=10)
    ax_a.set_ylabel("Percentage (%)", fontsize=11)
    ax_a.set_title("A. NAQI Distribution Across CV Folds", fontsize=12, fontweight="bold")
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_a.legend(title="NAQI Class", fontsize=8.5, title_fontsize=9.5)

    # Panel B: Protocol B Spatial Blocks
    ax_b = axes[1]
    sub_b = df_cd[df_cd["split_context"] == "Protocol_B_Spatial_Block"].copy()
    blocks = sorted(sub_b["partition_name"].unique())
    x_b = np.arange(len(blocks))

    for idx, cat in enumerate(["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]):
        cat_data = [sub_b[(sub_b["partition_name"] == b) & (sub_b["naqi_category"] == cat)]["percentage"].values[0] for b in blocks]
        ax_b.bar(x_b + idx * bar_width, cat_data, width=bar_width, color=NAQI_COLORS[cat], edgecolor="black", linewidth=0.5)

    ax_b.set_xticks(x_b + 2.5 * bar_width)
    ax_b.set_xticklabels([b.replace("Block_", "") for b in blocks], fontsize=10)
    ax_b.set_title("B. NAQI Distribution Across Spatial Blocks", fontsize=12, fontweight="bold")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel C: Protocol D Temporal Seasons
    ax_c = axes[2]
    sub_c = df_cd[df_cd["split_context"] == "Protocol_D_Temporal_Holdout"].copy()
    seasons = ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]
    x_c = np.arange(len(seasons))

    for idx, cat in enumerate(["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]):
        cat_data = [sub_c[(sub_c["partition_name"] == s) & (sub_c["naqi_category"] == cat)]["percentage"].values[0] for s in seasons]
        ax_c.bar(x_c + idx * bar_width, cat_data, width=bar_width, color=NAQI_COLORS[cat], edgecolor="black", linewidth=0.5)

    ax_c.set_xticks(x_c + 2.5 * bar_width)
    ax_c.set_xticklabels(seasons, fontsize=10)
    ax_c.set_title("C. NAQI Distribution Across Seasons", fontsize=12, fontweight="bold")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("NAQI Category Proportions Across CP3-F Spatial and Temporal Protocols", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_path = FIGURES_DIR / "evaluation_class_distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {out_path}")


def run_all_visualizations():
    logger.info("Starting CP3-F Visualizations...")
    plot_spatial_fold_map()
    plot_spatial_block_map()
    plot_buffer_holdout_map()
    plot_evaluation_class_distribution()
    logger.info("All 4 CP3-F Figures successfully generated!")


if __name__ == "__main__":
    run_all_visualizations()
