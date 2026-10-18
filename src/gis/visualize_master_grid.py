"""
Visualization script for CP3-A: Analytic Master Grid & Boundary Geometry.
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023).

Produces high-resolution figures illustrating:
1. Spatial distribution of 1 km master cells classified by NCT relationship (Interior, Boundary, Buffer).
2. Continuous gradient of nct_overlap_fraction across Delhi's administrative perimeter.
3. Detailed inset of northern and western border perimeter audit.

Output:
outputs/figures/master_grid_boundary_overlay.png
"""

import sys
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import geopandas as gpd
import pandas as pd
import numpy as np

# Adjust path to import project config
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR / "src"))
from config import BASE_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR

FIGURES_DIR = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MASTER_GRID_GEOJSON = PROCESSED_DATA_DIR / "master_grid_geometry.geojson"
DELHI_BOUNDARY_GEOJSON = RAW_DATA_DIR / "delhi_boundary" / "delhi_nct_boundary.geojson"
AUDIT_JSON = PROCESSED_DATA_DIR / "master_grid_boundary_audit.json"


def plot_master_grid_boundary_overlay():
    print(f"Loading master grid GeoJSON from {MASTER_GRID_GEOJSON}...")
    gdf_grid = gpd.read_file(MASTER_GRID_GEOJSON)
    gdf_boundary = gpd.read_file(DELHI_BOUNDARY_GEOJSON)

    with open(AUDIT_JSON, "r", encoding="utf-8") as f:
        audit = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(18, 9), dpi=300, gridspec_kw={"width_ratios": [1, 1]})

    # -------------------------------------------------------------
    # Plot 1: Categorical Grid Partition (Interior, Boundary, Buffer)
    # -------------------------------------------------------------
    ax1 = axes[0]
    color_map = {
        "INTERIOR_NCT": "#2ca02c",  # Forest Green
        "BOUNDARY_NCT": "#ff7f0e",  # Vibrant Orange
        "BUFFER_NCR": "#aec7e8"     # Soft Muted Blue
    }
    gdf_grid["plot_color"] = gdf_grid["cell_classification"].map(color_map)

    # Plot cells
    gdf_grid.plot(ax=ax1, color=gdf_grid["plot_color"], edgecolor="#555555", linewidth=0.25, alpha=0.85)

    # Plot official boundary outline
    gdf_boundary.boundary.plot(ax=ax1, color="#d62728", linewidth=2.0, label="Official NCT Delhi Boundary")

    # Legend
    legend_handles = [
        mpatches.Patch(color="#2ca02c", label=f"Interior NCT Cells (overlap >= 0.9999): {audit['grid_counts']['interior_cells']}"),
        mpatches.Patch(color="#ff7f0e", label=f"Boundary NCT Cells (0 < overlap < 0.9999): {audit['grid_counts']['boundary_cells']}"),
        mpatches.Patch(color="#aec7e8", label=f"Outer NCR Buffer Cells (overlap == 0): {audit['grid_counts']['pure_buffer_cells']}"),
        plt.Line2D([0], [0], color="#d62728", lw=2.0, label="Official Delhi NCT Boundary Polygon")
    ]
    ax1.legend(handles=legend_handles, loc="upper left", fontsize=9, framealpha=0.95)

    ax1.set_title("Master Grid Geometric Partition (3,116 Cells)\nMODIS Sinusoidal Lattice (Tile h24v06)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Longitude (deg E)", fontsize=10)
    ax1.set_ylabel("Latitude (deg N)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # -------------------------------------------------------------
    # Plot 2: Continuous NCT Overlap Fraction Gradient
    # -------------------------------------------------------------
    ax2 = axes[1]
    cmap = plt.cm.viridis
    gdf_grid.plot(
        column="nct_overlap_fraction",
        ax=ax2,
        cmap="YlGnBu",
        legend=True,
        legend_kwds={"label": "NCT Fractional Area Overlap (0.0 to 1.0)", "shrink": 0.65},
        edgecolor="#666666",
        linewidth=0.2,
        alpha=0.9
    )
    gdf_boundary.boundary.plot(ax=ax2, color="#d62728", linewidth=2.0)

    # Annotate perimeter edge cells outside study extent
    for p in audit.get("unclipped_perimeter_border_cells", []):
        ax2.scatter(p["centroid_lon"], p["centroid_lat"], color="red", marker="x", s=60, zorder=10)
        ax2.annotate(
            f"{p['cell_id']}\n({p['overlap_fraction']*100:.1f}%)",
            (p["centroid_lon"], p["centroid_lat"]),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=7,
            fontweight="bold",
            color="#8b0000",
            arrowprops=dict(arrowstyle="->", color="red", lw=0.8)
        )

    ax2.set_title("Continuous Boundary Overlap Gradient & Perimeter Audit\n(Captures 99.9804% of NCT Administrative Area)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Longitude (deg E)", fontsize=10)
    ax2.set_ylabel("Latitude (deg N)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_png = FIGURES_DIR / "master_grid_boundary_overlay.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Successfully generated master grid boundary visualization: {out_png}")
    return out_png


if __name__ == "__main__":
    plot_master_grid_boundary_overlay()
