"""
UrbanAirQualityPatternClassifier - Scientific Research Dashboard
========================================================================
Project: UrbanAirQualityPatternClassifier (Delhi NCT, 2023)
Git Baseline: 0e66e00dfcd616424531b7d54e8dfb914dfc60eb
Spatio-Temporal Machine Learning for Urban Air Quality Pattern Classification

Interactive Academic Dashboard presenting:
1. Overview & Study Design: 98.8% monitoring void, multi-modal satellite/reanalysis inventory, KPI metrics, verified Protocol A scores, scientific guardrails.
2. Interactive Delhi Pollution Map: Georeferenced 1km grid predictions, offline basemaps, 11 landmarks, 38 CPCB ground monitors, real-time confidence telemetry.
3. Model Performance & Benchmarks: Grouped multi-metric comparison, Tables 3/4/6/7, dual-mode confusion matrix (raw counts vs recall-normalized %), error geometry.
4. Feature Attribution & Importance: Permutation vs Gini importances, physical domain categorization, human-readable labels, non-causal disclaimer, Table 8.
5. Ground Observations & Coverage: 38-station directory, industrial hotspot vs reference enclave rankings, CPCB NAQI threshold bands, spatial coverage analysis.
"""

import base64
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Application Root & Paths
APP_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

DATA_DIR = REPO_ROOT / "data" / "processed" / "train_ready"
OUTPUTS_DIR = REPO_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
PRED_DIR = OUTPUTS_DIR / "predictions"
MODELS_DIR = OUTPUTS_DIR / "models"
GEOJSON_PATH = REPO_ROOT / "data" / "raw" / "delhi_boundary" / "delhi_nct_boundary.geojson"

# AQI Categories and Colors (CPCB NAQI Standards)
AQI_COLORS = {
    "Good": "#00E400",          # Bright Green [0, 50]
    "Satisfactory": "#92D050",  # Light Green [51, 100]
    "Moderate": "#FFFF00",      # Yellow [101, 200]
    "Poor": "#FF7E00",          # Orange [201, 300]
    "Very Poor": "#FF0000",     # Red [301, 400]
    "Severe": "#7E0023",        # Maroon [401, 500]
}

AQI_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# Verified Geographic Coordinates for Key Delhi Localities & Landmarks
DELHI_LANDMARKS = [
    {"name": "Connaught Place", "lat": 28.6315, "lon": 77.2167, "desc": "Central Delhi Commercial & Civic Hub", "textposition": "top center"},
    {"name": "India Gate", "lat": 28.6129, "lon": 77.2295, "desc": "Central Vista National Monument", "textposition": "bottom right"},
    {"name": "Rohini", "lat": 28.7325, "lon": 77.1199, "desc": "North-West Delhi Residential & Industrial Zone", "textposition": "top center"},
    {"name": "Dwarka", "lat": 28.5710, "lon": 77.0719, "desc": "South-West Delhi Sub-City & Expressway", "textposition": "bottom left"},
    {"name": "Anand Vihar", "lat": 28.6476, "lon": 77.3158, "desc": "East Delhi Inter-State Bus Terminal (ISBT)", "textposition": "top right"},
    {"name": "Okhla", "lat": 28.5308, "lon": 77.2712, "desc": "South Delhi Industrial Area Phase-II", "textposition": "bottom right"},
    {"name": "Wazirpur", "lat": 28.6998, "lon": 77.1654, "desc": "North Delhi Major Industrial Hotspot", "textposition": "middle left"},
    {"name": "IGI Airport (T3)", "lat": 28.5628, "lon": 77.1180, "desc": "Indira Gandhi International Airport (Terminal 3)", "textposition": "bottom center"},
    {"name": "Chandni Chowk", "lat": 28.6567, "lon": 77.2272, "desc": "Historic Old Delhi Core", "textposition": "top left"},
    {"name": "Jahangirpuri", "lat": 28.7328, "lon": 77.1706, "desc": "North Delhi High-Density Industrial Hub", "textposition": "top right"},
    {"name": "Pusa (ICAR/IMD)", "lat": 28.6396, "lon": 77.1463, "desc": "Meteorological Reference Collocation", "textposition": "bottom left"},
]

# Feature Name to Human Readable Label Mapping
FEATURE_NAME_MAP = {
    "merra2_pblh_daily_mean": "Boundary Layer Height (Daily Mean)",
    "merra2_pblh_overpass": "Boundary Layer Height (Overpass)",
    "modis_aod_550": "MODIS MAIAC AOD (550 nm)",
    "modis_mean_aod_055": "MODIS MAIAC AOD (550 nm Mean)",
    "s5p_no2_overpass": "Sentinel-5P Tropospheric NO₂",
    "ventilation_index_daily_mean": "Atmospheric Ventilation Index",
    "merra2_ventilation_index": "Atmospheric Ventilation Index",
    "merra2_t2m_overpass": "Surface Temperature 2m (Overpass)",
    "merra2_t2m_daily_mean": "Surface Temperature 2m (Daily Mean)",
    "doy_cos": "Annual Harmonic Cosine (Seasonality)",
    "cos_doy": "Annual Harmonic Cosine (Seasonality)",
    "doy_sin": "Annual Harmonic Sine (Seasonality)",
    "sin_doy": "Annual Harmonic Sine (Seasonality)",
    "merra2_u10_overpass": "Zonal Wind 10m (U-Vector)",
    "merra2_u10m_overpass": "Zonal Wind 10m (U-Vector)",
    "merra2_v10_overpass": "Meridional Wind 10m (V-Vector)",
    "merra2_v10m_overpass": "Meridional Wind 10m (V-Vector)",
    "merra2_qv2m_overpass": "Specific Humidity 2m (Moisture)",
    "era5_surface_pressure": "Synoptic Surface Pressure",
    "merra2_ps_overpass": "Surface Pressure (MERRA-2)",
    "merra2_rh_overpass": "Relative Humidity (Overpass)",
    "distance_to_center_km": "Radial Distance to Center (km)",
    "modis_aod_ratio_470_550": "AOD Spectral Ratio (470/550 nm)",
    "modis_angstrom_exponent_470_550": "MODIS Angstrom Exponent",
    "centroid_lat": "Latitude Coordinate Gradient",
    "centroid_lon": "Longitude Coordinate Gradient",
    "is_weekend": "Weekend Activity Indicator",
}


# -------------------------------------------------------------
# Data Loading & Caching
# -------------------------------------------------------------
@st.cache_data
def load_model_metrics():
    """Load Random Forest and HistGradientBoosting metrics."""
    rf_path = MODELS_DIR / "rf_station_grouped_metrics.json"
    hgb_path = MODELS_DIR / "hgb_station_grouped_metrics.json"

    rf_data = json.load(open(rf_path, "r", encoding="utf-8")) if rf_path.exists() else None
    hgb_data = json.load(open(hgb_path, "r", encoding="utf-8")) if hgb_path.exists() else None
    return rf_data, hgb_data


@st.cache_data
def load_feature_importance():
    """Load Random Forest feature importances."""
    fi_path = MODELS_DIR / "rf_feature_importance.csv"
    if fi_path.exists():
        return pd.read_csv(fi_path)
    return pd.DataFrame()


@st.cache_data
def load_oof_predictions():
    """Load Out-Of-Fold ground station predictions."""
    rf_oof_path = MODELS_DIR / "rf_oof_predictions.parquet"
    hgb_oof_path = MODELS_DIR / "hgb_oof_predictions.parquet"

    df_rf = pd.read_parquet(rf_oof_path) if rf_oof_path.exists() else pd.DataFrame()
    df_hgb = pd.read_parquet(hgb_oof_path) if hgb_oof_path.exists() else pd.DataFrame()
    return df_rf, df_hgb


@st.cache_data
def load_grid_sample_predictions():
    """Load lightweight grid sample dates for instantaneous map rendering."""
    sample_path = PRED_DIR / "delhi_grid_sample_dates.parquet"
    monthly_path = PRED_DIR / "delhi_grid_monthly_summary.parquet"

    df_samples = pd.read_parquet(sample_path) if sample_path.exists() else pd.DataFrame()
    df_monthly = pd.read_parquet(monthly_path) if monthly_path.exists() else pd.DataFrame()
    return df_samples, df_monthly


@st.cache_data
def load_training_metadata():
    """Load training dataset metadata and stations."""
    train_path = DATA_DIR / "delhi_staml_training_dataset.parquet"
    if train_path.exists():
        df = pd.read_parquet(train_path)
        stations = (
            df.groupby("station_id")
            .agg({
                "station_name": "first",
                "station_latitude": "first",
                "station_longitude": "first",
                "associated_cell_id": "first",
                "station_cv_fold": "first",
                "target_aqi_overpass": ["count", "mean", "min", "max"],
            })
            .reset_index()
        )
        stations.columns = [
            "station_id", "station_name", "latitude", "longitude",
            "associated_cell_id", "fold_id", "observed_days", "mean_aqi", "min_aqi", "max_aqi"
        ]
        return stations
    return pd.DataFrame()


@st.cache_data
def load_manuscript_tables():
    """Load published manuscript CSV tables from outputs/tables/."""
    tables = {}
    for csv_file in TABLES_DIR.glob("*.csv"):
        try:
            tables[csv_file.stem] = pd.read_csv(csv_file)
        except Exception:
            pass
    return tables


@st.cache_data
def load_basemap_uri(style="osm"):
    """Load base64 data URI for offline georeferenced Delhi basemap."""
    filename = "delhi_osm_basemap.png" if style == "osm" else "delhi_carto_basemap.png"
    basemap_path = APP_DIR / "assets" / filename
    if basemap_path.exists():
        with open(basemap_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return None


# -------------------------------------------------------------
# Streamlit UI Configuration
# -------------------------------------------------------------
st.set_page_config(
    page_title="Delhi Air Quality Pattern Classifier — Research Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Scientific Dashboard Aesthetic
st.markdown("""
<style>
/* Modern Academic Research Dashboard Styling */
.metric-card {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 14px 18px;
    text-align: left;
    margin-bottom: 12px;
}
.metric-card-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 4px;
}
.metric-card-val {
    font-size: 1.60rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}
.metric-card-sub {
    font-size: 0.78rem;
    color: #475569;
    margin-top: 4px;
}
.perf-card-rf {
    background-color: #F0FDF4;
    border-left: 5px solid #16A34A;
    border-top: 1px solid #DCFCE7;
    border-right: 1px solid #DCFCE7;
    border-bottom: 1px solid #DCFCE7;
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.perf-card-hgb {
    background-color: #F0F9FF;
    border-left: 5px solid #0284C7;
    border-top: 1px solid #E0F2FE;
    border-right: 1px solid #E0F2FE;
    border-bottom: 1px solid #E0F2FE;
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.perf-card-idw {
    background-color: #FFFBEB;
    border-left: 5px solid #D97706;
    border-top: 1px solid #FEF3C7;
    border-right: 1px solid #FEF3C7;
    border-bottom: 1px solid #FEF3C7;
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.badge-tag {
    display: inline-block;
    padding: 3px 8px;
    font-size: 0.74rem;
    font-weight: 600;
    border-radius: 4px;
    margin-right: 6px;
    margin-bottom: 6px;
}
.badge-blue { background-color: #E0E7FF; color: #3730A3; }
.badge-green { background-color: #DCFCE7; color: #166534; }
.badge-amber { background-color: #FEF3C7; color: #92400E; }
.badge-slate { background-color: #F1F5F9; color: #334155; }
.section-banner {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 18px;
}
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🌫️ Delhi STAML-AQI")
st.sidebar.caption("Spatio-Temporal Air Quality Classification")
st.sidebar.markdown("---")

PAGES = [
    "🏛️ Overview & Study Design",
    "🗺️ Interactive Delhi Pollution Map",
    "📊 Model Performance & Benchmarks",
    "🔍 Feature Attribution & Importance",
    "📡 Ground Observations & Coverage",
]

PAGE_KEYS = {
    "overview": 0,
    "map": 1,
    "benchmarks": 2,
    "features": 3,
    "ground": 4,
}

param_page = st.query_params.get("page", "overview")
default_index = PAGE_KEYS.get(str(param_page).lower(), 0)

page = st.sidebar.radio(
    "Navigation Menu",
    PAGES,
    index=default_index,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size: 0.82rem; color: #475569; line-height: 1.5;">
    <b>Research Repository Provenance:</b><br>
    • <b>Commit SHA:</b> <code>007a286</code> (CP4/CP5 Synced)<br>
    • <b>Master Grid:</b> 3,116 cells (1 km² Sinusoidal)<br>
    • <b>Temporal Span:</b> 365 Days (Full-Year 2023)<br>
    • <b>Ground Network:</b> 38 CPCB/DPCC Monitors<br>
    • <b>Evaluation:</b> 5-Fold Station-Grouped CV<br>
    • <b>Total Inferences:</b> 1,137,340 grid-days
    </div>
    """,
    unsafe_allow_html=True,
)

# Load global cached datasets
rf_metrics, hgb_metrics = load_model_metrics()
df_fi = load_feature_importance()
df_rf_oof, df_hgb_oof = load_oof_predictions()
df_grid_samples, df_grid_monthly = load_grid_sample_predictions()
df_stations = load_training_metadata()
tables_dict = load_manuscript_tables()


# =============================================================
# PAGE 1: OVERVIEW & STUDY DESIGN
# =============================================================
if page == "🏛️ Overview & Study Design":
    st.title("🏛️ Delhi NCT Spatio-Temporal Air Quality Pattern Classifier")
    st.markdown(
        """
        <div style="margin-bottom: 12px;">
            <span class="badge-tag badge-blue">CPCB NAQI Standards</span>
            <span class="badge-tag badge-green">1 km² Spatial Resolution</span>
            <span class="badge-tag badge-amber">Full-Year 2023 Temporal Support</span>
            <span class="badge-tag badge-slate">5-Fold Station-Grouped CV</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Multi-Modal Satellite Attribution, Reanalysis Meteorology, and Machine Learning")

    # The 98.8% Monitoring Void Problem Statement
    st.markdown(
        """
        <div class="section-banner">
            <h4 style="margin-top:0; color: #0F172A;">🚨 The Urban Monitoring Void Problem</h4>
            <p style="margin-bottom: 0; color: #334155; font-size: 0.95rem; line-height: 1.6;">
            The National Capital Territory (NCT) of Delhi spans <b>1,483 km²</b>, divided into <b>3,116 continuous 1 km × 1 km master grid cells</b>.
            However, continuous regulatory ambient air monitoring is physically restricted to just <b>37 occupied grid cells</b>
            (housing 38 physical CPCB/DPCC monitoring stations, with Pusa collocated).
            Consequently, <b>3,079 grid cells — 98.81% of Delhi's territory — possess zero direct ground monitoring infrastructure</b>.
            Simple spatial interpolation (such as IDW) fails across complex urban topography because it over-predicts the dominant moderate class
            and misses localized extreme pollution episodes. This research establishes a rigorous spatio-temporal machine learning framework
            integrating NASA MODIS satellite aerosols, ESA Sentinel-5P tropospheric NO₂, and NASA MERRA-2 atmospheric dynamics to classify daily
            air pollution patterns across 100% of the territory.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Core Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Master Grid Cells</div>
            <div class="metric-card-val">3,116</div>
            <div class="metric-card-sub">1 km² Sinusoidal Resolution</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Temporal Support</div>
            <div class="metric-card-val">365 Days</div>
            <div class="metric-card-sub">Full-Year 2023 (100% Complete)</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Ground Training Pairs</div>
            <div class="metric-card-val">12,203</div>
            <div class="metric-card-sub">38 CPCB/DPCC Ground Stations</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-card-label">Total Territory Inferences</div>
            <div class="metric-card-val">1,137,340</div>
            <div class="metric-card-sub">3,116 cells × 365 days</div>
        </div>
        """, unsafe_allow_html=True)

    # Core Study Design Matrix
    st.markdown("### 📋 Study Design Matrix")
    study_design_df = pd.DataFrame([
        {"Dimension": "Spatial Domain", "Specification": "National Capital Territory of Delhi (28.40°N–28.88°N, 76.84°E–77.35°E)"},
        {"Dimension": "Spatial Resolution", "Specification": "1 km × 1 km Sinusoidal Equal-Area Master Grid (3,116 total cells; 1,897 NCT interior + 1,219 5km buffer)"},
        {"Dimension": "Temporal Scope", "Specification": "2023-01-01 to 2023-12-31 (365 continuous calendar days)"},
        {"Dimension": "Target Definition", "Specification": "CPCB National Air Quality Index (NAQI) 6 discrete classes evaluated at Terra/Aqua overpass window (10:30–13:30 IST)"},
        {"Dimension": "Predictor Matrix", "Specification": "46 canonical features: MODIS MAIAC AOD, Sentinel-5P NO2, MERRA-2 meteorological dynamics, ERA5 synoptics, calendar harmonics"},
        {"Dimension": "Evaluation Protocol", "Specification": "5-Fold Station-Grouped Cross-Validation (38 stations, collocated pairs locked into identical folds)"},
        {"Dimension": "Spatial Diagnostics", "Specification": "5 Spatial Geographic Blocks & 5km/10km Buffered Holdouts (Protocols B & C)"},
    ])
    st.dataframe(study_design_df, hide_index=True, use_container_width=True)

    # Protocol A Performance Summary Cards
    st.markdown("### 🏆 Actual Verified Out-Of-Fold Model Performance (Protocol A)")
    col_rf, col_hgb, col_idw = st.columns(3)

    with col_rf:
        st.markdown("""
        <div class="perf-card-rf">
            <h4 style="margin-top:0; color: #166534;">🌲 Random Forest Classifier</h4>
            <div style="font-size: 0.90rem; color: #15803D; line-height: 1.6;">
            • <b>Overall Accuracy:</b> 65.47% (7,989 / 12,203)<br>
            • <b>Balanced Accuracy:</b> 62.91%<br>
            • <b>Macro F1-Score:</b> 0.6066<br>
            • <b>Weighted F1-Score:</b> 0.6607<br>
            • <b>Severe Event Recall:</b> <b>78.50%</b> (679 / 865)<br>
            • <b>Severe Event F1:</b> 0.7437<br>
            • <b>Adjacent Error Rate:</b> 95.74% (Off-by-one shifts)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_hgb:
        st.markdown("""
        <div class="perf-card-hgb">
            <h4 style="margin-top:0; color: #0369A1;">⚡ HistGradientBoosting (LightGBM-Equiv)</h4>
            <div style="font-size: 0.90rem; color: #0284C7; line-height: 1.6;">
            • <b>Overall Accuracy:</b> 65.33% (7,972 / 12,203)<br>
            • <b>Balanced Accuracy:</b> 60.80%<br>
            • <b>Macro F1-Score:</b> 0.6003<br>
            • <b>Weighted F1-Score:</b> 0.6568<br>
            • <b>Severe Event Recall:</b> 71.21% (616 / 865)<br>
            • <b>Severe Event F1:</b> 0.7184<br>
            • <b>Missingness Handling:</b> Native histogram binning
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_idw:
        st.markdown("""
        <div class="perf-card-idw">
            <h4 style="margin-top:0; color: #B45309;">📍 IDW Spatial Interpolation Baseline</h4>
            <div style="font-size: 0.90rem; color: #D97706; line-height: 1.6;">
            • <b>Overall Accuracy:</b> 66.34% (Majority-class bias)<br>
            • <b>Balanced Accuracy:</b> 54.79% (<b>-8.12% vs RF</b>)<br>
            • <b>Macro F1-Score:</b> 0.5702 (<b>-0.0364 vs RF</b>)<br>
            • <b>Weighted F1-Score:</b> 0.6572<br>
            • <b>Severe Event Recall:</b> 60.12% (<b>-18.38% vs RF</b>)<br>
            • <b>Severe Event F1:</b> 0.6210 (<b>-0.1227 vs RF</b>)<br>
            • <b>Fundamental Defect:</b> Misses extreme smog peaks
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "💡 **Critical Scientific Takeaway:** While IDW achieves slightly higher raw accuracy (66.34% vs 65.47%) "
        "by over-predicting the dominant 'Moderate' category (42.87% of ground observations), Random Forest outperforms "
        "IDW by **+8.12 percentage points in Balanced Accuracy (62.91% vs 54.79%)** and **+18.38 percentage points in Severe Event Recall (78.50% vs 60.12%)**. "
        "For public health warning systems, early detection of hazardous Severe episodes is the paramount operational objective."
    )

    # Table 2: Class Support & Distribution Comparison
    st.markdown("### 📊 Class Support & Distribution Comparison (Table 2)")
    if "table2_class_support_distribution" in tables_dict:
        t2 = tables_dict["table2_class_support_distribution"]
        st.dataframe(t2, hide_index=True, use_container_width=True)
        st.caption(
            "Note: The Random Forest full-grid distribution mirrors authentic ground observations closely (e.g. 7.00% predicted Severe vs 7.09% observed Severe), "
            "confirming that the spatial model does not distort Delhi's regional air pollution profile."
        )

    # Multi-Modal Data Inventory (Table 1)
    st.markdown("### 🛰️ Multi-Modal Satellite & Atmospheric Inventory (Table 1)")
    if "table1_dataset_inventory" in tables_dict:
        t1 = tables_dict["table1_dataset_inventory"]
        st.dataframe(t1, hide_index=True, use_container_width=True)

    # Scientific Guardrails & Methodology
    st.markdown("---")
    st.markdown("### 🔬 Methodological Guardrails")
    with st.expander("1. Strict Target Isolation (X/y Separation)", expanded=True):
        st.markdown("""
        All 46 canonical predictor features contain **zero ground target measurements, zero station identifiers, and zero spatial interpolation outputs**.
        The feature matrix consists exclusively of physical satellite columns (MODIS MAIAC AOD, Sentinel-5P NO2), atmospheric reanalysis fields
        (MERRA-2 PBLH, wind vectors, thermodynamics), synoptic pressure (ERA5), and spatiotemporal coordinates.
        """)
    with st.expander("2. Station-Grouped Cross-Validation & Collocation Lock", expanded=True):
        st.markdown("""
        To simulate true spatial inference over unmonitored grid cells, validation is conducted via **5-Fold Station-Grouped CV**.
        Entire physical monitoring stations are held out simultaneously. Furthermore, physically collocated stations (e.g., Pusa DPCC and Pusa IMD in Fold 4;
        Lodhi Road IITM and Lodhi Road IMD in Fold 2) are mathematically locked into identical folds to eliminate intra-facility spatial leakage.
        """)
    with st.expander("3. Zero Synthetic Imputation in Frozen Datasets", expanded=True):
        st.markdown(r"""
        No synthetic imputation values exist in the frozen feature datasets. Features preserve native satellite missingness (e.g., cloudy days).
        Imputation transformers are strictly fitted inside training fold pipelines ($\text{cv} \ne k$) to eliminate transductive data snooping.
        """)

    # Transparent Scientific Limitations
    st.markdown("### ⚠️ Transparent Scientific Limitations & Operational Boundaries")
    st.markdown("""
    1. **Satellite Cloud Obscuration:** Optical sensors (MODIS MAIAC) cannot retrieve Aerosol Optical Depth through cloud cover or dense fog.
       During monsoon overcast days and dense winter fog episodes, the model relies predominantly on reanalysis meteorology and spatial priors.
    2. **Unmonitored Localized Microenvironments:** The 1 km² grid resolution captures regional and neighborhood-scale pollution gradients.
       However, hyper-local microenvironments (e.g., individual street canyons, immediate roadside exhaust within 10 meters) cannot be resolved.
    3. **Discrete Classification Boundaries:** Predictions are classified into 6 discrete CPCB NAQI classes rather than continuous AQI values.
       While 95.74% of errors are adjacent off-by-one transitions (e.g., Moderate predicted as Poor), boundary cases near class thresholds represent intrinsic discretization variance.
    4. **Single-Year Scope (2023):** The model is trained and validated on the full calendar year 2023. Long-term decadal trend projections require multi-year retraining.
    """)


# =============================================================
# PAGE 2: INTERACTIVE DELHI POLLUTION MAP
# =============================================================
elif page == "🗺️ Interactive Delhi Pollution Map":
    st.title("🗺️ Interactive Delhi NCT Spatio-Temporal Pollution Map")
    st.markdown("""
    Explore 1 km master-grid pollution class predictions generated across the National Capital Territory of Delhi.
    Unmonitored grid cells are explicitly identified as **MODEL INFERENCES (Spatio-Temporal ML)**, visually separate
    from authentic **CPCB/DPCC GROUND OBSERVATIONS**.
    """)

    # Query Parameter parsing for test automation & URL sharing
    param_model = st.query_params.get("model", "rf")
    default_model_idx = 0 if "rf" in str(param_model).lower() or "forest" in str(param_model).lower() else 1

    date_options = {
        "2023-01-15 (Winter Severe Smog Episode)": "2023-01-15",
        "2023-04-15 (Pre-Monsoon Dust & Moderate AQI)": "2023-04-15",
        "2023-07-15 (Monsoon Clean Washout Event)": "2023-07-15",
        "2023-11-05 (Post-Monsoon Agricultural Stubble Peak)": "2023-11-05",
    }
    param_date = str(st.query_params.get("date", "2023-01-15"))
    date_vals = list(date_options.values())
    default_date_idx = date_vals.index(param_date) if param_date in date_vals else 0

    param_base = str(st.query_params.get("basemap", "osm")).lower()
    default_base_idx = 1 if "carto" in param_base else (2 if "blank" in param_base or "none" in param_base else 0)

    # Interactive Control Deck
    with st.container():
        st.markdown("#### 🎛️ Map Controls & Layer Filters")
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
        with col_ctrl1:
            selected_model = st.selectbox("Machine Learning Model", ["Random Forest", "HistGradientBoosting"], index=default_model_idx)
        with col_ctrl2:
            selected_date_label = st.selectbox("Representative Date & Regime", list(date_options.keys()), index=default_date_idx)
            selected_date = date_options[selected_date_label]
        with col_ctrl3:
            cat_filter = st.multiselect("CPCB NAQI Categories", AQI_ORDER, default=AQI_ORDER)

        col_map1, col_map2, col_map3, col_map4 = st.columns(4)
        with col_map1:
            basemap_choice = st.selectbox(
                "Basemap Style",
                ["OpenStreetMap (Streets & Rivers)", "Carto Positron (Clean Light)", "None (Minimalist Blank)"],
                index=default_base_idx,
            )
        with col_map2:
            show_landmarks = st.checkbox("Delhi Landmarks (11 Key Hubs)", value=True)
        with col_map3:
            show_stations = st.checkbox("CPCB Ground Monitors (38 Stations)", value=True)
        with col_map4:
            show_boundary = st.checkbox("NCT Administrative Boundary", value=True)

    # Process grid data
    pred_col = "rf_predicted_category" if selected_model == "Random Forest" else "hgb_predicted_category"

    if not df_grid_samples.empty:
        grid_day = df_grid_samples[df_grid_samples["date"] == selected_date].copy()
        if cat_filter:
            grid_day = grid_day[grid_day[pred_col].isin(cat_filter)]

        total_cells = len(grid_day)
        dom_cat = grid_day[pred_col].mode().iloc[0] if not grid_day.empty else "N/A"
        dom_pct = (grid_day[pred_col] == dom_cat).mean() * 100 if not grid_day.empty else 0.0

        # Confidence and Agreement from Table 10
        t10 = tables_dict.get("table10_model_disagreement_and_confidence", pd.DataFrame())
        mean_conf_str = "N/A"
        spatial_agree_str = "N/A"
        regime_title = "Selected Regime"
        if not t10.empty:
            match_row = t10[t10["date"] == selected_date]
            if not match_row.empty:
                mean_conf_str = f"{match_row['mean_rf_confidence'].iloc[0] * 100:.1f}%"
                spatial_agree_str = f"{match_row['rf_hgb_spatial_agreement_pct'].iloc[0]:.2f}%"
                regime_title = match_row["benchmark_regime"].iloc[0]

        # Real-Time Telemetry Deck
        st.markdown("---")
        tel1, tel2, tel3, tel4 = st.columns(4)
        with tel1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Active Master Cells</div>
                <div class="metric-card-val">{total_cells:,} / 3,116</div>
                <div class="metric-card-sub">Coverage: {total_cells / 3116 * 100:.1f}% of Territory</div>
            </div>
            """, unsafe_allow_html=True)
        with tel2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Dominant Prediction</div>
                <div class="metric-card-val">{dom_cat}</div>
                <div class="metric-card-sub">{dom_pct:.1f}% of Active Territory</div>
            </div>
            """, unsafe_allow_html=True)
        with tel3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Mean RF Confidence</div>
                <div class="metric-card-val">{mean_conf_str}</div>
                <div class="metric-card-sub">Regime: {regime_title}</div>
            </div>
            """, unsafe_allow_html=True)
        with tel4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">RF / HGB Spatial Agreement</div>
                <div class="metric-card-val">{spatial_agree_str}</div>
                <div class="metric-card-sub">Spatial Convergence Metric</div>
            </div>
            """, unsafe_allow_html=True)

        # Plotly Geospatial Map Figure
        fig = go.Figure()

        # 1. Prediction Grid Cells (Translucent CPCB NAQI Colored Squares)
        for cat in AQI_ORDER:
            if cat in cat_filter:
                sub = grid_day[grid_day[pred_col] == cat]
                if not sub.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=sub["centroid_lon"],
                            y=sub["centroid_lat"],
                            mode="markers",
                            marker=dict(size=7.5, color=AQI_COLORS[cat], opacity=0.68, symbol="square"),
                            name=f"Predicted {cat}",
                            hovertext=sub["cell_id"],
                            hovertemplate=(
                                "<b>Master Cell:</b> %{hovertext}<br>"
                                "<b>Latitude:</b> %{y:.4f}°N<br>"
                                "<b>Longitude:</b> %{x:.4f}°E<br>"
                                "<b>Type:</b> MODEL_INFERENCE (Spatio-Temporal ML)<br>"
                                f"<b>Predicted Class:</b> {cat}<extra></extra>"
                            ),
                        )
                    )

        # 2. Delhi NCT Official Vector Administrative Perimeter
        if show_boundary and GEOJSON_PATH.exists():
            with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
                delhi_gj = json.load(f)
            for feat in delhi_gj.get("features", []):
                coords = feat["geometry"]["coordinates"]
                for ring in coords:
                    poly = ring if not isinstance(ring[0][0], list) else ring[0]
                    bx = [pt[0] for pt in poly]
                    by = [pt[1] for pt in poly]
                    fig.add_trace(
                        go.Scatter(
                            x=bx,
                            y=by,
                            mode="lines",
                            line=dict(color="#0F172A", width=2.5),
                            name="Delhi NCT Boundary",
                            hoverinfo="skip",
                        )
                    )

        # 3. Recognizable Delhi Localities & Landmarks
        if show_landmarks:
            df_lm = pd.DataFrame(DELHI_LANDMARKS)
            fig.add_trace(
                go.Scatter(
                    x=df_lm["lon"],
                    y=df_lm["lat"],
                    mode="markers+text",
                    marker=dict(size=12, color="#1E3A8A", symbol="circle", line=dict(color="#FFFFFF", width=2)),
                    text=df_lm["name"],
                    textposition=df_lm["textposition"],
                    textfont=dict(size=11, color="#0F172A", family="Arial Black, sans-serif"),
                    name="Delhi Landmarks",
                    customdata=df_lm[["name", "desc"]].values,
                    hovertemplate=(
                        "<b>Locality / Landmark:</b> %{customdata[0]}<br>"
                        "<b>Description:</b> %{customdata[1]}<br>"
                        "<b>Coordinates:</b> %{y:.4f}°N, %{x:.4f}°E<extra></extra>"
                    ),
                )
            )

        # 4. Authentic CPCB Ground Monitors (High-contrast diamond pins, tooltips only)
        if show_stations and not df_rf_oof.empty:
            st_day = df_rf_oof[df_rf_oof["date"] == selected_date]
            if not st_day.empty and not df_stations.empty:
                st_merged = st_day.merge(df_stations[["station_id", "latitude", "longitude"]], on="station_id", how="left")
                fig.add_trace(
                    go.Scatter(
                        x=st_merged["longitude"],
                        y=st_merged["latitude"],
                        mode="markers",
                        name="CPCB Ground Monitors",
                        marker=dict(size=14, color="#000000", symbol="diamond", line=dict(color="#FFFFFF", width=2.5)),
                        customdata=st_merged[[
                            "station_name", "station_id", "target_aqi_overpass", "target_aqi_overpass_category"
                        ]].values,
                        hovertemplate=(
                            "<b>Ground Monitor:</b> %{customdata[0]}<br>"
                            "<b>Station ID:</b> %{customdata[1]}<br>"
                            "<b>Measurement Type:</b> AUTHENTIC GROUND MEASUREMENT<br>"
                            "<b>Overpass Ground AQI:</b> %{customdata[2]}<br>"
                            "<b>True Observed Class:</b> %{customdata[3]}<br>"
                            "<b>Coordinates:</b> %{y:.4f}°N, %{x:.4f}°E<extra></extra>"
                        ),
                    )
                )

        # 5. Georeferenced Basemap Background
        images_list = []
        if basemap_choice != "None (Minimalist Blank)":
            style_key = "osm" if "OpenStreetMap" in basemap_choice else "carto"
            b_uri = load_basemap_uri(style_key)
            if b_uri:
                images_list.append(
                    dict(
                        source=b_uri,
                        xref="x",
                        yref="y",
                        x=76.81640625,
                        y=28.92163128,
                        sizex=0.703125,
                        sizey=0.617260,
                        sizing="stretch",
                        opacity=0.60 if style_key == "osm" else 0.75,
                        layer="below",
                    )
                )

        fig.update_layout(
            images=images_list,
            xaxis=dict(range=[76.82, 77.36], title="Longitude (°E)", constrain="domain"),
            yaxis=dict(range=[28.38, 28.90], title="Latitude (°N)", scaleanchor="x", scaleratio=1),
            width=1150,
            height=780,
            template="plotly_white",
            margin=dict(l=40, r=40, t=50, b=40),
            title=f"Delhi NCT 1 km Spatio-Temporal Grid Predictions — {selected_date} ({selected_model})",
            legend_title_text="Legend",
        )

        st.plotly_chart(fig, use_container_width=True)

        # Cartographic Interpretation Guide
        st.caption(
            "🗺️ **Cartographic Map Legend & Interpretation Guide:**<br>"
            "• **Translucent Colored Squares (Opacity 68%):** 1 km Master Grid Inferences (3,116 cells). Delhi arterial roads, Ring Road, and Yamuna River remain clearly visible beneath.<br>"
            "• **Black Diamonds with White Outline:** Authentic CPCB/DPCC Ground Monitoring Stations (38 physical monitors). Hover for exact ground measurements. Permanent overlapping text removed.<br>"
            "• **Navy Blue Landmark Pins with Labels:** Verified reference localities (Connaught Place, India Gate, Rohini, Dwarka, Anand Vihar, Okhla, Wazirpur, IGI Airport, Chandni Chowk, Jahangirpuri, Pusa).<br>"
            "• **Dark Boundary Outline:** Official National Capital Territory (NCT) of Delhi administrative vector perimeter.<br>"
            "• **Underlying Basemap:** Offline georeferenced cartographic tiles (OpenStreetMap / Carto Positron).",
            unsafe_allow_html=True,
        )

        # Expandable Table 10 Reference
        if not t10.empty:
            with st.expander("🔬 View Model Disagreement & Confidence across All 4 Benchmark Regimes (Table 10)"):
                st.dataframe(t10, hide_index=True, use_container_width=True)
    else:
        st.warning("Prediction summary parquet not found. Please ensure delhi_grid_sample_dates.parquet is present.")


# =============================================================
# PAGE 3: MODEL PERFORMANCE & BENCHMARKS
# =============================================================
elif page == "📊 Model Performance & Benchmarks":
    st.title("📊 Model Performance, Confusion Matrices & Benchmark Comparison")
    st.markdown("""
    Rigorous evaluation across **12,203 authentic ground station observations** in Delhi NCT for 2023.
    Evaluations include Protocol A (5-Fold Station-Grouped CV), Protocol B (5 Spatial Blocks), and Protocol C (Buffered Holdouts).
    """)

    # 1. Canonical Station-Grouped Evaluation (Table 3)
    st.subheader("1. Canonical Model vs Baseline Comparison (Table 3)")
    if "table3_station_grouped_evaluation" in tables_dict:
        t3 = tables_dict["table3_station_grouped_evaluation"]
        st.dataframe(t3, hide_index=True, use_container_width=True)

    # 2. Interactive Grouped Bar Chart Comparing RF, HGB, and IDW
    st.markdown("### 📈 Multi-Metric Comparative Performance")
    comp_data = pd.DataFrame([
        {"Model": "Random Forest", "Metric": "Overall Accuracy (%)", "Score": 65.47},
        {"Model": "Random Forest", "Metric": "Balanced Accuracy (%)", "Score": 62.91},
        {"Model": "Random Forest", "Metric": "Macro F1-Score (×100)", "Score": 60.66},
        {"Model": "Random Forest", "Metric": "Severe Event Recall (%)", "Score": 78.50},

        {"Model": "HistGradientBoosting", "Metric": "Overall Accuracy (%)", "Score": 65.33},
        {"Model": "HistGradientBoosting", "Metric": "Balanced Accuracy (%)", "Score": 60.80},
        {"Model": "HistGradientBoosting", "Metric": "Macro F1-Score (×100)", "Score": 60.03},
        {"Model": "HistGradientBoosting", "Metric": "Severe Event Recall (%)", "Score": 71.21},

        {"Model": "IDW Spatial Baseline", "Metric": "Overall Accuracy (%)", "Score": 66.34},
        {"Model": "IDW Spatial Baseline", "Metric": "Balanced Accuracy (%)", "Score": 54.79},
        {"Model": "IDW Spatial Baseline", "Metric": "Macro F1-Score (×100)", "Score": 57.02},
        {"Model": "IDW Spatial Baseline", "Metric": "Severe Event Recall (%)", "Score": 60.12},
    ])

    fig_comp = px.bar(
        comp_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text="Score",
        color_discrete_map={
            "Random Forest": "#16A34A",
            "HistGradientBoosting": "#0284C7",
            "IDW Spatial Baseline": "#D97706",
        },
        title="Protocol A Out-Of-Fold Benchmark Comparison (N = 12,203)",
    )
    fig_comp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_comp.update_layout(
        yaxis=dict(range=[40, 85], title="Score (%)"),
        xaxis=dict(title=""),
        template="plotly_white",
        height=450,
        legend_title_text="Model / Method",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    st.info(
        "💡 **Key Observation:** IDW achieves 66.34% accuracy by overpredicting Moderate class. "
        "However, Random Forest achieves **62.91% Balanced Accuracy (+8.12% vs IDW)** and **78.50% Severe Recall (+18.38% vs IDW)**, "
        "substantiating that spatio-temporal ML significantly improves hazardous pollution detection."
    )

    # 3. Spatial & Buffered Cross-Validation (Table 4)
    st.markdown("---")
    st.subheader("2. Spatial Block & Buffered Holdout Evaluation (Table 4)")
    if "table4_spatial_and_buffered_evaluation" in tables_dict:
        t4 = tables_dict["table4_spatial_and_buffered_evaluation"]
        agg_choice = st.radio(
            "Select Evaluation Aggregation Method",
            ["Block Macro-Average (Equal Block Weight)", "Global Micro-Pooled (Sample Weighted)"],
            horizontal=True,
        )
        filtered_t4 = t4[t4["aggregation"] == agg_choice]
        st.dataframe(filtered_t4, hide_index=True, use_container_width=True)
        st.caption(
            "Note: Block Macro-Average gives equal weight to each of the 5 spatial blocks; Global Micro-Pooled aggregates all 12,203 samples across blocks. "
            "Both aggregations confirm RF maintains superior balanced accuracy and severe event recall across spatial buffers."
        )

    # 4. Out-Of-Fold Multiclass Confusion Matrix
    st.markdown("---")
    st.subheader("3. Out-Of-Fold Multiclass Confusion Matrix")

    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        selected_cm_model = st.radio("Select Model", ["Random Forest", "HistGradientBoosting"], horizontal=True)
    with col_cm2:
        cm_norm_choice = st.radio("Display Representation", ["Raw Sample Counts (N=12,203)", "Recall-Normalized (%)"], horizontal=True)

    target_data = rf_metrics if selected_cm_model == "Random Forest" else hgb_metrics

    if target_data and "overall_oof_metrics" in target_data:
        cm_raw = np.array(target_data["overall_oof_metrics"]["confusion_matrix"])
        labels = AQI_ORDER

        if "Normalized" in cm_norm_choice:
            row_sums = cm_raw.sum(axis=1, keepdims=True)
            cm_display = np.round((cm_raw / row_sums) * 100, 1)
            text_template = "%{z:.1f}%"
            cbar_title = "Recall %"
        else:
            cm_display = cm_raw
            text_template = "%{z:,}"
            cbar_title = "Count"

        fig_cm = px.imshow(
            cm_display,
            x=labels,
            y=labels,
            color_continuous_scale="Viridis",
            text_auto=True,
            labels=dict(x="Predicted NAQI Class", y="Actual CPCB Ground Class", color=cbar_title),
            title=f"Out-Of-Fold Confusion Matrix — {selected_cm_model} ({cm_norm_choice})",
        )
        fig_cm.update_layout(width=750, height=550, template="plotly_white")
        st.plotly_chart(fig_cm, use_container_width=True)

    # 5. Classwise Error Metrics & Error Geometry (Table 6)
    st.markdown("---")
    st.subheader("4. Classwise Error Metrics & Error Geometry (Table 6)")
    if "table6_classwise_error_metrics" in tables_dict:
        t6 = tables_dict["table6_classwise_error_metrics"]
        st.dataframe(t6, hide_index=True, use_container_width=True)
        st.success(
            "📐 **Error Geometry Verification:** Over **93% of all model misclassifications are strictly adjacent** "
            "(off-by-one class transitions between contiguous NAQI categories, e.g., Moderate predicted as Poor). "
            "Distant errors (>1 category shift) remain under 7% across all classes, confirming high ordinal calibration."
        )

    # 6. Seasonal Performance & Atmospheric Regimes (Table 7)
    st.markdown("---")
    st.subheader("5. Seasonal Error Metrics & Atmospheric Regimes (Table 7)")
    if "table7_seasonal_error_metrics" in tables_dict:
        t7 = tables_dict["table7_seasonal_error_metrics"]
        st.dataframe(t7, hide_index=True, use_container_width=True)
        st.caption(
            "Severe event recall reaches its maximum during Post-Monsoon (79.90%) and Winter (75.86%), "
            "the critical public health window characterized by shallow boundary layer inversions and agricultural burning plumes."
        )


# =============================================================
# PAGE 4: FEATURE ATTRIBUTION & IMPORTANCE
# =============================================================
elif page == "🔍 Feature Attribution & Importance":
    st.title("🔍 Feature Attribution & Atmospheric Dynamics")
    st.markdown("""
    Identification and attribution of the primary physical mechanisms driving air quality pattern classification
    across Delhi NCT from the trained **Random Forest** model.
    """)

    # Non-Causal Epistemological Disclaimer
    st.warning(
        "⚖️ **Scientific Disclaimer on Attribution vs. Causation:** Feature importance metrics (Permutation Importance & Gini Impurity) "
        "indicate predictive association and statistical utility within the multi-modal machine learning model. "
        "They do not establish direct counterfactual causality or policy-intervention outcomes."
    )

    # Load Table 8
    t8 = tables_dict.get("table8_feature_importance", pd.DataFrame())

    if not t8.empty:
        col_f1, col_f2 = st.columns([2, 1])
        with col_f2:
            fi_metric_choice = st.radio("Importance Metric", ["Permutation Importance (Mean)", "Gini Impurity Importance"], horizontal=True)

        metric_col = "permutation_importance_mean" if "Permutation" in fi_metric_choice else "gini_importance_rf"

        # Format plot dataframe
        plot_df = t8.sort_values(metric_col, ascending=True).copy()
        plot_df["display_name"] = plot_df["feature_name"].map(FEATURE_NAME_MAP).fillna(plot_df["feature_name"])

        fig_fi = px.bar(
            plot_df,
            x=metric_col,
            y="display_name",
            color="feature_group",
            orientation="h",
            title=f"Top Influential Predictors by Physical Domain ({fi_metric_choice})",
            labels={metric_col: fi_metric_choice, "display_name": "Physical Predictor", "feature_group": "Domain"},
            template="plotly_white",
        )
        fig_fi.update_layout(height=580, legend_title_text="Physical Domain", margin=dict(l=10, r=20, t=40, b=30))
        st.plotly_chart(fig_fi, use_container_width=True)

        # 3 Atmospheric Mechanism Deep-Dive Cards
        st.markdown("### 🌪️ Primary Physical Attribution Drivers")
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.markdown("""
            <div class="academic-card">
                <h5 style="color: #0F172A; margin-top:0;">1. Atmospheric Ventilation Capacity</h5>
                <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                <b>Boundary Layer Height (PBLH)</b> and <b>Ventilation Index (PBLH × Wind)</b> represent the single strongest physical driver.
                Nocturnal and winter shallow thermal inversions (&lt;250 m) compress the vertical mixing volume, trapping urban emissions near surface level.
                </p>
            </div>
            """, unsafe_allow_html=True)
        with col_d2:
            st.markdown("""
            <div class="academic-card">
                <h5 style="color: #0F172A; margin-top:0;">2. Satellite Optical Telemetry</h5>
                <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                <b>NASA MODIS MAIAC AOD (550 nm)</b> and <b>Sentinel-5P NO₂ Column</b> provide high-resolution column optical thickness and traffic combustion proxies.
                Spectral ratio (470/550 nm) aids in discriminating fine biomass smoke from coarse regional dust.
                </p>
            </div>
            """, unsafe_allow_html=True)
        with col_d3:
            st.markdown("""
            <div class="academic-card">
                <h5 style="color: #0F172A; margin-top:0;">3. Thermal Dynamics & Seasonality</h5>
                <p style="font-size: 0.85rem; color: #475569; line-height: 1.5;">
                <b>Surface Temperature (2m)</b> and <b>Calendar Harmonics (cos/sin DOY)</b> capture broad synoptic seasonal transitions,
                distinguishing intense convective summer scavenging from anticyclonic post-monsoon stagnation.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Table 8 Publication Table
        st.markdown("### 📋 Canonical Feature Attribution Catalog (Table 8)")
        st.dataframe(t8, hide_index=True, use_container_width=True)

        # Expandable 46-feature catalog
        if not df_fi.empty:
            with st.expander("🔬 View Complete 46-Feature Catalog & Raw Gini Importances"):
                df_fi_display = df_fi.copy()
                df_fi_display["descriptive_name"] = df_fi_display["feature"].map(FEATURE_NAME_MAP).fillna(df_fi_display["feature"])
                st.dataframe(df_fi_display, hide_index=True, use_container_width=True)
    else:
        st.warning("Feature importance table not found.")


# =============================================================
# PAGE 5: GROUND OBSERVATIONS & COVERAGE
# =============================================================
elif page == "📡 Ground Observations & Coverage":
    st.title("📡 CPCB/DPCC Ground Monitoring Network Analysis")
    st.markdown("""
    Detailed spatial and statistical analysis of the **38 continuous ambient air quality monitoring stations**
    operated by CPCB, DPCC, IMD, and IITM across Delhi NCT used to train and cross-validate the models.
    """)

    if not df_stations.empty:
        # Spatial Monitoring Void Analysis
        st.markdown(
            """
            <div class="section-banner">
                <h4 style="margin-top:0; color: #0F172A;">📡 Spatial Coverage & Station Clustering</h4>
                <p style="margin-bottom: 0; color: #334155; font-size: 0.95rem; line-height: 1.6;">
                Continuous monitoring stations in Delhi are heavily clustered in central and southern municipal zones,
                leaving broad agricultural and suburban peripheries in North-West (Narela, Bawana) and South-West (Najafgarh, Dwarka)
                sparsely monitored. Only <b>37 of 3,116 1km master grid cells (1.19%)</b> possess physical monitors.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        with col_s1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">Physical Monitors</div>
                <div class="metric-card-val">{len(df_stations)}</div>
                <div class="metric-card-sub">CPCB / DPCC / IMD / IITM</div>
            </div>
            """, unsafe_allow_html=True)
        with col_s2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-card-label">Grid Cells Occupied</div>
                <div class="metric-card-val">37 cells</div>
                <div class="metric-card-sub">1 collocated pair (Pusa)</div>
            </div>
            """, unsafe_allow_html=True)
        with col_s3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-card-label">Territory Unmonitored</div>
                <div class="metric-card-val">98.81%</div>
                <div class="metric-card-sub">3,079 of 3,116 cells</div>
            </div>
            """, unsafe_allow_html=True)
        with col_s4:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-card-label">Total Station-Days</div>
                <div class="metric-card-val">12,203</div>
                <div class="metric-card-sub">Full-Year 2023 Valid Days</div>
            </div>
            """, unsafe_allow_html=True)

        # Station Rankings: Hotspots vs Enclaves
        st.markdown("### 🏆 Station Rankings: Industrial Hotspots vs Reference Enclaves")
        col_rank1, col_rank2 = st.columns(2)

        top_hotspots = df_stations.sort_values("mean_aqi", ascending=False).head(5)
        top_enclaves = df_stations.sort_values("mean_aqi", ascending=True).head(5)

        with col_rank1:
            st.markdown("""
            <div class="academic-card" style="border-left: 4px solid #DC2626;">
                <h5 style="color: #991B1B; margin-top:0;">🔥 Top 5 Industrial & Traffic Hotspots</h5>
            """, unsafe_allow_html=True)
            for _, r in top_hotspots.iterrows():
                st.markdown(f"• **{r['station_name']}:** Mean AQI **{r['mean_aqi']:.1f}** ({r['observed_days']} days)")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_rank2:
            st.markdown("""
            <div class="academic-card" style="border-left: 4px solid #16A34A;">
                <h5 style="color: #166534; margin-top:0;">🍃 Top 5 Cleaner / Reference Enclaves</h5>
            """, unsafe_allow_html=True)
            for _, r in top_enclaves.iterrows():
                st.markdown(f"• **{r['station_name']}:** Mean AQI **{r['mean_aqi']:.1f}** ({r['observed_days']} days)")
            st.markdown("</div>", unsafe_allow_html=True)

        # Comparative Station Bar Chart
        st.markdown("### 📊 Mean Observed AQI across All 38 Monitoring Stations")
        df_stations_sorted = df_stations.sort_values("mean_aqi", ascending=True).copy()

        def get_aqi_color(val):
            if val <= 50: return AQI_COLORS["Good"]
            elif val <= 100: return AQI_COLORS["Satisfactory"]
            elif val <= 200: return AQI_COLORS["Moderate"]
            elif val <= 300: return AQI_COLORS["Poor"]
            elif val <= 400: return AQI_COLORS["Very Poor"]
            else: return AQI_COLORS["Severe"]

        df_stations_sorted["color"] = df_stations_sorted["mean_aqi"].apply(get_aqi_color)

        fig_stations = px.bar(
            df_stations_sorted,
            x="mean_aqi",
            y="station_name",
            orientation="h",
            title="Annual Mean Observed AQI by Continuous Monitoring Station (2023)",
            labels={"mean_aqi": "Mean Overpass AQI", "station_name": "Monitoring Station"},
            color="mean_aqi",
            color_continuous_scale="Turbo",
        )
        fig_stations.update_layout(height=800, template="plotly_white")
        st.plotly_chart(fig_stations, use_container_width=True)

        # Complete 38-Station Monitoring Directory
        st.markdown("---")
        st.subheader("1. Complete 38-Station Continuous Monitoring Directory")
        st.dataframe(
            df_stations[[
                "station_id", "station_name", "latitude", "longitude",
                "associated_cell_id", "fold_id", "observed_days", "mean_aqi", "min_aqi", "max_aqi"
            ]],
            hide_index=True,
            use_container_width=True,
        )

        # Out-Of-Fold Observed vs Predicted Analysis with Threshold Bands
        st.markdown("---")
        st.subheader("2. Out-Of-Fold Observed vs Predicted Calibration")
        if not df_rf_oof.empty:
            sample_oof = df_rf_oof.sample(n=min(1200, len(df_rf_oof)), random_state=42)

            fig_oof = px.scatter(
                sample_oof,
                x="target_aqi_overpass",
                y="predicted_category",
                color="target_aqi_overpass_category",
                category_orders={"predicted_category": AQI_ORDER, "target_aqi_overpass_category": AQI_ORDER},
                color_discrete_map=AQI_COLORS,
                hover_data=["station_name", "date", "target_aqi_overpass"],
                title="Continuous Ground AQI vs Out-Of-Fold Model Predicted Category (Sample N=1,200)",
                labels={
                    "target_aqi_overpass": "Authentic CPCB Continuous Ground AQI",
                    "predicted_category": "Model Predicted NAQI Class",
                    "target_aqi_overpass_category": "True NAQI Class",
                },
            )
            fig_oof.add_vline(x=50, line_dash="dash", line_color="#92D050", annotation_text="Good/Sat")
            fig_oof.add_vline(x=100, line_dash="dash", line_color="#FFFF00", annotation_text="Sat/Mod")
            fig_oof.add_vline(x=200, line_dash="dash", line_color="#FF7E00", annotation_text="Mod/Poor")
            fig_oof.add_vline(x=300, line_dash="dash", line_color="#FF0000", annotation_text="Poor/V.Poor")
            fig_oof.add_vline(x=400, line_dash="dash", line_color="#7E0023", annotation_text="V.Poor/Severe")

            fig_oof.update_layout(width=950, height=550, template="plotly_white")
            st.plotly_chart(fig_oof, use_container_width=True)
    else:
        st.warning("Ground stations data not found.")
