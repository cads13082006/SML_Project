# Urban Air Quality Pattern Classifier (Delhi)
**STAML: Satellite Remote Sensing + GIS + Machine Learning**

An end-to-end Python-based framework combining satellite observations (Sentinel-5P, MODIS MAIAC AOD, MERRA-2), land-cover information, and ground reference stations to analyze and classify urban air-quality patterns across the National Capital Territory (NCT) of Delhi.

## Methodology & Academic Alignment
This project applies rigorous remote sensing and spatial classification methodologies inspired by established research (e.g., Al-Qurayyat air quality estimation study), adapted independently for Delhi's unique atmospheric, meteorological, and urban geography.

## Project Structure
- data/ : Raw satellite/climate data (ignored by git), processed grids, and manifests.
- 
otebooks/ : Interactive exploration, correlation studies, and validation.
- src/ : Modular codebase for acquisition, preprocessing, GIS, statistical analysis, ML models, and evaluation.
- outputs/ : Maps, visualizations, and classification metrics.
- docs/ : Checkpoint documentation, methodology reports, and audits.

## Data Sources
- **Sentinel-5P / TROPOMI**: NOâ‚‚, SOâ‚‚, CO atmospheric indicators
- **MODIS MAIAC (MCD19A2)**: High-resolution Aerosol Optical Depth (AOD)
- **MERRA-2**: Meteorological and reanalysis aerosol fields
- **Landsat / Copernicus Global Land Cover**: Surface land-use and vegetation indices
- **CPCB / OpenAQ**: Surface-level monitoring station reference data

## Interactive Web Dashboard (Streamlit)
An interactive 5-page spatio-temporal dashboard is available under `app/streamlit_app.py`:
- **Page 1: Overview & Study Design**: Summary of the 2023 study across 3,116 1km grid cells and verified evaluation benchmarks.
- **Page 2: Interactive Delhi Pollution Map**: 1km master-grid pollution class predictions with CPCB ground observation overlays and seasonal date selectors.
- **Page 3: Model Performance & Benchmarks**: Out-of-fold confusion matrices, per-class precision/recall/F1, and comparisons against IDW and Persistence.
- **Page 4: Feature Attribution & Importance**: Analysis of the top meteorological and satellite predictors (PBLH, ventilation index, AOD, NO₂).
- **Page 5: Ground Observations & Network Coverage**: CPCB/DPCC monitoring network analysis highlighting the 98.8% unmonitored territory in Delhi NCT.

### Launching the Dashboard Locally
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Reproducing Model Training & Inference
```bash
# 1. Train Random Forest and HistGradientBoosting across 5 station-grouped folds
python src/models/train_station_grouped_models.py --model all --seed 42

# 2. Generate full Delhi grid predictions (1,137,340 grid-days)
python src/models/predict_delhi_grid.py
```

---
*Maintained by: [@author](https://github.com/author)*
