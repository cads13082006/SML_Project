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

---
*Maintained by: [@author](https://github.com/author)*
