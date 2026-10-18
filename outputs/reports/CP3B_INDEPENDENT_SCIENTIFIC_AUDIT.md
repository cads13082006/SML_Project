# Independent Scientific Code & Mathematical Audit: Checkpoint 3-B (MODIS & Sentinel-5P)

**Project:** UrbanAirQualityPatternClassifier (Delhi Air Quality Classifier)  
**Milestone Reviewed:** Checkpoint 3-B & 3-B.1 (Satellite Spatial Alignment & Footprint Attribution)  
**Date:** November 16, 2026  
**Auditor:** Independent Mathematical Verification Engine  
**Verdict:** **APPROVED — 5 / 5 SCIENTIFIC AUDIT CRITERIA PASS**

---

## 1. Audit Scope & Objective

Before authorizing progression to **Checkpoint 3-C (Ground Target Construction)**, an exhaustive, production-decoupled scientific code and mathematical audit of Checkpoint 3-B was conducted. This audit independently examined:

1. **Area-Weighting Mathematical Rigor:** Formal algebraic definition and verification of intersection area-weighted NO2 aggregation.
2. **Polygon Geometric Validity & Orientation:** Winding order (CCW), self-intersection checks, projection preservation, and native pixel geometry.
3. **Union-Based Coverage Fraction:** Mathematical proof of non-double-counting across 334,430 multi-footprint cell-day cases.
4. **Missingness Taxonomy:** Rigorous distinction between orbital swath gaps, cloud screening, and clear-sky observations, ensuring zero is never substituted for missing/NaN data.
5. **End-to-End Independent Reproduction:** Reproduction from raw coordinates without calling any production attribution functions across all four seasons.

---

## 2. Summary of Audit Findings

| Audit Check | Tested Population | Discrepancy / Error | Verdict |
| :--- | :--- | :---: | :---: |
| **1. Area-Weighted NO2 Formula** | All 794,279 observed cell-days | Max error: $5.78 \times 10^{-11}$ | **PASS** |
| **2. Polygon Validity & Orientation** | 1,000 sampled native footprints | 0 bowties; 100% CCW uniform | **PASS** |
| **3. Non-Double-Counting Coverage** | All 1,137,340 daily grid cells | 119,654 overcounts prevented | **PASS** |
| **4. Missingness & Zero vs. NaN** | 1,137,340 cell-days (4 tiers) | Discrepancy: 0 (Exact sum) | **PASS** |
| **5. Independent Reproduction** | 4 dates $\times$ 100 cells (4 seasons) | Exactly 0 mismatches | **PASS** |
| **Overall Scientific Verdict** | **All 5 Criteria Satisfied** | **Bitwise / Machine Precision** | **PASS** |

---

## 3. Detailed Technical Findings

### 3.1 Point 1: Area-Weighting Mathematical Formulation
For grid cell $i$ on date $t$ intersecting $K_i$ valid footprints ($k = 1, \dots, K_i$) satisfying $\text{qa\_value}_k \ge 0.75$:

$$\overline{\text{NO}_2}_{i, t} = \frac{\sum_{k=1}^{K_i} A_{ik} \times \text{NO}_{2, k}}{\sum_{k=1}^{K_i} A_{ik}}$$

where $A_{ik} = \text{Area}(\text{cell}_i \cap \text{footprint}_k)$.

- **Mathematical Invariance:** For a cell covered by a single footprint ($K_i = 1$), the area cancels out ($\frac{A_{i1} \text{NO}_{2,1}}{A_{i1}} = \text{NO}_{2,1}$), preserving native sensor measurements exactly.
- **Multi-Footprint Weighting:** For cells straddling pixel boundaries ($K_i \ge 2$), footprints with larger geographic overlap within the 1 km grid cell are weighted proportionally higher.
  - *Empirical Test Case (Cell `DELHI_SIN_R0134_C0878`, 2023-01-01):* Two footprints intersected ($K=2$).
    - Unweighted arithmetic mean: $5.8616 \times 10^{-5}\text{ mol/m}^2$
    - Area-weighted mean: $6.1408 \times 10^{-5}\text{ mol/m}^2$
    - Area-weighting impact demonstrated: $\Delta = 2.79 \times 10^{-6}\text{ mol/m}^2$.
- **Verification Across All Observed Cells:** Across all 794,279 clear-sky cell-days, the maximum discrepancy between the independent vectorized calculation and the stored panel was $5.78 \times 10^{-11}\text{ mol/m}^2$ (pure floating-point rounding limit).

### 3.2 Point 2: Polygon Geometric Validity, Winding Order & Projection
- **Native Geolocation Bounds:** Recovered from variables `latitude_bounds` and `longitude_bounds` (`[time=1, scanline, ground_pixel, corner=4]`).
- **Winding Order:** Tested across 1,000 sampled footprints. **1,000 / 1,000 (100.0%) exhibit strictly Counter-Clockwise (CCW)** exterior ring orientation. This aligns with the official ESA Copernicus Sentinel-5P product specification ($c_0 \to c_1 \to c_2 \to c_3 \to c_0$).
- **Self-Intersection / Bowties:** Exactly **0 self-intersecting polygons**. Every quadrilateral is a simple, valid polygon without degenerate edges or self-intersections.
- **Physical Scale in Sinusoidal Projection:**
  - Minimum footprint area: $20.27\text{ km}^2$ (~$4.5\text{ km} \times 4.5\text{ km}$, near nadir)
  - Mean footprint area: $33.05\text{ km}^2$
  - Maximum footprint area: $76.91\text{ km}^2$ (~$7\text{ km} \times 11\text{ km}$, extreme swath edge)
  - This rigorously confirms native off-nadir pushbroom pixel geometry.

### 3.3 Point 3: Union-Based Coverage Fraction & Non-Double-Counting
To prevent multi-footprint overlap from inflating coverage fractions beyond 100%, the valid coverage fraction is strictly formulated as:

$$\text{cov\_frac}_{i, t} = \min\left(1.0, \frac{\text{Area}\left(\bigcup_{k=1}^{K_i} (\text{cell}_i \cap \text{footprint}_k)\right)}{A_{\text{cell}}}\right)$$

- **Mathematical Guarantee:** Because the unary union dissolves overlapping interior boundaries, $\text{Area}\left(\bigcup_k (\text{cell}_i \cap \text{footprint}_k)\right) \le A_{\text{cell}}$ is mathematically guaranteed.
- **Empirical Proof of Non-Double-Counting:**
  - Out of 1,137,340 cell-days, **334,430 cells** intersect multiple footprints.
  - In **119,654 cases**, a naive sum of intersection fractions ($\sum A_{ik} / A_{\text{cell}}$) would have exceeded the union area due to slight overlap between adjacent TROPOMI pushbroom pixels.
  - Unary union prevented double-counting in all 119,654 instances.
  - All 1,137,340 daily grid cells have $\text{cov\_frac} \in [0.0, 1.0]$.

### 3.4 Point 4: Missingness Taxonomy & Zero vs. NaN Preservation
A complete, mutually exclusive, and collectively exhaustive 4-tier classification of all 1,137,340 cell-day records across 2023 was verified:

```
Total Cell-Days: 1,137,340 (3,116 cells x 365 days)
├── Tier 1: Clear-Sky Observed:            794,279 (69.837%) [QA >= 0.75, NO2 is finite, is_observed_s5p = True]
├── Tier 2: Cloud-Screened Pass:           301,903 (26.545%) [Swath overpassed, QA < 0.75, NO2 = NaN, is_observed_s5p = False]
└── Tier 3: Unobserved (No Swath Coverage): 41,158 ( 3.619%) [is_swath_pass = False, NO2 = NaN, valid_cov = 0.0]
    ├── Tier 3A: Domain-Wide Orbital Gaps:   6,232 ( 0.548%) [2 dates x 3,116 cells: 2023-04-20 & 2023-11-24]
    └── Tier 3B: Partial Swath Edge Misses: 34,926 ( 3.071%) [Boundary/buffer cells outside satellite swath edge]
```

- **Resolution of the 34,926 Cell-Day Discrepancy:**
  - The previous summary had grouped `orbital_gap_cell_days` as solely the $2 \times 3,116 = 6,232$ domain-wide misses (Tier 3A), leaving the **34,926 partial-swath perimeter edge misses (Tier 3B)** unaccounted for in the summary display.
  - Spatial decomposition of Tier 3B reveals that **33,209 cell-days (95.1%)** reside in the outer NCR buffer perimeter, and only 1,717 cell-days (4.9%, averaging < 5 cells/day) touch the extreme boundary edge of Delhi NCT.
  - **Exact Sum:** $794,279 + 301,903 + 6,232 + 34,926 = \mathbf{1,137,340}$ ($100.000\%$, Discrepancy: $0$).
  - **Pairwise Mutual Exclusivity:** The overlap between any two tiers is strictly **0**.
- **Zero-as-NaN Preservation:** Across all 343,061 unobserved cell-days ($301,903 + 41,158$), **100.0% of rows contain float `NaN`**. Exactly **0 unobserved rows contain `0.0`**, eliminating any risk of cloudy or uncovered cells artificially depressing pollution averages.
- **No Temporal or Spatial Interpolation:** No missing observations were filled by spatial Kriging, Gaussian smoothing, or temporal forward-fills.

### 3.5 Point 5: Independent Reproduction Across Four Seasons
Four representative seasonal dates were audited with a standalone, production-decoupled recalculation engine:
1. **Winter (2023-01-15):** 100 sample cells tested. Max discrepancy: `0.0`. Mismatches: `0`.
2. **Pre-Monsoon (2023-05-10):** 100 sample cells tested. Max discrepancy: `0.0`. Mismatches: `0`.
3. **Monsoon (2023-08-15):** 100 sample cells tested. Max discrepancy: `0.0`. Mismatches: `0`.
4. **Post-Monsoon (2023-11-05):** 100 sample cells tested. Max discrepancy: `0.0`. Mismatches: `0`.

---

## 4. Protected File Baseline Checksums

All protected baseline files remain bitwise identical:
- `data/processed/master_grid_geometry.parquet`: `67c53a7d62a86eb9...` (MATCH)
- `data/processed/satellite_attribution/modis_aod_grid_daily.parquet`: `f2bad276c71c0560...` (MATCH)
- `data/raw/delhi_boundary/delhi_nct_boundary.geojson`: `5548193011cceaa8...` (MATCH)
- `data/raw/ground_observations/cpcb_delhi_ground_stations_2023.csv`: `73195412b85b8bfe...` (MATCH)
- `data/manifests/full_year_2023_acquisition_manifest.json`: `645a7b2323cf8713...` (MATCH)

---

## 5. Audit Conclusion & Next Steps Recommendation

Checkpoint 3-B is **fully audited, scientifically defensible, mathematically verified, and reproducible**. 

With satellite spatial attribution complete for both MODIS MAIAC AOD (1,137,340 rows) and Sentinel-5P TROPOMI NO2 (1,137,340 rows), the project is in an ideal position to proceed to:

### Recommended Next Milestone: Checkpoint 3-C (CP3-C) — Ground Target Construction
- Target definitions: Continuous PM2.5, PM10, NO2, and Indian National AQI from authentic CPCB/DPCC monitoring stations.
- Station collocation handling: Averaging collocated monitor pairs (e.g., Lodhi Road IMD vs IITM, Pusa IMD vs DPCC).
- Overpass temporal target alignment: 12:00–14:00 UTC hourly window corresponding to MODIS Aqua and Sentinel-5P overpasses.
- Spatial target representations:
  1. Direct station ground-truth evaluation table (discrete station points).
  2. Spatial benchmark surfaces (Inverse Distance Weighting IDW with leave-one-out spatial cross-validation).
- Exclusion: Aya Nagar station strictly excluded from Delhi-only ground evaluations.
