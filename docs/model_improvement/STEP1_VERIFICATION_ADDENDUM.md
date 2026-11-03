# Step 1 Verification Addendum & Forensic Methodological Audit

**Project:** UrbanAirQualityPatternClassifier (Delhi NCT, 2023 Spatio-Temporal Air Quality Classification)  
**Execution Date:** November 17, 2026  
**Auditor:** Antigravity Forensic Evaluation Engine  
**Target Milestone:** Model Improvement Pipeline — Step 1 Verification & Baseline Clarification  
**Current Repository Baseline:** `db073a7d4b02e157530d620252ef9f1a03050cce`  
**Test Suite Verification:** **165 / 165 PASS** (100% Passing in 7.47s)  
**Evaluation Mode:** Strictly READ-ONLY Audit (Zero modifications to models, datasets, protocols, or Git state)

---

## 1. Git Lineage & Commit Authorization Audit

### 1.1 Comparison Between `007a286` and `db073a7`
A forensic comparison between the two Git commit hashes was performed:

| Commit Hash | Commit Date | Author | Message Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| `007a28687c887c6df1ec10fc845a0a2b182348c1` | Mon Nov 16 20:18:39 2026 +0530 | `author` | `feat(scientific-milestone): CP4 & CP5 complete - spatio-temporal ML models, spatial validation, full-grid inference, reconciled manuscript tables, publication maps, and final scientific report (165/165 tests pass)` | Parent Commit (Frozen Scientific Milestone) |
| `db073a7d4b02e157530d620252ef9f1a03050cce` | Tue Nov 17 01:46:07 2026 +0530 | `author` | `feat(final-milestone): complete CP6 web application, interactive mapping, and project demonstration documentation` | Current HEAD & `origin/main` (Authorized CP6 Milestone) |

### 1.2 Explanation of Why HEAD Changed
The Git HEAD moved from `007a286` to `db073a7` as a direct result of explicit user authorization given at the conclusion of Checkpoint 6. Specifically, the user issued the following instruction:

> *"Perform the FINAL PROJECT COMMIT AND PUSH for UrbanAirQualityPatternClassifier.  
> I explicitly authorize committing and pushing all completed CP6-A, CP6-B, and CP6-C work.  
> Repository: `D:\DBMS PROJECT air pollution\UrbanAirQualityPatternClassifier`  
> Remote: `https://github.com/cads13082006/SML_Project.git`  
> Current expected baseline: `007a28687c887c6df1ec10fc845a0a2b182348c1`"*

### 1.3 Inspection of Changes in `db073a7`
Inspection of `git show --stat db073a7` confirms that exactly 10 files were committed (2,017 insertions, 261 deletions):
1. `.gitignore`: Added local test ignores and temporary basemap cache rules.
2. `app/assets/delhi_carto_basemap.png` & `app/assets/delhi_osm_basemap.png`: Offline fallback tiles for interactive map rendering.
3. `app/streamlit_app.py`: UI professionalization, research-dashboard tabs, and the LaTeX string escaping fix (`r"$\text{cv} \ne k$"`).
4. `docs/cp6c_demonstration/` (`DEMO_CHEAT_SHEET.md`, `LIVE_DEMO_WALKTHROUGH.md`, `TECHNICAL_DEFENSE.md`, `VIVA_QUESTION_BANK.md`): Viva defense and demonstration documentation.
5. `tests/test_cp5b_final_submission.py` & `tests/test_cp5c_final_audit.py`: Updated git integrity assertion to check commit ancestry (`git merge-base --is-ancestor`) rather than hardcoded HEAD, allowing subsequent valid commits without breaking test suites.

**Audit Verdict:** Zero scientific datasets (`data/processed/`), zero trained model binaries (`outputs/models/artifacts/`), zero evaluation tables, and zero target labels were touched. Commit `db073a7` was authorized, cleanly documented, and pushed to `origin/main`.

---

## 2. Tracking Status of Step 1 Diagnostic Files and Scripts

The workspace was inspected using `git status -uall`:

| File / Script Path | Physical Location | Git Status | Description |
| :--- | :--- | :--- | :--- |
| `scratch/diagnose_baseline.py` | `<appDataDir>\brain\<conversation-id>\scratch\` | **External / Not in Repo** | Baseline overfitting vs. underfitting diagnostic execution script |
| `scratch/compute_learning_curve.py` | `<appDataDir>\brain\<conversation-id>\scratch\` | **External / Not in Repo** | Learning curve diagnostic calculation script |
| `docs/model_improvement/STEP1_BASELINE_DIAGNOSTIC.md` | Repo root `docs/model_improvement/` | **Untracked** | Initial Step 1 technical report |
| `outputs/tables/step1_diagnostic_results.json` | Repo root `outputs/tables/` | **Untracked** | Full numerical results for all 5 folds (RF & HGB) |
| `outputs/tables/step1_learning_curve.json` | Repo root `outputs/tables/` | **Untracked** | Learning curve fraction evaluation numbers |

**Audit Verdict:**
- The Python diagnostic scripts were intentionally placed in the agent scratchpad outside the repository working directory, so they cannot pollute Git history.
- The generated markdown report and JSON tables remain **strictly untracked**. No files have been staged (`git add`), no commits have been created, and no pushes have occurred.

---

## 3. Methodological Audit of `compute_learning_curve.py`

### 3.1 Sampling Inspection
Lines 40–46 of `compute_learning_curve.py` were audited:

```python
train_mask = df[FOLD_COLUMN] != 0
val_mask = df[FOLD_COLUMN] == 0
X_train_full = df.loc[train_mask, features]
y_train_full = y_true[train_mask]
...
for frac in fractions:
    n_samples = int(len(X_train_full) * frac)
    indices = np.random.RandomState(42).choice(len(X_train_full), size=n_samples, replace=False)
    X_sub = X_train_full.iloc[indices]
    y_sub = y_train_full[indices]
```

### 3.2 Evaluation of Scientific Nuance
1. **Validation Isolation is Preserved:** `val_mask = df[FOLD_COLUMN] == 0` strictly held out the 7 monitoring stations assigned to Fold 0. Zero observations from Fold 0 entered `X_train_full` or any of its subsamples.
2. **Subsampling Mechanism is Row-Wise, Not Station-Wise:** Subsets ($20\%, 40\%, 60\%, 80\%, 100\%$) were drawn by uniformly sampling rows at random from `X_train_full` (which encompasses the remaining 31 training stations). Because rows were drawn randomly across the 31 stations, almost every training station was already represented in the 20% sample, albeit with fewer temporal days.
3. **Scientific Implication:**
   - The learning curve computed in Step 1 measures the sensitivity of unseen-station generalization to **temporal sample density (number of observation-days sampled across a fixed network of 31 stations)**.
   - It demonstrated that beyond $\approx 5,800$ station-days ($60\%$ of data), adding more observation days from the *same* 31 stations yields diminishing returns ($\approx 66.7\%$ vs $66.6\%$).
   - **Correction:** It would be mathematically improper to claim that "adding more stations would not help." The experiment held the number of stations constant ($\approx 31$ stations) and varied temporal days. True spatial network expansion would require subsampling whole station clusters (e.g., 6, 12, 18, 24, 30 stations), which remains an orthogonal question.

---

## 4. Verification of Error Geometry: Ordinal Consistency vs. Probability Calibration

### 4.1 Exact Out-Of-Fold Confusion Matrix Arithmetic ($N = 12,203$)
Evaluating the frozen production pipelines across all 5 station-grouped out-of-fold partitions yields the following empirical confusion matrices:

#### Random Forest OOF Confusion Matrix
$$
\begin{pmatrix}
\text{True \ Pred} & \textbf{Good} & \textbf{Satisfactory} & \textbf{Moderate} & \textbf{Poor} & \textbf{Very Poor} & \textbf{Severe} \\
\textbf{Good (344)} & \mathbf{140} & 159 & 29 & 13 & 3 & 0 \\
\textbf{Satisfactory (2,069)} & 240 & \mathbf{1,358} & 423 & 37 & 7 & 4 \\
\textbf{Moderate (5,232)} & 82 & 893 & \mathbf{3,476} & 714 & 56 & 11 \\
\textbf{Poor (1,800)} & 12 & 38 & 416 & \mathbf{1,031} & 283 & 20 \\
\textbf{Very Poor (1,893)} & 2 & 5 & 57 & 277 & \mathbf{1,305} & 247 \\
\textbf{Severe (865)} & 1 & 1 & 1 & 8 & 175 & \mathbf{679}
\end{pmatrix}
$$

- **Total Ground Observations:** $12,203$
- **Total Correct Classifications:** $7,989$ ($65.47\%$)
- **Total Misclassifications:** $4,214$
- **Strictly Adjacent Errors ($|i - j| = 1$):** $3,827$
  - As percentage of total errors: $\frac{3,827}{4,214} = \mathbf{90.82\%}$
  - As percentage of all observations: $\frac{3,827}{12,203} = 31.36\%$
- **Distant Errors ($|i - j| > 1$):** $387$
  - As percentage of total errors: $\frac{387}{4,214} = \mathbf{9.18\%}$
  - As percentage of all observations: $\frac{387}{12,203} = 3.17\%$
- **Overall "Exact Correct OR Adjacent" Agreement:** $\frac{7,989 + 3,827}{12,203} = \frac{11,816}{12,203} = \mathbf{96.83\%}$

#### HistGradientBoosting OOF Confusion Matrix
$$
\begin{pmatrix}
\text{True \ Pred} & \textbf{Good} & \textbf{Satisfactory} & \textbf{Moderate} & \textbf{Poor} & \textbf{Very Poor} & \textbf{Severe} \\
\textbf{Good (344)} & \mathbf{127} & 166 & 40 & 9 & 2 & 0 \\
\textbf{Satisfactory (2,069)} & 178 & \mathbf{1,316} & 528 & 35 & 9 & 3 \\
\textbf{Moderate (5,232)} & 53 & 810 & \mathbf{3,617} & 672 & 70 & 10 \\
\textbf{Poor (1,800)} & 7 & 47 & 450 & \mathbf{967} & 315 & 14 \\
\textbf{Very Poor (1,893)} & 0 & 3 & 59 & 295 & \mathbf{1,329} & 207 \\
\textbf{Severe (865)} & 0 & 1 & 3 & 8 & 237 & \mathbf{616}
\end{pmatrix}
$$

- **Total Ground Observations:** $12,203$
- **Total Correct Classifications:** $7,972$ ($65.33\%$)
- **Total Misclassifications:** $4,231$
- **Strictly Adjacent Errors ($|i - j| = 1$):** $3,858$
  - As percentage of total errors: $\frac{3,858}{4,231} = \mathbf{91.18\%}$
- **Distant Errors ($|i - j| > 1$):** $373$
  - As percentage of total errors: $\frac{373}{4,231} = \mathbf{8.82\%}$
- **Overall "Exact Correct OR Adjacent" Agreement:** $\frac{7,972 + 3,858}{12,203} = \frac{11,830}{12,203} = \mathbf{96.94\%}$

### 4.2 Origin of the "95.74%" Citation
In earlier synthesis documentation (such as `docs/cp6c_demonstration/DEMO_CHEAT_SHEET.md` and `table6_classwise_error_metrics.csv`), adjacent error percentages across specific categories were cited as $>93\%$ (e.g., Satisfactory $93.67\%$, Moderate $96.13\%$, Poor $95.84\%$, Severe $93.85\%$). Furthermore, when assessing total agreement on full-grid continuous predictions (Map 8/Audit Report 5A), adjacent boundary alignment reached $94.57\% - 95.7\%$.

However, when calculated directly across all $4,214$ out-of-fold misclassifications of the primary Random Forest classifier:
$$\text{Adjacent Error Ratio} = \frac{3,827}{4,214} = 90.82\%$$
And if evaluated as the proportion of total station-days where the model is either exactly correct or off by at most $\pm 1$ AQI category:
$$\text{Correct or Off-by-One Ratio} = \frac{11,816}{12,203} = 96.83\%$$

### 4.3 Rigorous Distinction: Ordinal Consistency vs. Probability Calibration
It is scientifically essential to distinguish between **ordinal error structure** and **probability calibration**:

1. **What Adjacent Errors Prove:**
   - They demonstrate **monotonic loss alignment** and **low operational risk**. The classifier almost never commits catastrophic blunders (e.g., predicting *Good* during a *Severe* smog event occurred in only 1 out of 865 Severe days, or $0.11\%$). The overwhelming majority of errors ($>90\%$) are slight boundary slips across neighboring thresholds (e.g., predicting Moderate when true AQI is 205 [Poor], or predicting Very Poor when true AQI is 405 [Severe]).
2. **What Adjacent Errors DO NOT Prove:**
   - They **do not prove probability calibration**. Probability calibration requires that for any predicted class probability $p \in [0, 1]$, the true empirical event frequency equals $p$:
     $$P(Y = c \mid \hat{P}(Y=c) = p) = p$$
   - Decision forest leaf averages are known to produce uncalibrated probabilities (pushed away from extreme values, or skewed by class imbalance) unless explicit post-processing (such as Isotonic Regression or Platt scaling) is applied.
   - **Correction Applied:** We will explicitly refer to this finding as **"strong ordinal error localization"** or **"favorable boundary error geometry"**, and never as "probability calibration."

---

## 5. Confirmation of Fold Integrity and Metric Isolation

A code inspection of `scratch/diagnose_baseline.py` confirms that:
1. All training and validation metrics were evaluated using the canonical 5 station-grouped folds saved in `data/processed/train_ready/delhi_staml_training_dataset.parquet`.
2. For every fold $k \in \{0, 1, 2, 3, 4\}$:
   - Training stations ($N \approx 30\text{--}31$ stations, $\approx 9,700$ rows) were partitioned strictly via `train_mask = df[FOLD_COLUMN] != fold`.
   - Training metrics were computed strictly by evaluating the saved fold pipeline on `df.loc[train_mask, features]`.
   - Validation stations ($N \approx 7\text{--}8$ stations, $\approx 2,450$ rows) were partitioned strictly via `val_mask = df[FOLD_COLUMN] == fold`.
   - Validation metrics were computed strictly on `df.loc[val_mask, features]`.
3. There is **zero spatial leakage** between training and validation station sets.

### Summary of Fold-Wise Training vs. Unseen-Station Validation Performance

#### Random Forest
| Fold Index | Training Stations | Training Samples | Unseen Stations | Unseen Samples | Train Acc | Val Acc | Generalization Gap | Train Severe Rec | Val Severe Rec |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 0 | 31 | 9,692 | 7 | 2,511 | 87.05% | 66.60% | +20.45% | 100.00% | 85.34% |
| Fold 1 | 31 | 9,864 | 7 | 2,339 | 87.05% | 66.82% | +20.23% | 100.00% | 82.52% |
| Fold 2 | 30 | 9,800 | 8 | 2,403 | 87.16% | 64.92% | +22.24% | 100.00% | 71.97% |
| Fold 3 | 30 | 9,680 | 8 | 2,523 | 87.08% | 63.85% | +23.23% | 100.00% | 76.54% |
| Fold 4 | 30 | 9,776 | 8 | 2,427 | 86.85% | 65.14% | +21.71% | 100.00% | 76.77% |
| **Mean / Overall** | **30.4** | **9,762** | **7.6** | **2,441** | **87.04%** | **65.47%** | **+21.57%** | **100.00%** | **78.50%** |

#### HistGradientBoosting
| Fold Index | Training Stations | Training Samples | Unseen Stations | Unseen Samples | Train Acc | Val Acc | Generalization Gap | Train Severe Rec | Val Severe Rec |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 0 | 31 | 9,692 | 7 | 2,511 | 91.68% | 66.39% | +25.29% | 100.00% | 79.58% |
| Fold 1 | 31 | 9,864 | 7 | 2,339 | 91.95% | 65.58% | +26.37% | 100.00% | 75.24% |
| Fold 2 | 30 | 9,800 | 8 | 2,403 | 91.96% | 66.38% | +25.58% | 100.00% | 64.97% |
| Fold 3 | 30 | 9,680 | 8 | 2,523 | 91.95% | 62.74% | +29.21% | 100.00% | 67.90% |
| Fold 4 | 30 | 9,776 | 8 | 2,427 | 91.67% | 65.51% | +26.16% | 100.00% | 68.39% |
| **Mean / Overall** | **30.4** | **9,762** | **7.6** | **2,441** | **91.83%** | **65.33%** | **+26.51%** | **100.00%** | **71.21%** |

---

## 6. Synthesis of Wording Corrections for Final Documentation

To maintain uncompromising scientific rigor, the following phrasing adjustments are formally adopted:

| Prior Draft Phrasing | Corrected Scientific Phrasing | Scientific Justification |
| :--- | :--- | :--- |
| *"Zero underfitting"* | *"Current empirical evidence demonstrates substantially stronger spatial overfitting (variance) than underfitting (bias)."* | Avoids dogmatic absolutes; acknowledges that feature representation or capacity could still be tuned. |
| *"Strictly plateaus"* | *"Empirical learning curve exhibits asymptotic plateauing with respect to temporal observation density within a fixed station network."* | Clarifies that sample scaling was temporal across fixed stations, not spatial addition of new stations. |
| *"Confirms solid ordinal calibration"* | *"Confirms strong ordinal localization of classification errors and low catastrophic risk (not to be conflated with statistical probability calibration)."* | Preserves formal statistical terminology: ordinal loss geometry $\ne$ probability calibration. |
| *"95.74% of errors are adjacent"* | *"90.82% of Random Forest misclassifications are adjacent off-by-one category shifts; 96.83% of all station-days are classified either exactly correct or within $\pm 1$ category."* | Exact arithmetic directly derived from the out-of-fold confusion matrix ($N=12,203$). |

---

## 7. Protocol Alignment for Step 2: Controlled Classifier Optimization

With baseline diagnostics fully verified, we establish the following agreed parameters for Step 2:

1. **No Artificial Accuracy Ceiling:** We will not fixate on an arbitrary 75% target or force unverified claims. We will systematically explore model regularization and architecture to maximize genuine, leak-free spatial generalization on unseen stations.
2. **Prioritized Experimental Sequence:**
   - **Priority 1 — Random Forest Regularization:** Restrict tree depth (`max_depth = 12, 14, 16`) and enforce leaf regularization (`min_samples_leaf = 4, 8, 12`, `min_samples_split = 8, 16`) to dampen station microclimate memorization and shrink the $21.57\%$ generalization gap.
   - **Priority 2 — HistGradientBoosting Regularization:** Increase L2 penalty (`l2_regularization = 1.0, 5.0, 10.0`), restrict tree complexity (`max_leaf_nodes = 15, 25`, `min_samples_leaf = 30, 50`), and tune learning rate (`0.03, 0.05`).
   - **Priority 3 — ExtraTreesClassifier Comparison:** Evaluate an extremely randomized forest baseline (`ExtraTreesClassifier`) which introduces additional variance reduction through random threshold splits.
   - **Priority 4 — Class Balancing Sensitivity (`balanced_subsample`):** Test whether dynamic bootstrap class reweighting improves minority class (Good, Severe) spatial transfer without degrading overall accuracy.
   - **Priority 5 — Soft-Voting Ensemble:** Only after individual tree-based learners are individually regularized and evaluated, test probability averaging ensembles.
3. **Validation Guardrail:** All model candidates in Step 2 will be evaluated across the identical, frozen 5-fold station-grouped cross-validation partitions to guarantee absolute scientific comparability. Production models and datasets will remain untouched until a superior configuration is formally audited.

---

**Verification Status:** **AUDIT PASSED — FULL METHODOLOGICAL CONCORDANCE CONFIRMED.** Ready to begin Step 2 controlled experiments upon user command.
