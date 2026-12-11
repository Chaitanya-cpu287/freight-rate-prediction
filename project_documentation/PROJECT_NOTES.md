# Project Notes — Spotter Freight Rate Prediction Challenge

This document explains every major step we carried out, in simple English, so you can easily review and explain the full project months later.

---

## 1. Initial File Inspection and Workspace Setup

- **What was done:** Inspected all 8 original assessment files (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`, `score.py`, `readme.md`, `requirements.txt`, `freight-rate-ml-assessment-1-.pdf`), computed their SHA256 hashes, and created a clean working directory `spotter-freight-rate-prediction/` with copies under `data/`.
- **Why it was necessary:** The assessment forbids modifying original files, and the original filenames used hyphens (`train-test.csv`) while `readme.md` and `score.py` expected `data/train_test.csv` and `data/december_chart_inputs.csv`.
- **What we learned:** Always inspect every input file before writing modeling code. `december_chart_inputs.csv` only contains 7 columns (`pickup, delivery, distance, equipment, weight, date, predicted_rate`) and lacks coordinates, `market_index`, and `quote_signal`.

---

## 2. Data Investigation & Data-Quality Audit

- **What was done:** Implemented `src/data_loading.py` and `src/eda.py` to examine dataset shapes, missing values, duplicates, weights, target rates, dates, cities, and distances.
- **Libraries used:** `pandas`, `numpy`, `matplotlib`, `seaborn`.
- **Actual findings:**
  1. **Dimensions & IDs:** `train_test.csv` has 48,000 rows (Jan–Oct 2025), `validation.csv` has 12,000 rows (Nov–Dec 2025), and `december_chart_inputs.csv` has 31 rows (Dec 1–31, 2025). Zero duplicate rows or duplicate `load_id` values exist.
  2. **Negative weights (Hypothesis & Verification):** 292 training rows (0.61%) and 145 validation rows (1.21%) have negative weights (`-47,500` to `-5,000` lb). Their absolute magnitudes (`mean 31,724 lb`) match positive weights (`31,415 lb`). Testing three treatments on `M6–M9` Dev CV showed `abs(weight)` (`$110.25` MAE) beat treating negative weights as missing (`$110.40` MAE), and out-of-sample error on `negative_fixed_abs` rows (`$50.65` normal MAE) matched genuine positive loads (`$51.13`), supporting the sign-flip hypothesis.
  3. **Missing values:** `weight` is missing in 300 train rows (0.63%) and 165 validation rows (1.38%); `market_index` is missing in 374 train rows (0.78%) and 249 validation rows (2.08%). Because `market_index` shifts from mean `1.083` (Jan–Oct) to `0.927` (Nov–Dec), global median imputation would bias Nov–Dec predictions upward. We impute `weight` using training-fold equipment medians and `market_index` using a training-fitted Fourier temporal model (`r = 0.898`, `MAE = 0.035` on observed Nov–Dec validation inputs).
  4. **Target outliers (Bimodal RPM):** `98.59%` of loads (`47,323 / 48,000`) sit between `$1.40` and `$3.60/mile`, while 335 loads (`0.70%`) sit below `$1.20/mile` and 340 loads (`0.71%`) spike to `$4.06–$14.13/mile` (up to `$25,533`) uniformly across months with no predictive feature signal.
  5. **Unseen cities & routes:** Train has 64 cities; validation has 72 cities, including 8 unseen cities (`Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego`) and 736 unseen routes (`1,461` rows). Every city maps 1-to-1 to `(lat, lon)`.
  6. **Provided distance vs. Haversine distance:** Provided `distance` has a 70-mile minimum floor and correlates strongly (`r = 0.9995`, median ratio `1.182x`) with Haversine distance, except on a few close-coordinate pairs (`New Orleans–Shreveport` at `7.27` Haversine miles vs `70.0` provided miles).
  7. **`quote_signal` historical behavior:** Historically in Jan–Oct, `quote_signal` flipped between direct (`+0.997` in Jan/Feb/Mar/Jun/Sep), inverted (`4.15 - RPM`, `r = -0.994` in Apr/May/Jul/Oct), and uncorrelated noise (`-0.020` in Aug), degrading `M6–M9` chronological CV by `+$28.70` MAE (`$148.79` vs `$120.09`). Because `validation.csv` lacks `posted_rate`, we exclude it strictly on labeled chronological CV degradation and its absence in `december_chart_inputs.csv`.

---

## 3. Feature Engineering & Rate-per-Mile Decision

- **What was done:** Implemented `src/preprocessing.py` and `src/feature_engineering.py`.
- **Rate-per-mile formulation:** Since `posted_rate` scales linearly with `distance` (`r = 0.9085`), predicting `RPM = posted_rate / distance` with `sample_weight = distance` under L1 loss optimizes exact dollar MAE while keeping splits scale-invariant. On `M6–M9` Dev CV, `LightGBM_L1_RPM` (`$117.77` MAE) outperformed direct `LightGBM_L1_Rate` (`$119.47` MAE).
- **Ablation (`F0–F6` on `M6–M9`):** Kept `distance`, `1/distance`, `log(distance)`, `abs_weight`, `equipment`, continuous coordinates (`pickup_lat/lon`, `delivery_lat/lon`), directional deltas (`dlat`, `dlon`), `market_index_clean`, and Stage-1 `t_scaled` (`F4_hybrid_trend_plus_core = $110.25` MAE). Rejected `quote_signal`, discrete city IDs, extra Haversine ratios (`F5 = $110.30`), and explicit weight/equipment products (`F6 = $110.46`).

---

## 4. Validation Strategy (Preventing Selection Bias & Leakage)

- **Separated Development CV and Holdout:** Used **Dev Rolling Chronological CV (`M6–M9`)** for feature ablation, model selection, and LightGBM tuning, while keeping **Month 10 (`M10`, Oct 2025, `n=4,853`)** as a separate final chronological holdout (trained on Jan–Sep). Also evaluated **Random 5-Fold CV** (showing how it falsely rewards `quote_signal` at `$77.99` vs `$84.61`) and **Unseen-Pickup-City 8-Fold GroupKFold** (`$91.39` MAE for `Hybrid_Huber_LightGBM`).
- **Leakage prevention:** All imputers, city coordinate maps, Fourier `market_index` models, and Stage-1 regressions fit strictly inside training folds. `load_id` is never used.

---

## 5. Model Selection, Simplification & Final Predictions

- **Why `Hybrid_Huber_LightGBM` (`src/model.py`):**
  - Stage 1 (`HuberRegressor`) extrapolates the linear upward drift (`+0.0421 $/mi` per 100 days) and `market_index` slope (`+0.3029`), cutting `M6–M9` Dev MAE from `$117.77` (standalone LightGBM) to **`$110.25`**, and beating `Median_RPM_Baseline` (`$255.08`) by `56.8%` and `LinearRegression_Rate` (`$160.47`) by `31.3%`.
  - Why single LightGBM over the 3-GBDT ensemble: `Hybrid_Huber_LightGBM` beat `Hybrid_Huber_Ensemble` on `M6–M9` Dev CV (`$110.25` vs `$110.30`), predictions across LightGBM/CatBoost/XGBoost were `0.9999+` correlated, and LightGBM trains `4.3x` faster (`9.1s` vs `39.1s`). On `M10` holdout, `Hybrid_Huber_LightGBM` achieved **`$93.06` all-load MAE (`$32.33` normal MAE, `$46.45` normal RMSE, `0.9988` normal R²)**.
- **Final Training & Scoring:** Trained on all 48,000 rows (`src/train.py`), persisted to `models/final_hybrid_lgbm.joblib`, generated `validation_predictions.csv` (12,000 rows, `$208.20–$6,902.76`) and `data/december_chart_inputs.csv` (31 rows, `$826.33–$853.80`) via `src/predict.py`, and passed `score.py` to generate `scorer_results/candidate_december.png`.

---

## 6. Core ML Concepts Used (Quick Glossary)

- **EDA:** Exploring distributions, missingness, and anomalies before modeling.
- **Data Cleaning & Imputation:** `abs(weight)` sign correction, equipment-median weight imputation, Fourier `market_index` imputation fitted on train only.
- **Feature Engineering:** Transforming inputs into domain signals (`RPM`, `1/distance`, `log(distance)`, `dlat`, `dlon`).
- **Huber vs. MSE Regression:** Huber uses linear penalties for large residuals so extreme `$25k` target anomalies don't skew coefficients.
- **Data Leakage & Selection Bias:** Keeping validation/future targets and tuning folds isolated from final holdout evaluation.
- **MAE, RMSE, R²:** Average dollar error (`MAE`), outlier-sensitive root squared error (`RMSE`), and variance explained (`R²`).
