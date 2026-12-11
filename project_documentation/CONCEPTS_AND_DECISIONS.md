# Concepts and Engineering Decisions

This document summarizes the key machine learning concepts, alternatives considered, final choices, supporting empirical evidence, and known limitations.

---

## 1. Target Formulation & Loss Function
- **Concept:** Rate-per-mile scaling (`RPM = posted_rate / distance`) and robust loss optimization (`L1` / `Huber` vs. `L2`).
- **Alternatives Considered:**
  1. Predict `posted_rate` directly with MSE/RMSE or L1 loss (`LightGBM_L1_Rate`) or log-transformed rate (`LightGBM_L1_LogRate`).
  2. Predict `RPM = posted_rate / distance` with L1 (`MAE`) / Huber loss and `sample_weight = distance`.
- **Selected Technique:** Option 2 (`RPM` space with `sample_weight = distance` and L1/Huber loss).
- **Evidence & Rationale:**
  - `posted_rate` has correlation `0.9085` with `distance` and spans `$57` to `$25,533`.
  - `1.41%` of training loads are extreme target anomalies (`< $1.20/mi` or `> $3.60/mi`), which distort MSE gradients (`LinearRegression_Rate = $160.47` Dev MAE vs `Huber_RPM = $117.60` Dev MAE).
  - On `M6–M9` Dev CV, `LightGBM_L1_RPM` (`$117.77` MAE) outperformed both `LightGBM_L1_LogRate` (`$118.91` MAE) and direct `LightGBM_L1_Rate` (`$119.47` MAE), beating them across all seven distance strata including `<=100 mi` short hauls (`$27.73` vs `$32.48` log-rate / `$31.68` direct-rate; and `$25.11` / `$9.84` normal MAE with `Hybrid_Huber_LightGBM`).
  - Weighting `|rpm - pred_rpm|` by `distance` equals exact dollar MAE (`|posted_rate - pred_rate|`).
- **Limitation:** Optimizing MAE targets the conditional median rather than the conditional mean, which slightly underweights extreme surges if evaluation uses RMSE.

---

## 2. Negative & Missing Weight Handling
- **Concept:** Evidence-based data cleaning vs. row deletion or zero-imputation.
- **Alternatives Considered:** Drop negative rows; treat negative weights as missing; replace with `0`; take `abs(weight)`.
- **Selected Technique:** `abs(weight)` + training-fold equipment-median imputation for missing weights.
- **Evidence & Rationale:** `292` training rows (`0.61%`) and `145` validation rows (`1.21%`) have negative weights (`-47,500` to `-5,000` lb). Their magnitude (`mean 31,724 lb`) resembles positive weights (`31,415 lb`). On `M6–M9` Dev CV, `abs_weight` (`$110.251`) outperformed `treat_as_missing` (`$110.398`), and out-of-sample error analysis showed `negative_fixed_abs` rows matched normal positive loads (`$50.65` vs `$51.13` normal MAE, compared to `$73.40` when weight is missing). Unlike `drop_negative_rows`, `abs(weight)` also works on the `145` negative-weight rows in `validation.csv`.
- **Limitation:** The sign-flip origin is an evidence-supported hypothesis rather than a known upstream guarantee; missing weights (`0.63%` train, `1.38%` val) still suffer higher residual variance (`$73.40` normal MAE).

---

## 3. Temporal `market_index` Imputation
- **Concept:** Non-stationary distribution shift & leak-free imputation.
- **Alternatives Considered:** Global training median (`1.0558`); validation-batch daily median lookup; parametric temporal model fitted strictly on training dates.
- **Selected Technique:** Training-fitted Fourier OLS (`1 + t + annual sin/cos + weekly sin/cos`).
- **Evidence & Rationale:** `market_index` shifts from `1.083` mean (Jan–Oct) to `0.927` (Nov–Dec) and is absent in `december_chart_inputs.csv`. Global median imputation would bias Nov–Dec predictions upward, whereas the training-only Fourier model predicts observed Nov–Dec validation `market_index` with `r = 0.898` and `MAE = 0.035` while keeping inference 100% self-contained.
- **Limitation:** Does not capture sudden non-periodic market shocks on days where `market_index` is missing.

---

## 4. Handling `quote_signal` (Feature Exclusion)
- **Concept:** Non-stationary regime switching & distinguishing historical evidence from future assumptions.
- **Alternatives Considered:** Include `quote_signal`; include `quote_signal` with month interactions; exclude `quote_signal`.
- **Selected Technique:** Exclude `quote_signal`.
- **Evidence & Rationale:** Historically (Jan–Oct), `quote_signal` switched abruptly between direct (`+0.997` in Jan/Feb/Mar/Jun/Sep), inverted (`4.15 - RPM`, `r = -0.994` in Apr/May/Jul/Oct), and uncorrelated noise (`-0.020` in Aug). Including `quote_signal` misled Random 5-fold CV (`$77.99` vs `$84.61`) yet degraded `M6–M9` Dev Rolling CV by `+$28.70` MAE (`$148.79` vs `$120.09`). Furthermore, `december_chart_inputs.csv` lacks `quote_signal`, and because `validation.csv` has no `posted_rate`, exclusion rests strictly on labeled chronological CV evidence and schema consistency.
- **Limitation:** If upstream quote feeds are stabilized and consistently available in future production systems, `quote_signal` would need fresh validation before re-enabling.

---

## 5. Spatial Representation for Unseen Cities
- **Concept:** Generalization to unseen categorical levels (`8` unseen cities, `1,461` unseen-route rows in `validation.csv`).
- **Alternatives Considered:** Discrete `pickup`/`delivery` city codes (`F3_plus_city_codes`); route target encoding; continuous coordinates + directional deltas.
- **Selected Technique:** Continuous `pickup_lat, pickup_lon, delivery_lat, delivery_lon, dlat, dlon`.
- **Evidence & Rationale:** City-to-coordinate mappings are 1-to-1. `Unseen-Pickup-City 8-Fold GroupKFold` achieved `$91.39` MAE (`$41.25` normal MAE) with `Hybrid_Huber_LightGBM`, confirming smooth spatial transfer without city-ID memorization. `FreightPreprocessor` raises an informative `ValueError` if an unknown city also lacks coordinates.
- **Limitation:** Assumes unseen cities follow regional geographic pricing rather than idiosyncratic city-specific tolls or port fees.

---

## 6. Simplifying from 3-GBDT Ensemble to `Hybrid_Huber_LightGBM`
- **Concept:** Parsimony and selection bias control (`M6–M9` Dev CV vs `M10` final holdout).
- **Alternatives Considered:** Standalone GBDTs; `Hybrid_Huber_Ensemble` (`0.4 LGBM + 0.4 CatBoost + 0.2 XGBoost`); `Hybrid_Huber_LightGBM`.
- **Selected Technique:** `Hybrid_Huber_LightGBM` (`HybridTrendGBDT(backend="lgbm")`).
- **Evidence & Rationale:**
  - Stage 1 (`HuberRegressor`) extrapolates the linear upward time drift (`+0.0421 $/mi` per 100 days) and `market_index` slope (`+0.3029`), cutting `M6–M9` Dev MAE from `$117.77` (standalone LightGBM) to **`$110.25`**.
  - On `M6–M9` Dev CV, `Hybrid_Huber_LightGBM` (`$110.251`, `9.1s`) beat `Hybrid_Huber_Ensemble` (`$110.303`, `39.1s`), and Stage-2 predictions across LightGBM, CatBoost, and XGBoost were `0.9999+` correlated (`0.999954` LGBM–CatBoost, `0.999864` LGBM–XGBoost).
  - Even on `M10` holdout (`$93.06` vs `$93.01`) and `Unseen-City GroupKFold` (`$91.39` vs `$90.80`), the ensemble offered `<0.65%` gain at `4.3x` training time and 3x library complexity. Retaining `Hybrid_Huber_LightGBM` follows principled parsimony.
- **Limitation:** Linear Stage-1 extrapolation assumes recent drift continues smoothly over short horizons (1–2 months), requiring periodic retraining for longer horizons.
