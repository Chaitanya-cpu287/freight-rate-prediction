# Experiment Log

All experiments below were executed directly on `data/train_test.csv` (48,000 rows, Jan–Oct 2025). Source of truth: `reports/evaluation_results.json`.

Development ablation, model selection, and tuning were performed strictly on **Dev Rolling Chronological CV (`M6–M9`)** (`val_month` in `{6, 7, 8, 9}`). **Month 10 (`M10`, Oct 2025, `n=4,853`)** was evaluated separately as a chronological holdout trained on `Jan–Sep`.

---

## 1. Validation Methodology Comparison

| Experiment | Validation Scheme | `quote_signal` | All MAE ($) | All RMSE ($) | All R² | Norm MAE ($) | Norm RMSE ($) | Norm R² | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| V1 | Random 5-Fold CV | Excluded | 84.61 | 588.91 | 0.843 | 34.42 | 49.22 | 0.9987 | Reference only (optimistic) |
| V2 | Random 5-Fold CV | Included | 77.99 | 588.28 | 0.843 | 27.72 | 42.35 | 0.9990 | Exposes month-leakage illusion |
| V3 | Dev Rolling Chronological CV (M6–M9) | Excluded | 120.09 | 643.02 | 0.823 | 65.87 | 93.89 | 0.995 | Primary development validation |
| V4 | Dev Rolling Chronological CV (M6–M9) | Included | 148.79 | 651.03 | 0.818 | 95.05 | 143.79 | 0.988 | **Reject `quote_signal`** (+$28.70 MAE penalty) |
| V5 | Unseen-Pickup-City 8-Fold GroupKFold | Excluded | 86.99 | 587.25 | 0.839 | 36.80 | 53.03 | 0.998 | Confirms coordinate spatial transfer |

---

## 2. Negative Weight Strategy Comparison (`M6–M9` Dev CV, `Hybrid_Huber_LightGBM`)

| Strategy | All MAE ($) | All RMSE ($) | Norm MAE ($) | Norm RMSE ($) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `abs_weight` | 110.251 | 639.483 | 55.967 | 81.105 | **Selected** — preserves all rows and recovers payload signal on 145 val rows |
| `treat_as_missing` | 110.398 | 639.495 | 56.114 | 81.373 | Worse (+$0.15) because payload signal is discarded |
| `drop_negative_rows` | 110.249 | 639.465 | 55.967 | 81.093 | Cannot drop rows at validation/test inference |

---

## 3. Feature Ablation (`M6–M9` Dev CV, LightGBM L1 in RPM Space)

| Experiment | Features Added / Architecture | All MAE ($) | All RMSE ($) | Norm MAE ($) | Norm RMSE ($) | Norm R² | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `F0_raw_cleaned` | `distance, eq_code, abs_weight, lat/lon, market_index_clean` | 130.10 | 648.71 | 75.97 | 103.89 | 0.9938 | Baseline feature set |
| `F1_plus_dist_dir_geo` | + `inv_dist, log_dist, dlat, dlon` | 130.20 | 648.77 | 76.06 | 103.96 | 0.9938 | Neutral alone; pairs with Stage 1 |
| `F2_plus_extra_geo_hav` | `F1` + `haversine, dist_diff, dist_ratio, bearing` | 130.07 | 648.66 | 75.93 | 103.79 | 0.9938 | Redundant with `distance` + coords |
| `F3_plus_city_codes` | `F1` + categorical `pickup` & `delivery` codes | 129.66 | 648.47 | 75.52 | 102.90 | 0.9940 | Rejected (does not generalize to 8 unseen cities) |
| `F4_hybrid_trend_plus_core` | Stage-1 Huber (`t, market_index, inv_dist, log_dist, weight, eq`) + Stage-2 `F1` | **110.25** | **639.48** | **55.97** | **81.11** | **0.9964** | **Selected feature set** (-$19.85 MAE vs `F0`) |
| `F5_hybrid_plus_extra_geo` | `F4` + `haversine, dist_diff, dist_ratio, bearing` | 110.30 | 639.61 | 56.00 | 81.14 | 0.9964 | Rejected (+$0.04 MAE worse) |
| `F6_hybrid_plus_weight_eq_inter` | `F4` + `weight_per_mile, weight_sq`, explicit eq interactions | 110.46 | 639.49 | 56.18 | 81.43 | 0.9964 | Rejected (+$0.21 MAE worse) |

---

## 4. Model Family Comparison (`M6–M9` Dev CV & `M10` Chronological Holdout)

| Rank (Dev) | Model | Dev `M6–M9` All MAE ($) | Dev `M6–M9` All RMSE ($) | Dev `M6–M9` Norm MAE ($) | Dev `M6–M9` Norm R² | M10 All MAE ($) | M10 Norm MAE ($) | Fit Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Hybrid_Huber_LightGBM** | **110.25** | 639.48 | **55.97** | **0.9964** | 93.06 | 32.33 | 9.1 |
| 2 | Hybrid_Huber_Ensemble | 110.30 | **639.46** | 56.02 | 0.9964 | **93.01** | **32.30** | 39.1 |
| 3 | Hybrid_Huber_HistGBR | 110.67 | 639.54 | 56.39 | 0.9964 | 93.79 | 33.11 | 11.8 |
| 4 | Hybrid_Huber_CatBoost | 110.69 | 639.53 | 56.41 | 0.9964 | 93.42 | 32.72 | 21.7 |
| 5 | Hybrid_Huber_XGBoost | 111.06 | 639.72 | 56.78 | 0.9962 | 93.60 | 32.90 | 8.3 |
| 6 | Huber_RPM | 117.60 | 640.93 | 63.39 | 0.9956 | 105.12 | 44.63 | 0.4 |
| 7 | LightGBM_L1_RPM | 117.77 | 642.42 | 63.53 | 0.9952 | 117.40 | 57.06 | 7.5 |
| 8 | CatBoost_MAE_RPM | 118.80 | 642.78 | 64.61 | 0.9949 | 131.04 | 70.93 | 23.3 |
| 9 | LightGBM_L1_LogRate | 118.91 | 642.51 | 64.68 | 0.9950 | 118.05 | 57.74 | 3.7 |
| 10 | HistGBR_L1_RPM | 119.35 | 642.66 | 65.14 | 0.9950 | 116.52 | 56.14 | 12.2 |
| 11 | LightGBM_L1_Rate | 119.47 | 642.85 | 65.23 | 0.9950 | 116.57 | 56.23 | 3.6 |
| 12 | XGBoost_L1_RPM | 122.89 | 645.16 | 68.72 | 0.9935 | 119.65 | 59.24 | 7.6 |
| 13 | LinearRegression_Rate | 160.47 | 648.98 | 106.97 | 0.9888 | 144.14 | 84.28 | 0.1 |
| 14 | Ridge_Rate | 160.51 | 649.00 | 107.01 | 0.9888 | 144.15 | 84.28 | 0.0 |
| 15 | RandomForest_Rate | 201.62 | 681.32 | 148.61 | 0.9643 | 190.70 | 131.31 | 7.2 |
| 16 | Median_RPM_Baseline | 255.08 | 689.52 | 203.07 | 0.9557 | 253.85 | 195.98 | 0.0 |

### Short-Haul (`<=100 mi`) & Target Formulation Distance Breakdown (`M6–M9` Dev CV)
- Across `(0, 100]` mi (`n=100`): `Hybrid_Huber_LightGBM` = **$25.11** MAE (`$9.84` normal MAE) vs `LightGBM_L1_RPM` = `$27.73` (`$12.32`), `LightGBM_L1_Rate` = `$31.68` (`$16.59`), `LightGBM_L1_LogRate` = `$32.48` (`$17.46`).

### Ensemble Correlation & Simplification Evidence (`M6–M9` Dev CV + Unseen-City Check)
- Prediction correlations: `LightGBM`–`CatBoost` = `0.999954`, `LightGBM`–`XGBoost` = `0.999864`, `CatBoost`–`XGBoost` = `0.999861`.
- Unseen-Pickup-City 8-Fold GroupKFold: `Hybrid_Huber_Ensemble` `$90.80` MAE (`$40.64` normal) vs `Hybrid_Huber_LightGBM` `$91.39` MAE (`$41.25` normal).
- **Decision:** Retain **`Hybrid_Huber_LightGBM`** (`HybridTrendGBDT(backend="lgbm")`) because it ranks #1 on `M6–M9` Dev CV, runs `4.3x` faster (`9.1s` vs `39.1s`), avoids redundant multi-library dependencies for virtually identical (`0.9999+`) predictions, and matches `M10` (`$93.06` vs `$93.01`).

---

## 5. Controlled Hyperparameter Tuning (`M6–M9` Dev CV)

| Config | `num_leaves` | `learning_rate` | `n_estimators` | `min_child_samples` | All MAE ($) | All RMSE ($) | Norm MAE ($) | Norm RMSE ($) | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `deeper_leaves63_lr04` | 63 | 0.04 | 600 | 30 | **110.25** | 639.48 | **55.97** | **81.11** | **Adopted** |
| `regularized_leaves31_mc60` | 31 | 0.05 | 600 | 60 | 110.33 | **639.40** | 56.06 | 81.26 | Runner-up |
| `default_leaves31_lr05` | 31 | 0.05 | 600 | 30 | 110.42 | 639.45 | 56.15 | 81.33 | Default |
| `shallower_leaves15_lr04` | 15 | 0.04 | 750 | 40 | 110.52 | 639.50 | 56.24 | 81.50 | Underfits |

---

## 6. Final Training, Inference & Official Scorer Verification

- **Final Model:** `HybridTrendGBDT(backend="lgbm")` trained on all `48,000` rows -> `models/final_hybrid_lgbm.joblib`.
- **Validation Predictions (`validation_predictions.csv`):** `12,000` rows, `min=$208.20`, `median=$2,062.36`, `mean=$2,385.34`, `max=$6,902.76`.
- **December Chart Predictions (`data/december_chart_inputs.csv`):** `31` rows, `min=$826.33`, `median=$839.94`, `mean=$839.65`, `max=$853.80`.
- **Official Scorer (`score.py`):** Exited with code `0`; generated `scorer_results/candidate_december.png`.
