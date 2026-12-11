# Freight Rate Prediction Challenge

Production-ready machine learning solution for **Spotter's Freight Rate Prediction Challenge**, predicting shipment-level `posted_rate` across historical and future freight lanes.

## Key Engineering Highlights

- **Bimodal Target Outliers & RPM Formulation:** Exploratory audit revealed `98.59%` of training loads (`47,323 / 48,000`) sit within `$1.40–$3.60/mile`, alongside `1.41%` extreme multiplier anomalies (`< $1.20/mi` or `> $3.60/mi`). Modeling **rate per mile (`posted_rate / distance`)** with **distance-weighted L1 / Huber objectives** directly optimizes dollar MAE while preventing outlier corruption (`$117.77` RPM vs `$118.91` log-rate and `$119.47` direct-rate LightGBM Dev MAE, and superior across all distance bands including `<=100 mi` short hauls).
- **Negative Weight Sign-Flip Fix:** `292` training rows (`0.61%`) and `145` validation rows (`1.21%`) contain negative weights whose magnitudes (`|weight|`) match the positive weight distribution (`5,000–47,500 lb`). Cleaning via `abs(weight)` recovers payload signal (`$110.25` vs `$110.40` treating as missing; `$50.65` vs `$73.40` normal-core MAE on affected loads); missing weights (`0.63%` train, `1.38%` val) are imputed using training-fold equipment medians.
- **Temporal `market_index` Imputation:** Missing `market_index` values (`0.78%` train, `2.08%` val, and absent in December chart inputs) are imputed via a trend + annual + weekly Fourier model fitted strictly on training dates (`r = 0.898`, `MAE = 0.035` on observed Nov–Dec validation inputs).
- **`quote_signal` Exclusion:** `quote_signal` switches polarity across historical months (`+0.997` in Jan/Feb/Mar/Jun/Sep, `-0.994` in Apr/May/Jul/Oct, `-0.020` uncorrelated noise in Aug) and is absent from `december_chart_inputs.csv`. Including it misleads Random 5-fold CV (`$77.99` vs `$84.61` MAE) while degrading Chronological Dev CV (`$148.79` vs `$120.09` MAE).
- **Two-Stage Hybrid Architecture (`Hybrid_Huber_LightGBM`):** Standalone tree models cannot extrapolate linear time trends beyond October 2025. `HybridTrendGBDT(backend="lgbm")` pairs a **Stage-1 Huber Regressor** (`market_index_clean`, `t_scaled`, `100/distance`, `log(distance)`, `weight_10k`, `is_reefer`, `is_flatbed`) with a **Stage-2 LightGBM L1 residual model** (`num_leaves=63, lr=0.04`) on continuous spatial features that generalize to all **8 unseen validation cities**. Because LightGBM, CatBoost, and XGBoost Stage-2 predictions were `0.9999+` correlated and the 3-model ensemble did not beat LightGBM on `M6–M9` Dev CV (`$110.30` vs `$110.25`) at `4.3x` runtime, the simpler `Hybrid_Huber_LightGBM` model was retained.

## Validation Results (Dev Rolling CV `M6–M9` & Final Holdout `M10`)

| Model | Dev `M6–M9` All MAE ($) | Dev `M6–M9` Norm MAE ($) | Dev `M6–M9` All RMSE ($) | Dev `M6–M9` All R² | M10 Holdout All MAE ($) | M10 Holdout Norm MAE ($) | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid_Huber_LightGBM** | **110.25** | **55.97** | **639.48** | **0.825** | **93.06** | **32.33** | **9.1** |
| Hybrid_Huber_Ensemble | 110.30 | 56.02 | 639.46 | 0.825 | 93.01 | 32.30 | 39.1 |
| Hybrid_Huber_HistGBR | 110.67 | 56.39 | 639.54 | 0.825 | 93.79 | 33.11 | 11.8 |
| Hybrid_Huber_CatBoost | 110.69 | 56.41 | 639.53 | 0.825 | 93.42 | 32.72 | 21.7 |
| Hybrid_Huber_XGBoost | 111.06 | 56.78 | 639.72 | 0.825 | 93.60 | 32.90 | 8.3 |
| Huber_RPM | 117.60 | 63.39 | 640.93 | 0.824 | 105.12 | 44.63 | 0.4 |
| LightGBM_L1_RPM | 117.77 | 63.53 | 642.42 | 0.823 | 117.40 | 57.06 | 7.5 |
| LightGBM_L1_LogRate | 118.91 | 64.68 | 642.51 | 0.823 | 118.05 | 57.74 | 3.7 |
| LightGBM_L1_Rate | 119.47 | 65.23 | 642.85 | 0.823 | 116.57 | 56.23 | 3.6 |
| LinearRegression_Rate | 160.47 | 106.97 | 648.98 | 0.820 | 144.14 | 84.28 | 0.1 |
| Ridge_Rate | 160.51 | 107.01 | 649.00 | 0.820 | 144.15 | 84.28 | 0.0 |
| RandomForest_Rate | 201.62 | 148.61 | 681.32 | 0.801 | 190.70 | 131.31 | 7.2 |
| Median_RPM_Baseline | 255.08 | 203.07 | 689.52 | 0.796 | 253.85 | 195.98 | 0.0 |

*(Note: Normal-core R² for `Hybrid_Huber_LightGBM` is `0.9964` on `M6–M9` and `0.9988` on `M10` holdout. Unseen-Pickup-City 8-Fold GroupKFold MAE is `$91.39` all-load / `$41.25` normal-core.)*

## Repository Structure

```text
spotter-freight-rate-prediction/
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── eda.py
│   ├── model.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
├── models/
│   ├── final_hybrid_lgbm.joblib
│   └── final_model_metadata.json
├── reports/
│   ├── figures/
│   ├── EDA_SUMMARY.md
│   ├── eda_audit_summary.json
│   ├── evaluation_results.json
│   ├── prediction_summary.json
│   └── assessment_report.pdf
├── scorer_results/
│   └── candidate_december.png
├── project_documentation/
│   ├── PROJECT_NOTES.md
│   ├── PROJECT_FLOWCHART.md
│   ├── PROJECT_FLOWCHART.png
│   ├── PROJECT_FLOWCHART.pdf
│   ├── CONCEPTS_AND_DECISIONS.md
│   ├── EXPERIMENT_LOG.md
│   └── TECHNICAL_INTERVIEW_PREPARATION.md
├── validation_predictions.csv
├── score.py
├── requirements.txt
└── README.md
```

## Reproducing the End-to-End Pipeline

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Generate EDA audit summary and figures
python -m src.eda

# 3. Run validation comparisons, feature ablations, baselines, and holdout benchmark
python -m src.evaluate

# 4. Train final model on all 48,000 development loads
python -m src.train

# 5. Generate validation_predictions.csv and completed data/december_chart_inputs.csv
python -m src.predict

# 6. Validate outputs and generate December chart using the official scorer
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## GitHub Publication Instructions

```bash
cd spotter-freight-rate-prediction
git init
git add .
git commit -m "Spotter Freight Rate Prediction assessment solution"
git branch -M main
git remote add origin https://github.com/<your-username>/spotter-freight-rate-prediction.git
git push -u origin main
```
