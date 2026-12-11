# Exploratory Data Analysis (EDA) Summary

Structured findings from [src/eda.py](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/src/eda.py) and [reports/eda_audit_summary.json](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/eda_audit_summary.json) on `data/train_test.csv` (48,000 rows), `data/validation.csv` (12,000 rows), and `data/december_chart_inputs.csv` (31 rows).

---

## 1. Freight-Rate Distribution
- **Observation:** `posted_rate` is strongly right-skewed (`mean = $2,373.98`, `median = $2,030.76`, `std = $1,486.49`, `min = $57.22`, `max = $25,533.00`, `skew = 1.902`). Rate per mile (`RPM = posted_rate / distance`) is tightly concentrated for `98.59%` of shipments (`47,323 / 48,000` inside `[1.40, 3.60] $/mile`), with two outlier tails: `335` loads (`0.70%`) below `$1.20/mi` (down to `$0.33/mi`) and `340` loads (`0.71%`) spiking between `$4.06` and `$14.13/mi`.
- **Supporting Evidence:** [01_target_and_rpm_distribution.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/01_target_and_rpm_distribution.png); outlier rates stay uniform across all 10 months (`0.50%–0.84%` per month).
- **Why It Matters:** Extreme `$15k–$25k` target spikes distort squared-error (MSE) loss and pull predictions upward across normal shipments.
- **Modelling Implication:** Predict `RPM` with L1 (`MAE`) / Huber objectives weighted by `distance`, which optimizes exact dollar MAE while ignoring unexplainable target corruption.

## 2. Distance vs. Freight Rate
- **Observation:** `posted_rate` scales strongly with `distance` (`r = 0.9085`), while `RPM` decreases nonlinearly with distance (`r = -0.3346`). Provided `distance` has a hard `70.0`-mile minimum floor in both train and validation.
- **Supporting Evidence:** [02_distance_vs_rate_and_rpm.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/02_distance_vs_rate_and_rpm.png); Dry Van median `RPM` drops from `$2.634/mi` (`<=250 mi`) to `$2.108/mi` (`500–1,000 mi`) and `$1.821/mi` (`>2,200 mi`).
- **Why It Matters:** Fixed dispatch/pickup overhead raises per-mile pricing on short hauls, while linehaul rates taper on long hauls.
- **Modelling Implication:** Model `RPM` rather than raw `posted_rate`, and include `1/distance` and `log(distance)` to capture fixed-fee and tapering geometry cleanly.

## 3. Weight vs. Freight Rate & Negative Weight Anomaly
- **Observation:** `292` training rows (`0.61%`) and `145` validation rows (`1.21%`) have negative weights (`-47,500` to `-5,000` lb), and `300` train (`0.63%`) / `165` validation (`1.38%`) rows have missing weights. Within controlled distance bands (`800–1,200 mi` Dry Van), `abs(weight)` correlates positively with `RPM` (`r = +0.4728`).
- **Supporting Evidence:** [03_weight_sign_anomaly_and_effect.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/03_weight_sign_anomaly_and_effect.png); `|negative weight|` (`mean 31,724 lb`, `median 31,822 lb`) matches positive weights (`mean 31,415 lb`, `median 31,494 lb`), and out-of-sample pricing residuals on negative rows using `abs(weight)` have median `+$1.20`.
- **Why It Matters:** Dropping negative weights wastes valid data, and replacing them with zero would severely underpredict payload surcharges.
- **Modelling Implication:** Clean negative weights with `abs(weight)` and impute missing weights using training-fold equipment medians.

## 4. Equipment-Wise Freight Rates
- **Observation:** Equipment counts are balanced consistently across train and validation (`Dry Van 56.7% / 56.5%`, `Reefer 25.1% / 25.4%`, `Flatbed 18.2% / 18.1%`). Average `RPM` follows `Dry Van ($2.115) < Flatbed ($2.295) < Reefer ($2.383)`.
- **Supporting Evidence:** [04_equipment_by_distance_rpm.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/04_equipment_by_distance_rpm.png); the ordering persists uniformly across every distance bucket and weight quintile.
- **Why It Matters:** Equipment type adds a strong, stable pricing tier (~`+$0.16/mi` Flatbed, ~`+$0.25/mi` Reefer over Dry Van).
- **Modelling Implication:** Include explicit equipment indicators in Stage-1 Huber regression and categorical `eq_code` in Stage-2 GBDTs.

## 5. Market Index vs. Freight Rate
- **Observation:** `market_index` ranges from `0.676` to `1.468` in train (`mean 1.083`) and shifts down to `0.724–1.099` (`mean 0.927`) in Nov–Dec validation. Within-day std is `0.025` vs between-day std `0.167`.
- **Supporting Evidence:** [05_temporal_and_market_index_patterns.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/05_temporal_and_market_index_patterns.png); daily `market_index` correlates at `r = 0.701` with static-detrended daily `RPM` and tracks the Mon–Sun weekly cycle (peaking Thu at `1.179`, troughing Sun at `0.989`). Missingness increases from `0.78%` (train) to `2.08%` (val) and `100%` absent in `december_chart_inputs.csv`.
- **Why It Matters:** Global median imputation (`1.0558`) would severely overestimate `market_index` on missing Nov–Dec rows and flatten December's daily chart.
- **Modelling Implication:** Impute missing/absent `market_index` using a training-fitted Fourier temporal model (`trend + annual + weekly`, `r = 0.898`, `MAE = 0.035` on observed Nov–Dec validation inputs).

## 6. Quote Signal vs. Freight Rate (Regime-Switching Trap)
- **Observation:** `quote_signal` switches behavior abruptly at month boundaries: `r = +0.996 to +0.997` with `RPM` in Jan, Feb, Mar, Jun, Sep; inverted (`quote_signal ≈ 4.15 - RPM`, `r = -0.993 to -0.994`) in Apr, May, Jul, Oct; and uncorrelated noise in Aug (`r = -0.020`).
- **Supporting Evidence:** [06_quote_signal_regime_trap.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/06_quote_signal_regime_trap.png); because `validation.csv` has no `posted_rate` target, we do not claim what its relationship with unknown Nov–Dec targets is—and `quote_signal` is absent from `december_chart_inputs.csv`.
- **Why It Matters:** Random CV lets trees memorize month-by-month polarity flips, creating an illusion of accuracy (`$77.99` vs `$84.61` MAE) that degrades labeled out-of-time chronological CV (`$148.79` vs `$120.09` Dev Rolling CV MAE).
- **Modelling Implication:** Exclude `quote_signal` completely based on labeled chronological CV evidence and schema availability, and rely on chronological validation to catch non-stationary signal traps.

## 7. Monthly Pricing Patterns
- **Observation:** After removing static shipment features and `market_index`, daily `RPM` still exhibits an upward drift (~`+$0.042/mi` per 100 days from Jan to Oct), explaining why September–October rates remained higher than January–February despite similar `market_index` (~`0.90–0.96`).
- **Supporting Evidence:** [05_temporal_and_market_index_patterns.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/05_temporal_and_market_index_patterns.png) and `HuberRegressor` Stage-1 coefficient (`t_scaled = +0.0421`).
- **Why It Matters:** Pure tree models cannot extrapolate a linear time trend beyond October 31, causing systematic underprediction in future months (`$117.77–$122.89` Dev CV MAE across standalone RPM GBDTs vs `$110.25` hybrid).
- **Modelling Implication:** Separate temporal extrapolation into a Stage-1 linear Huber model (`t_scaled` + `market_index_clean`) before fitting Stage-2 GBDT residuals.

## 8. Geographic Distribution & Unseen Cities
- **Observation:** `train_test.csv` covers `64` cities while `validation.csv` covers `72` cities (`8` unseen: `Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego`). Outbound `RPM` shows clear regional gradients: Southeast/Midwest hubs (`Chattanooga $2.29/mi`, `Atlanta $2.29/mi`, `Memphis $2.28/mi`) price higher than West Coast backhaul origins (`Reno $1.95/mi`, `San Francisco $1.96/mi`).
- **Supporting Evidence:** [07_geography_and_distance_comparison.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/07_geography_and_distance_comparison.png); every city has a unique 1-to-1 `(lat, lon)`.
- **Why It Matters:** Models keyed on discrete city IDs cannot leverage city-specific effects on the `1,461` validation rows involving unseen routes/cities.
- **Modelling Implication:** Use continuous coordinates (`pickup_lat/lon`, `delivery_lat/lon`) and directional deltas (`dlat`, `dlon`), validated via Unseen-Pickup-City 8-Fold GroupKFold (`$91.39` MAE for `Hybrid_Huber_LightGBM`).

## 9. Route-Level Pricing & Distance Comparison
- **Observation:** Provided `distance` correlates at `r = 0.9995` with Haversine distance (`median ratio 1.182x`), except on a few close-coordinate pairs floored at `70.0` miles (e.g., `New Orleans–Shreveport` has Haversine `7.27 mi` vs provided `70.0 mi`; `New York–Allentown` in validation has Haversine `0.89 mi` vs `70.0 mi`).
- **Supporting Evidence:** [07_geography_and_distance_comparison.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/07_geography_and_distance_comparison.png); adding Haversine/ratio features (`F5`) slightly degraded Dev Rolling CV MAE (`$110.30` vs `$110.25`).
- **Why It Matters:** Pricing follows provided commercial `distance`, while extreme `distance/haversine` ratios (`9.6x` train, `78.5x` val) act as noise in tree splits.
- **Modelling Implication:** Retain provided `distance`, `1/distance`, and `log(distance)` and omit redundant Haversine ratios.

## 10. Feature Relationships & Correlations
- **Observation:** Across all loads, `distance` dominates raw `posted_rate` (`r = 0.9085`), masking secondary effects. Within fixed distance bands (`800–1,200 mi` normal core across all equipment types), `RPM` correlates with `abs_weight` (`r = +0.31`), `market_index` (`r = +0.28`), and `distance` (`r = -0.19`), rising to `r = +0.473` (`abs_weight`) and `r = +0.466` (`market_index`) within Dry Van `800–1,200 mi`.
- **Supporting Evidence:** [08_correlation_heatmap.png](file:///c:/Users/venum/OneDrive/Desktop/Spotter/spotter-freight-rate-prediction/reports/figures/08_correlation_heatmap.png).
- **Why It Matters:** Inspecting overall correlations alone would falsely suggest `weight` and `market_index` are weak predictors (`r = 0.041` and `0.034` with raw rate).
- **Modelling Implication:** Always evaluate feature correlations in normalized `RPM` space and within controlled haul-length bands.
