# Project Workflow Flowchart

```mermaid
flowchart TD
    A["1. Inspect Original 8 Files & Record SHA256 Hashes"] --> B["2. Copy Working Files to spotter-freight-rate-prediction/data/"]
    B --> C["3. Data Audit & EDA (src/eda.py)"]
    C --> D{"Data Quality Findings"}
    D --> D1["Negative Weights (292 train, 145 val) -> Fix via abs(weight)"]
    D --> D2["Missing weight & market_index -> Eq median + Train Fourier model"]
    D --> D3["Bimodal RPM Outliers (1.41%) -> L1 / Huber loss in RPM space"]
    D --> D4["quote_signal flips polarity historically & absent in Dec -> Exclude"]
    D --> D5["8 Unseen Val Cities -> Continuous lat/lon & deltas, drop city IDs"]

    D1 & D2 & D3 & D4 & D5 --> E["4. Feature Engineering (src/feature_engineering.py)"]
    E --> F["5. Separated Validation Design (src/evaluate.py)"]
    F --> G{"Validation Splits"}
    G --> G1["Dev Rolling Chronological CV (M6-M9) for ablation & selection"]
    G --> G2["Month 10 (Oct 2025) Final Chronological Holdout"]
    G --> G3["Unseen-Pickup-City 8-Fold GroupKFold + Random 5-Fold Check"]

    G1 & G2 & G3 --> H["6. Baselines, Ablations (F0-F6) & 16-Model Benchmark"]
    H --> I{"Does 3-GBDT Ensemble Beat Single LightGBM?"}
    I -- "No (r=0.9999+, M6-M9: $110.25 vs $110.30, 4.3x slower)" --> J["Select Hybrid_Huber_LightGBM: Stage-1 Huber + Stage-2 LightGBM L1"]
    J --> K["7. Controlled Tuning on M6-M9 (num_leaves=63, lr=0.04)"]
    K --> L["8. Final Training on All 48,000 Loads (src/train.py)"]
    L --> M["Persist models/final_hybrid_lgbm.joblib"]
    M --> N["9. Inference (src/predict.py)"]
    N --> N1["validation_predictions.csv (12,000 rows aligned by load_id)"]
    N --> N2["data/december_chart_inputs.csv (31 daily rows)"]
    N1 & N2 --> O["10. Run Unmodified score.py"]
    O --> P{"All Checks Pass?"}
    P -- "Yes" --> Q["Generate scorer_results/candidate_december.png"]
    Q --> R["11. Fresh Venv Test, PDF Report, Interview Prep & Hash Check"]
```
