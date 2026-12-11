"""Inference script for Spotter validation and December chart predictions."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.data_loading import (
    DATA_DIR,
    PROJECT_ROOT,
    load_december_inputs,
    load_validation,
    load_validation_template,
)


DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "final_hybrid_lgbm.joblib"


def generate_predictions(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    """Load persisted model and generate validation_predictions.csv and December predictions."""
    model = joblib.load(model_path)

    # 1. Main validation predictions (12,000 loads aligned strictly by load_id)
    val_df = load_validation(DATA_DIR)
    tmpl_df = load_validation_template(DATA_DIR)

    val_preds = model.predict(val_df)
    pred_map = pd.Series(val_preds, index=val_df["load_id"].astype(str))

    out_val = tmpl_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map).round(2)

    if len(out_val) != 12_000:
        raise ValueError(f"Expected 12,000 validation rows, got {len(out_val)}")
    if out_val["predicted_rate"].isna().any() or (out_val["predicted_rate"] <= 0).any():
        raise ValueError("Invalid or non-positive validation predictions detected.")

    val_out_path = PROJECT_ROOT / "validation_predictions.csv"
    out_val.to_csv(val_out_path, index=False)

    # 2. December fixed-route daily predictions (31 rows)
    dec_df = load_december_inputs(DATA_DIR)
    dec_preds = model.predict(dec_df)

    out_dec = pd.read_csv(DATA_DIR / "december_chart_inputs.csv")
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(out_dec.columns) != expected_cols:
        raise ValueError(f"Unexpected columns in december_chart_inputs.csv: {list(out_dec.columns)}")

    out_dec["predicted_rate"] = np.round(dec_preds, 2)
    if len(out_dec) != 31 or out_dec["predicted_rate"].isna().any() or (out_dec["predicted_rate"] <= 0).any():
        raise ValueError("Invalid December predictions detected.")

    dec_out_path = DATA_DIR / "december_chart_inputs.csv"
    out_dec.to_csv(dec_out_path, index=False)

    summary = {
        "model_path": str(model_path.relative_to(PROJECT_ROOT)) if model_path.is_relative_to(PROJECT_ROOT) else model_path.name,
        "validation_predictions_path": "validation_predictions.csv",
        "validation_rows": int(len(out_val)),
        "validation_summary": {
            "min": float(out_val["predicted_rate"].min()),
            "median": float(out_val["predicted_rate"].median()),
            "mean": float(out_val["predicted_rate"].mean()),
            "max": float(out_val["predicted_rate"].max()),
        },
        "december_predictions_path": "data/december_chart_inputs.csv",
        "december_rows": int(len(out_dec)),
        "december_summary": {
            "min": float(out_dec["predicted_rate"].min()),
            "median": float(out_dec["predicted_rate"].median()),
            "mean": float(out_dec["predicted_rate"].mean()),
            "max": float(out_dec["predicted_rate"].max()),
        },
    }
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    info = generate_predictions()
    print(json.dumps(info, indent=2))
