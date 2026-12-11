"""Final training script for Spotter Freight Rate Prediction."""

from __future__ import annotations

import json
from pathlib import Path
import joblib

from src.data_loading import PROJECT_ROOT, load_train_test
from src.model import HybridTrendGBDT


MODELS_DIR = PROJECT_ROOT / "models"


def train_and_save_final_model(model_path: Path | None = None) -> Path:
    """Train final HybridTrendGBDT (Huber + LightGBM) model on all 48,000 development loads."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = model_path or (MODELS_DIR / "final_hybrid_lgbm.joblib")

    train_df = load_train_test()
    model = HybridTrendGBDT(backend="lgbm")
    model.fit(train_df)

    joblib.dump(model, out_path, compress=3)

    metadata = {
        "model_class": "HybridTrendGBDT",
        "backend": model.backend,
        "lgb_params": model.lgb_params,
        "training_rows": int(len(train_df)),
        "linear_features": model.linear_features,
        "tree_features": model.tree_features,
        "linear_intercept": float(model.linear_model.intercept_),
        "linear_coefficients": {
            name: float(coef)
            for name, coef in zip(model.linear_features, model.linear_model.coef_)
        },
        "excluded_features": ["load_id", "quote_signal"],
    }
    with open(MODELS_DIR / "final_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out_path


if __name__ == "__main__":
    saved = train_and_save_final_model()
    print(f"Saved final model to: {saved}")
