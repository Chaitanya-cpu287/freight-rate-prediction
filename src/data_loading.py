"""Data loading utilities for the Spotter Freight Rate Prediction project."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_train_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load labeled development dataset with parsed dates."""
    df = pd.read_csv(data_dir / "train_test.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_validation(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load unlabeled validation dataset with parsed dates."""
    df = pd.read_csv(data_dir / "validation.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_validation_template(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load validation predictions template."""
    return pd.read_csv(data_dir / "validation_predictions_template.csv")


def load_december_inputs(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load December fixed-route chart inputs with parsed dates."""
    df = pd.read_csv(data_dir / "december_chart_inputs.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df
