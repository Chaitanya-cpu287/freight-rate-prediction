"""Feature engineering for Spotter Freight Rate Prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import EQUIPMENT_CATEGORIES


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    radius = 3958.7613
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius * np.arcsin(np.sqrt(a))


CORE_TREE_FEATURES = [
    "distance",
    "inv_dist",
    "log_dist",
    "eq_code",
    "abs_weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "market_index_clean",
]

GEO_EXTRA_FEATURES = [
    "haversine",
    "dist_diff",
    "dist_ratio",
    "bearing",
]

WEIGHT_INTERACTION_FEATURES = [
    "weight_per_mile",
    "weight_sq",
    "weight_x_log_dist",
]

EQ_INTERACTION_FEATURES = [
    "is_reefer",
    "is_flatbed",
    "reefer_x_dist",
    "flatbed_x_dist",
    "reefer_x_weight",
    "flatbed_x_weight",
]

LINEAR_TREND_FEATURES = [
    "market_index_clean",
    "t_scaled",
    "inv_dist_scaled",
    "log_dist",
    "weight_10k",
    "is_reefer",
    "is_flatbed",
]


def engineer_features(df: pd.DataFrame, reference_date: pd.Timestamp) -> pd.DataFrame:
    """Build engineered freight, geographic, and temporal features without target leakage."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Equipment encodings
    out["eq_code"] = pd.Categorical(out["equipment"], categories=EQUIPMENT_CATEGORIES).codes
    out["is_reefer"] = (out["equipment"] == "Reefer").astype(float)
    out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(float)

    # Distance nonlinearities
    dist = out["distance"].astype(float)
    out["inv_dist"] = 1.0 / dist
    out["inv_dist_scaled"] = 100.0 / dist
    out["log_dist"] = np.log(dist)

    # Geographic & directional features
    out["haversine"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["dist_diff"] = dist - out["haversine"]
    out["dist_ratio"] = dist / np.maximum(out["haversine"], 1.0)
    out["dlat"] = out["delivery_lat"] - out["pickup_lat"]
    out["dlon"] = out["delivery_lon"] - out["pickup_lon"]
    out["bearing"] = np.arctan2(out["dlon"], out["dlat"])

    # Weight & equipment interaction features
    w = out["abs_weight"].astype(float)
    out["weight_10k"] = w / 10_000.0
    out["weight_per_mile"] = w / dist
    out["weight_sq"] = out["weight_10k"] ** 2
    out["weight_x_log_dist"] = out["weight_10k"] * out["log_dist"]
    out["reefer_x_dist"] = out["is_reefer"] * out["log_dist"]
    out["flatbed_x_dist"] = out["is_flatbed"] * out["log_dist"]
    out["reefer_x_weight"] = out["is_reefer"] * out["weight_10k"]
    out["flatbed_x_weight"] = out["is_flatbed"] * out["weight_10k"]

    # Temporal features
    out["t_days"] = (out["date"] - reference_date).dt.days.astype(float)
    out["t_scaled"] = out["t_days"] / 100.0
    out["month"] = out["date"].dt.month
    out["dow"] = out["date"].dt.dayofweek
    out["dom"] = out["date"].dt.day
    out["is_weekend"] = (out["dow"] >= 5).astype(float)
    out["sin_wk"] = np.sin(2.0 * np.pi * out["dow"] / 7.0)
    out["cos_wk"] = np.cos(2.0 * np.pi * out["dow"] / 7.0)

    return out
