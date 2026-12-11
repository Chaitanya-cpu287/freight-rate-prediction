"""Leak-free preprocessing for Spotter Freight Rate Prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]


def _fourier_design_matrix(dates: pd.Series, ref_date: pd.Timestamp) -> np.ndarray:
    """Create trend + annual + weekly Fourier features for market_index imputation."""
    t = (pd.to_datetime(dates) - ref_date).dt.days.to_numpy(dtype=float)
    dow = pd.to_datetime(dates).dt.dayofweek.to_numpy(dtype=float)
    return np.column_stack(
        [
            np.ones(len(t)),
            t,
            np.sin(2.0 * np.pi * t / 365.25),
            np.cos(2.0 * np.pi * t / 365.25),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
        ]
    )


@dataclass
class FreightPreprocessor:
    """Fit-transform preprocessor preserving strict train-only statistics."""

    reference_date: pd.Timestamp | None = None
    weight_medians_by_eq: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 31493.5
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    market_index_coef: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "FreightPreprocessor":
        """Learn imputation statistics, city coordinates, and market_index temporal model."""
        dates = pd.to_datetime(df["date"])
        self.reference_date = dates.min()

        # Learn city -> (lat, lon) mapping from training fold
        coords: dict[str, tuple[float, float]] = {}
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            p_map = (
                df.dropna(subset=["pickup_lat", "pickup_lon"])
                .groupby("pickup")[["pickup_lat", "pickup_lon"]]
                .first()
            )
            for city, row in p_map.iterrows():
                coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            d_map = (
                df.dropna(subset=["delivery_lat", "delivery_lon"])
                .groupby("delivery")[["delivery_lat", "delivery_lon"]]
                .first()
            )
            for city, row in d_map.iterrows():
                coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
        self.city_coords = coords

        # Learn positive weight medians by equipment
        abs_w = df["weight"].abs()
        self.global_weight_median = float(abs_w.dropna().median())
        self.weight_medians_by_eq = (
            abs_w.groupby(df["equipment"]).median().dropna().to_dict()
        )

        # Learn daily market_index Fourier forecaster (used to impute missing/absent market_index)
        mi_df = df.dropna(subset=["market_index"]).copy()
        daily = mi_df.groupby("date")["market_index"].mean().reset_index()
        X_mi = _fourier_design_matrix(daily["date"], self.reference_date)
        y_mi = daily["market_index"].to_numpy(dtype=float)
        self.market_index_coef, *_ = np.linalg.lstsq(X_mi, y_mi, rcond=None)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning, sign correction, coordinate lookup, and leak-free imputation."""
        if self.reference_date is None or self.market_index_coef is None:
            raise RuntimeError("FreightPreprocessor must be fitted before transform().")

        out = df.copy()
        out["date"] = pd.to_datetime(out["date"])

        # Populate missing coordinate columns (e.g. december_chart_inputs.csv) from city lookup
        for prefix in ["pickup", "delivery"]:
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in out.columns or lon_col not in out.columns:
                unknown = sorted(set(out[prefix].astype(str)) - set(self.city_coords))
                if unknown:
                    raise ValueError(f"Missing coordinates for unseen {prefix} cities: {unknown}")
                out[lat_col] = out[prefix].map(lambda c: self.city_coords[c][0])
                out[lon_col] = out[prefix].map(lambda c: self.city_coords[c][1])
            else:
                miss_lat = out[lat_col].isna() | out[lon_col].isna()
                if miss_lat.any():
                    unknown = sorted(set(out.loc[miss_lat, prefix].astype(str)) - set(self.city_coords))
                    if unknown:
                        raise ValueError(f"Missing coordinates for unseen {prefix} cities: {unknown}")
                    out.loc[miss_lat, lat_col] = out.loc[miss_lat, prefix].map(
                        lambda c: self.city_coords[c][0]
                    )
                    out.loc[miss_lat, lon_col] = out.loc[miss_lat, prefix].map(
                        lambda c: self.city_coords[c][1]
                    )

        # Weight cleaning: fix negative sign-flip error and impute missing by equipment median
        out["weight_was_negative"] = (out["weight"] < 0).astype(int)
        out["weight_was_missing"] = out["weight"].isna().astype(int)
        abs_w = out["weight"].abs()
        eq_fill = out["equipment"].map(self.weight_medians_by_eq).fillna(self.global_weight_median)
        out["abs_weight"] = abs_w.fillna(eq_fill).astype(float)

        # Market index imputation using train-fitted Fourier temporal model
        X_mi = _fourier_design_matrix(out["date"], self.reference_date)
        mi_forecast = np.clip(X_mi @ self.market_index_coef, 0.65, 1.50)
        if "market_index" not in out.columns:
            out["market_index_was_missing"] = 1
            out["market_index_clean"] = mi_forecast
        else:
            miss_mi = out["market_index"].isna()
            out["market_index_was_missing"] = miss_mi.astype(int)
            out["market_index_clean"] = out["market_index"].to_numpy(dtype=float).copy()
            out.loc[miss_mi, "market_index_clean"] = mi_forecast[miss_mi]

        return out
