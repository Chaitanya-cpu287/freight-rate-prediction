"""Hybrid two-stage freight rate regression model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from src.feature_engineering import (
    CORE_TREE_FEATURES,
    LINEAR_TREND_FEATURES,
    engineer_features,
)
from src.preprocessing import FreightPreprocessor


@dataclass
class HybridTrendGBDT:
    """Two-stage freight rate model: Huber trend/market macro model + L1 GBDT spatial residual ensemble."""

    tree_features: list[str] = field(default_factory=lambda: list(CORE_TREE_FEATURES))
    linear_features: list[str] = field(default_factory=lambda: list(LINEAR_TREND_FEATURES))
    backend: str = "ensemble"  # "lgbm", "catboost", "xgb", "hgbr", or "ensemble"
    lgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "regression_l1",
            "n_estimators": 600,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "min_child_samples": 30,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.5,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbose": -1,
            "n_jobs": 4,
        }
    )
    cb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "loss_function": "MAE",
            "iterations": 750,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
            "random_seed": 42,
            "verbose": 0,
            "thread_count": 4,
            "allow_writing_files": False,
        }
    )
    xgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "reg:absoluteerror",
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.5,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": 4,
            "tree_method": "hist",
        }
    )
    hgbr_params: dict[str, Any] = field(
        default_factory=lambda: {
            "loss": "absolute_error",
            "max_iter": 350,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 25,
            "random_state": 42,
        }
    )
    blend_weights: tuple[float, float, float] = (0.4, 0.4, 0.2)

    preprocessor: FreightPreprocessor | None = None
    linear_model: HuberRegressor | None = None
    tree_models: dict[str, Any] = field(default_factory=dict)

    def fit(self, raw_train: pd.DataFrame) -> "HybridTrendGBDT":
        """Fit preprocessor, Stage-1 Huber macro/trend model, and Stage-2 L1 GBDT models."""
        self.preprocessor = FreightPreprocessor().fit(raw_train)
        clean_df = self.preprocessor.transform(raw_train)
        feat_df = engineer_features(clean_df, self.preprocessor.reference_date)

        y_rpm = (raw_train["posted_rate"] / raw_train["distance"]).to_numpy(dtype=float)
        weights = feat_df["distance"].to_numpy(dtype=float)

        # Stage 1: fit Huber model only on rows where market_index was observed to avoid imputation bias
        obs_mi = feat_df["market_index_was_missing"] == 0
        X_lin_obs = feat_df.loc[obs_mi, self.linear_features].to_numpy(dtype=float)
        self.linear_model = HuberRegressor(max_iter=1000, epsilon=1.35, alpha=0.01)
        self.linear_model.fit(X_lin_obs, y_rpm[obs_mi], sample_weight=weights[obs_mi])

        X_lin_all = feat_df[self.linear_features].to_numpy(dtype=float)
        stage1_pred = self.linear_model.predict(X_lin_all)
        residuals = y_rpm - stage1_pred

        # Stage 2: fit GBDT residual models in RPM space weighted by distance (= exact dollar MAE)
        X_tree = feat_df[self.tree_features]
        cat_cols = [c for c in ["eq_code"] if c in self.tree_features]
        self.tree_models = {}

        if self.backend in ("lgbm", "ensemble"):
            m_lgb = lgb.LGBMRegressor(**self.lgb_params)
            m_lgb.fit(
                X_tree,
                residuals,
                sample_weight=weights,
                categorical_feature=cat_cols or "auto",
            )
            self.tree_models["lgbm"] = m_lgb

        if self.backend in ("catboost", "ensemble"):
            m_cb = cb.CatBoostRegressor(**self.cb_params)
            m_cb.fit(
                X_tree,
                residuals,
                sample_weight=weights,
                cat_features=cat_cols or None,
            )
            self.tree_models["catboost"] = m_cb

        if self.backend in ("xgb", "ensemble"):
            m_xgb = xgb.XGBRegressor(**self.xgb_params)
            m_xgb.fit(X_tree, residuals, sample_weight=weights)
            self.tree_models["xgb"] = m_xgb

        if self.backend == "hgbr":
            m_hgbr = HistGradientBoostingRegressor(
                **self.hgbr_params, categorical_features=cat_cols or None
            )
            m_hgbr.fit(X_tree, residuals, sample_weight=weights)
            self.tree_models["hgbr"] = m_hgbr

        return self

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Predict posted_rate in dollars for any input dataframe."""
        if self.preprocessor is None or self.linear_model is None or not self.tree_models:
            raise RuntimeError("HybridTrendGBDT must be fitted before predict().")

        clean_df = self.preprocessor.transform(raw_df)
        feat_df = engineer_features(clean_df, self.preprocessor.reference_date)

        X_lin = feat_df[self.linear_features].to_numpy(dtype=float)
        pred_rpm = self.linear_model.predict(X_lin)

        X_tree = feat_df[self.tree_features]
        if self.backend == "ensemble":
            w_lgb, w_cb, w_xgb = self.blend_weights
            res_pred = (
                w_lgb * self.tree_models["lgbm"].predict(X_tree)
                + w_cb * self.tree_models["catboost"].predict(X_tree)
                + w_xgb * self.tree_models["xgb"].predict(X_tree)
            )
        else:
            res_pred = self.tree_models[self.backend].predict(X_tree)

        pred_rate = (pred_rpm + res_pred) * feat_df["distance"].to_numpy(dtype=float)
        return np.maximum(pred_rate, 1.0)
