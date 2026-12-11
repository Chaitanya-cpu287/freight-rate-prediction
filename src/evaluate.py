"""Comprehensive validation, feature ablation, model comparison, and error analysis."""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from src.data_loading import PROJECT_ROOT, load_train_test
from src.feature_engineering import (
    CORE_TREE_FEATURES,
    EQ_INTERACTION_FEATURES,
    GEO_EXTRA_FEATURES,
    WEIGHT_INTERACTION_FEATURES,
    engineer_features,
)
from src.preprocessing import FreightPreprocessor
from src.model import HybridTrendGBDT


REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DEV_MONTHS = [6, 7, 8, 9]
FINAL_HOLDOUT_MONTH = 10


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, distance: np.ndarray) -> dict[str, float]:
    """Compute overall and normal-core metrics (reporting full dataset honestly alongside clean diagnostics)."""
    rpm = y_true / distance
    norm_mask = (rpm >= 1.4) & (rpm <= 3.6)
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "norm_n": int(norm_mask.sum()),
        "norm_mae": float(mean_absolute_error(y_true[norm_mask], y_pred[norm_mask])),
        "norm_rmse": float(root_mean_squared_error(y_true[norm_mask], y_pred[norm_mask])),
        "norm_r2": float(r2_score(y_true[norm_mask], y_pred[norm_mask])),
    }


def run_validation_methodology_comparison(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compare Random 5-Fold CV vs Dev Rolling Chronological CV with and without quote_signal."""
    rows = []

    def eval_lgb_fold(tr: pd.DataFrame, va: pd.DataFrame, use_quote_signal: bool) -> dict[str, float]:
        prep = FreightPreprocessor().fit(tr)
        tr_f = engineer_features(prep.transform(tr), prep.reference_date)
        va_f = engineer_features(prep.transform(va), prep.reference_date)
        feats = list(CORE_TREE_FEATURES) + ["t_scaled", "month", "dow"]
        if use_quote_signal:
            feats = feats + ["quote_signal"]
            tr_f["quote_signal"] = tr["quote_signal"].to_numpy()
            va_f["quote_signal"] = va["quote_signal"].to_numpy()
        y_rpm = (tr["posted_rate"] / tr["distance"]).to_numpy()
        m = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=400, learning_rate=0.05,
            num_leaves=31, random_state=42, verbose=-1, n_jobs=4,
        )
        m.fit(tr_f[feats], y_rpm, sample_weight=tr_f["distance"].to_numpy(), categorical_feature=["eq_code"])
        pred = m.predict(va_f[feats]) * va_f["distance"].to_numpy()
        return compute_metrics(va["posted_rate"].to_numpy(), pred, va["distance"].to_numpy())

    # 1. Random 5-Fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for use_qs in [False, True]:
        fold_metrics = []
        for tr_i, va_i in kf.split(train_df):
            fold_metrics.append(eval_lgb_fold(train_df.iloc[tr_i], train_df.iloc[va_i], use_qs))
        agg = pd.DataFrame(fold_metrics).mean().to_dict()
        rows.append({"scheme": "Random 5-Fold CV", "quote_signal": use_qs, **agg})

    # 2. Development Rolling Chronological CV (months 6..9)
    months = train_df["date"].dt.month
    for use_qs in [False, True]:
        fold_metrics = []
        for m_val in DEV_MONTHS:
            tr = train_df[months < m_val]
            va = train_df[months == m_val]
            fold_metrics.append(eval_lgb_fold(tr, va, use_qs))
        agg = pd.DataFrame(fold_metrics).mean().to_dict()
        rows.append({"scheme": "Dev Rolling Chronological CV (M6-M9)", "quote_signal": use_qs, **agg})

    # 3. Unseen-City 8-Fold GroupKFold (mirrors 8 unseen cities in validation.csv)
    rng = np.random.RandomState(42)
    cities = np.array(sorted(train_df["pickup"].unique()))
    rng.shuffle(cities)
    city_to_grp = {c: i % 8 for i, c in enumerate(cities)}
    groups = train_df["pickup"].map(city_to_grp).to_numpy()
    gkf = GroupKFold(n_splits=8)
    fold_metrics = []
    for tr_i, va_i in gkf.split(train_df, groups=groups):
        fold_metrics.append(eval_lgb_fold(train_df.iloc[tr_i], train_df.iloc[va_i], False))
    agg = pd.DataFrame(fold_metrics).mean().to_dict()
    rows.append({"scheme": "Unseen-Pickup-City 8-Fold GroupKFold", "quote_signal": False, **agg})

    return pd.DataFrame(rows)


def run_negative_weight_comparison(train_df: pd.DataFrame) -> pd.DataFrame:
    """Compare negative-weight handling strategies on Dev Rolling Chronological CV (M6-M9)."""
    months = train_df["date"].dt.month
    strategies = ["abs_weight", "treat_as_missing", "drop_negative_rows"]
    rows = []

    for strat in strategies:
        fold_metrics = []
        for m_val in DEV_MONTHS:
            tr = train_df[months < m_val].copy()
            va = train_df[months == m_val].copy()
            if strat == "drop_negative_rows":
                tr = tr[tr["weight"].isna() | (tr["weight"] >= 0)].copy()
            elif strat == "treat_as_missing":
                tr.loc[tr["weight"] < 0, "weight"] = np.nan
                va.loc[va["weight"] < 0, "weight"] = np.nan

            hm = HybridTrendGBDT(backend="lgbm")
            hm.fit(tr)
            pred = hm.predict(va)
            fold_metrics.append(compute_metrics(va["posted_rate"].to_numpy(), pred, va["distance"].to_numpy()))

        agg = pd.DataFrame(fold_metrics).mean().to_dict()
        print(f"  neg_weight strategy {strat}: MAE={agg['mae']:.2f}, norm_MAE={agg['norm_mae']:.2f}", flush=True)
        rows.append({"strategy": strat, **agg})

    return pd.DataFrame(rows)


def run_feature_ablation(train_df: pd.DataFrame) -> pd.DataFrame:
    """Run controlled feature-group ablation on Dev Rolling Chronological CV (M6-M9)."""
    months = train_df["date"].dt.month
    ablation_specs = [
        ("F0_raw_cleaned", ["distance", "eq_code", "abs_weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index_clean"], False, False),
        ("F1_plus_dist_dir_geo", CORE_TREE_FEATURES, False, False),
        ("F2_plus_extra_geo_hav", CORE_TREE_FEATURES + GEO_EXTRA_FEATURES, False, False),
        ("F3_plus_city_codes", CORE_TREE_FEATURES + ["p_code", "d_code"], False, True),
        ("F4_hybrid_trend_plus_core", CORE_TREE_FEATURES, True, False),
        ("F5_hybrid_plus_extra_geo", CORE_TREE_FEATURES + GEO_EXTRA_FEATURES, True, False),
        ("F6_hybrid_plus_weight_eq_inter", CORE_TREE_FEATURES + WEIGHT_INTERACTION_FEATURES + EQ_INTERACTION_FEATURES, True, False),
    ]

    rows = []
    for name, feats, use_hybrid, add_city_codes in ablation_specs:
        fold_metrics = []
        for m_val in DEV_MONTHS:
            tr = train_df[months < m_val].copy()
            va = train_df[months == m_val].copy()
            if use_hybrid:
                model = HybridTrendGBDT(backend="lgbm", tree_features=list(feats))
                model.fit(tr)
                pred = model.predict(va)
            else:
                prep = FreightPreprocessor().fit(tr)
                tr_f = engineer_features(prep.transform(tr), prep.reference_date)
                va_f = engineer_features(prep.transform(va), prep.reference_date)
                cats = ["eq_code"]
                if add_city_codes:
                    p_cats = sorted(tr["pickup"].unique())
                    d_cats = sorted(tr["delivery"].unique())
                    tr_f["p_code"] = pd.Categorical(tr["pickup"], categories=p_cats).codes
                    va_f["p_code"] = pd.Categorical(va["pickup"], categories=p_cats).codes
                    tr_f["d_code"] = pd.Categorical(tr["delivery"], categories=d_cats).codes
                    va_f["d_code"] = pd.Categorical(va["delivery"], categories=d_cats).codes
                    cats.extend(["p_code", "d_code"])
                y_rpm = (tr["posted_rate"] / tr["distance"]).to_numpy()
                m = lgb.LGBMRegressor(
                    objective="regression_l1", n_estimators=600, learning_rate=0.04,
                    num_leaves=63, min_child_samples=30, subsample=0.85, subsample_freq=1,
                    colsample_bytree=0.9, reg_alpha=0.5, reg_lambda=1.0, random_state=42,
                    verbose=-1, n_jobs=4,
                )
                m.fit(tr_f[feats], y_rpm, sample_weight=tr_f["distance"].to_numpy(), categorical_feature=cats)
                pred = m.predict(va_f[feats]) * va_f["distance"].to_numpy()
            fold_metrics.append(compute_metrics(va["posted_rate"].to_numpy(), pred, va["distance"].to_numpy()))
        agg = pd.DataFrame(fold_metrics).mean().to_dict()
        print(f"  ablation {name}: MAE={agg['mae']:.2f}, norm_MAE={agg['norm_mae']:.2f}", flush=True)
        rows.append({"experiment": name, **agg})

    return pd.DataFrame(rows)


def _fit_and_predict_all_models(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit all baseline and candidate models on `tr` and return predictions + fit durations on `va`."""
    prep = FreightPreprocessor().fit(tr)
    tr_f = engineer_features(prep.transform(tr), prep.reference_date)
    va_f = engineer_features(prep.transform(va), prep.reference_date)

    y_rate = tr["posted_rate"].to_numpy()
    y_rpm = (tr["posted_rate"] / tr["distance"]).to_numpy()
    w_tr = tr_f["distance"].to_numpy()
    va_dist = va_f["distance"].to_numpy()

    lin_cols = [
        "distance", "abs_weight", "market_index_clean", "t_scaled", "is_reefer", "is_flatbed",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
    ]
    rpm_lin_cols = [
        "market_index_clean", "t_scaled", "inv_dist_scaled", "log_dist", "weight_10k",
        "is_reefer", "is_flatbed", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    ]
    tree_cols = list(CORE_TREE_FEATURES)

    preds: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    # 1. Trivial training-set median RPM baseline
    t0 = time.perf_counter()
    median_rpm = float(np.median(y_rpm))
    preds["Median_RPM_Baseline"] = np.full(len(va_f), median_rpm) * va_dist
    timings["Median_RPM_Baseline"] = time.perf_counter() - t0

    # 2. Simple Linear Regression on posted_rate
    t0 = time.perf_counter()
    lr = LinearRegression()
    lr.fit(tr_f[lin_cols], y_rate)
    preds["LinearRegression_Rate"] = np.maximum(lr.predict(va_f[lin_cols]), 1.0)
    timings["LinearRegression_Rate"] = time.perf_counter() - t0

    # 3. Ridge on posted_rate
    t0 = time.perf_counter()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(tr_f[lin_cols], y_rate)
    preds["Ridge_Rate"] = np.maximum(ridge.predict(va_f[lin_cols]), 1.0)
    timings["Ridge_Rate"] = time.perf_counter() - t0

    # 4. Huber on RPM
    t0 = time.perf_counter()
    huber = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    huber.fit(tr_f[rpm_lin_cols], y_rpm, huberregressor__sample_weight=w_tr)
    preds["Huber_RPM"] = np.maximum(huber.predict(va_f[rpm_lin_cols]) * va_dist, 1.0)
    timings["Huber_RPM"] = time.perf_counter() - t0

    # 5. Random Forest on posted_rate
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=80, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=4)
    rf.fit(tr_f[lin_cols], y_rate)
    preds["RandomForest_Rate"] = np.maximum(rf.predict(va_f[lin_cols]), 1.0)
    timings["RandomForest_Rate"] = time.perf_counter() - t0

    # 6. Direct posted_rate LightGBM (for Direct-Rate vs Log-Rate vs RPM comparison)
    t0 = time.perf_counter()
    m_lgb_rate = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=600, learning_rate=0.04, num_leaves=63,
        min_child_samples=30, subsample=0.85, subsample_freq=1, colsample_bytree=0.9,
        random_state=42, verbose=-1, n_jobs=4,
    )
    m_lgb_rate.fit(tr_f[tree_cols + ["t_scaled"]], y_rate, categorical_feature=["eq_code"])
    preds["LightGBM_L1_Rate"] = np.maximum(m_lgb_rate.predict(va_f[tree_cols + ["t_scaled"]]), 1.0)
    timings["LightGBM_L1_Rate"] = time.perf_counter() - t0

    # 6b. Direct log1p(posted_rate) LightGBM (apples-to-apples log-rate comparison)
    t0 = time.perf_counter()
    m_lgb_log = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=600, learning_rate=0.04, num_leaves=63,
        min_child_samples=30, subsample=0.85, subsample_freq=1, colsample_bytree=0.9,
        random_state=42, verbose=-1, n_jobs=4,
    )
    m_lgb_log.fit(tr_f[tree_cols + ["t_scaled"]], np.log1p(y_rate), categorical_feature=["eq_code"])
    preds["LightGBM_L1_LogRate"] = np.maximum(np.expm1(m_lgb_log.predict(va_f[tree_cols + ["t_scaled"]])), 1.0)
    timings["LightGBM_L1_LogRate"] = time.perf_counter() - t0

    # 7-10. Standalone GBDTs on RPM
    t0 = time.perf_counter()
    m_hgbr = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=350, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=25, categorical_features=["eq_code"], random_state=42,
    )
    m_hgbr.fit(tr_f[tree_cols + ["t_scaled"]], y_rpm, sample_weight=w_tr)
    preds["HistGBR_L1_RPM"] = np.maximum(m_hgbr.predict(va_f[tree_cols + ["t_scaled"]]) * va_dist, 1.0)
    timings["HistGBR_L1_RPM"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_xgb = xgb.XGBRegressor(
        objective="reg:absoluteerror", n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.85, colsample_bytree=0.9, random_state=42, n_jobs=4, tree_method="hist",
    )
    m_xgb.fit(tr_f[tree_cols + ["t_scaled"]], y_rpm, sample_weight=w_tr)
    preds["XGBoost_L1_RPM"] = np.maximum(m_xgb.predict(va_f[tree_cols + ["t_scaled"]]) * va_dist, 1.0)
    timings["XGBoost_L1_RPM"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_cb = cb.CatBoostRegressor(
        loss_function="MAE", iterations=750, learning_rate=0.05, depth=6,
        random_seed=42, verbose=0, thread_count=4, allow_writing_files=False,
    )
    m_cb.fit(tr_f[tree_cols + ["t_scaled"]], y_rpm, sample_weight=w_tr, cat_features=["eq_code"])
    preds["CatBoost_MAE_RPM"] = np.maximum(m_cb.predict(va_f[tree_cols + ["t_scaled"]]) * va_dist, 1.0)
    timings["CatBoost_MAE_RPM"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    m_lgb = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=600, learning_rate=0.04, num_leaves=63,
        min_child_samples=30, subsample=0.85, subsample_freq=1, colsample_bytree=0.9,
        random_state=42, verbose=-1, n_jobs=4,
    )
    m_lgb.fit(tr_f[tree_cols + ["t_scaled"]], y_rpm, sample_weight=w_tr, categorical_feature=["eq_code"])
    preds["LightGBM_L1_RPM"] = np.maximum(m_lgb.predict(va_f[tree_cols + ["t_scaled"]]) * va_dist, 1.0)
    timings["LightGBM_L1_RPM"] = time.perf_counter() - t0

    # 11-15. Hybrid Two-Stage Models
    for backend, label in [
        ("hgbr", "Hybrid_Huber_HistGBR"),
        ("xgb", "Hybrid_Huber_XGBoost"),
        ("catboost", "Hybrid_Huber_CatBoost"),
        ("lgbm", "Hybrid_Huber_LightGBM"),
    ]:
        t0 = time.perf_counter()
        hm = HybridTrendGBDT(backend=backend)
        hm.fit(tr)
        preds[label] = hm.predict(va)
        timings[label] = time.perf_counter() - t0

    preds["Hybrid_Huber_Ensemble"] = (
        0.4 * preds["Hybrid_Huber_LightGBM"]
        + 0.4 * preds["Hybrid_Huber_CatBoost"]
        + 0.2 * preds["Hybrid_Huber_XGBoost"]
    )
    timings["Hybrid_Huber_Ensemble"] = (
        timings["Hybrid_Huber_LightGBM"] + timings["Hybrid_Huber_CatBoost"] + timings["Hybrid_Huber_XGBoost"]
    )

    return preds, timings


def run_model_comparison(train_df: pd.DataFrame, eval_months: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[pd.DataFrame]]]:
    """Evaluate all baseline and candidate models on the specified chronological months."""
    months = train_df["date"].dt.month
    per_fold_rows = []
    oof_preds: dict[str, list[pd.DataFrame]] = {}
    timing_rows = []

    for m_val in eval_months:
        tr = train_df[months < m_val].copy()
        va = train_df[months == m_val].copy()
        tr_routes = set(zip(tr["pickup"], tr["delivery"]))
        tr_cities = set(tr["pickup"]).union(set(tr["delivery"]))

        preds, timings = _fit_and_predict_all_models(tr, va)
        timing_rows.append(timings)

        for name, pred in preds.items():
            metrics = compute_metrics(va["posted_rate"].to_numpy(), pred, va["distance"].to_numpy())
            per_fold_rows.append({"val_month": m_val, "model": name, **metrics})
            fold_df = va[["load_id", "date", "equipment", "distance", "weight", "pickup", "delivery", "posted_rate"]].copy()
            fold_df["abs_weight"] = fold_df["weight"].abs()
            fold_df["is_seen_route"] = [
                (p, d) in tr_routes for p, d in zip(va["pickup"], va["delivery"])
            ]
            fold_df["is_seen_cities"] = [
                (p in tr_cities) and (d in tr_cities) for p, d in zip(va["pickup"], va["delivery"])
            ]
            fold_df["predicted_rate"] = pred
            fold_df["val_month"] = m_val
            oof_preds.setdefault(name, []).append(fold_df)

        print(f"  completed chronological fold month={m_val}", flush=True)

    per_fold_df = pd.DataFrame(per_fold_rows)
    mean_timings = pd.DataFrame(timing_rows).mean().to_dict()
    summary_df = (
        per_fold_df.groupby("model")[["mae", "rmse", "r2", "norm_mae", "norm_rmse", "norm_r2"]]
        .mean()
        .reset_index()
    )
    summary_df["mean_fit_sec"] = summary_df["model"].map(mean_timings)
    summary_df = summary_df.sort_values("mae").reset_index(drop=True)
    return summary_df, per_fold_df, oof_preds


def run_tuning_check(train_df: pd.DataFrame) -> pd.DataFrame:
    """Controlled hyperparameter sensitivity check for Hybrid_Huber_LightGBM strictly on Dev CV (M6-M9)."""
    months = train_df["date"].dt.month
    configs = [
        {"name": "default_leaves31_lr05", "num_leaves": 31, "learning_rate": 0.05, "n_estimators": 600, "min_child_samples": 30},
        {"name": "shallower_leaves15_lr04", "num_leaves": 15, "learning_rate": 0.04, "n_estimators": 750, "min_child_samples": 40},
        {"name": "deeper_leaves63_lr04", "num_leaves": 63, "learning_rate": 0.04, "n_estimators": 600, "min_child_samples": 30},
        {"name": "regularized_leaves31_mc60", "num_leaves": 31, "learning_rate": 0.05, "n_estimators": 600, "min_child_samples": 60},
    ]
    rows = []
    for cfg in configs:
        fold_metrics = []
        for m_val in DEV_MONTHS:
            tr = train_df[months < m_val]
            va = train_df[months == m_val]
            hm = HybridTrendGBDT(
                backend="lgbm",
                lgb_params={
                    "objective": "regression_l1",
                    "n_estimators": cfg["n_estimators"],
                    "learning_rate": cfg["learning_rate"],
                    "num_leaves": cfg["num_leaves"],
                    "min_child_samples": cfg["min_child_samples"],
                    "subsample": 0.85,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.9,
                    "reg_alpha": 0.5,
                    "reg_lambda": 1.0,
                    "random_state": 42,
                    "verbose": -1,
                    "n_jobs": 4,
                },
            )
            hm.fit(tr)
            pred = hm.predict(va)
            fold_metrics.append(compute_metrics(va["posted_rate"].to_numpy(), pred, va["distance"].to_numpy()))
        agg = pd.DataFrame(fold_metrics).mean().to_dict()
        rows.append({"config": cfg["name"], **agg})
    return pd.DataFrame(rows).sort_values("mae")


def run_ensemble_contribution_analysis(oof_preds: dict[str, list[pd.DataFrame]]) -> dict:
    """Measure pairwise prediction/residual correlations and exact ensemble lift."""
    base_names = ["Hybrid_Huber_LightGBM", "Hybrid_Huber_CatBoost", "Hybrid_Huber_XGBoost", "Hybrid_Huber_Ensemble"]
    merged = oof_preds[base_names[0]][0][["load_id", "posted_rate", "distance"]].copy() if len(oof_preds[base_names[0]]) == 1 else pd.concat(
        [f[["load_id", "posted_rate", "distance"]] for f in oof_preds[base_names[0]]], ignore_index=True
    )
    for name in base_names:
        df_m = pd.concat(oof_preds[name], ignore_index=True)
        merged[name] = df_m["predicted_rate"].to_numpy()

    pred_corr = merged[base_names[:3]].corr().round(6).to_dict()
    resid_df = pd.DataFrame({
        name: merged["posted_rate"] - merged[name]
        for name in base_names[:3]
    })
    resid_corr = resid_df.corr().round(6).to_dict()

    # Normal-core residual correlation
    norm_mask = (merged["posted_rate"] / merged["distance"]).between(1.4, 3.6)
    norm_resid_corr = resid_df.loc[norm_mask].corr().round(6).to_dict()

    return {
        "prediction_correlation": pred_corr,
        "all_residual_correlation": resid_corr,
        "normal_core_residual_correlation": norm_resid_corr,
    }


def run_unseen_city_error_check(train_df: pd.DataFrame) -> dict:
    """Evaluate Hybrid_Huber_LightGBM and Hybrid_Huber_Ensemble on unseen cities via 8-Fold GroupKFold."""
    rng = np.random.RandomState(42)
    cities = np.array(sorted(train_df["pickup"].unique()))
    rng.shuffle(cities)
    city_to_grp = {c: i % 8 for i, c in enumerate(cities)}
    groups = train_df["pickup"].map(city_to_grp).to_numpy()
    gkf = GroupKFold(n_splits=8)

    rows = []
    for fold_idx, (tr_i, va_i) in enumerate(gkf.split(train_df, groups=groups)):
        tr = train_df.iloc[tr_i]
        va = train_df.iloc[va_i]
        hm_lgb = HybridTrendGBDT(backend="lgbm").fit(tr)
        hm_ens = HybridTrendGBDT(backend="ensemble").fit(tr)
        m_lgb = compute_metrics(va["posted_rate"].to_numpy(), hm_lgb.predict(va), va["distance"].to_numpy())
        m_ens = compute_metrics(va["posted_rate"].to_numpy(), hm_ens.predict(va), va["distance"].to_numpy())
        rows.append({"fold": fold_idx, "model": "Hybrid_Huber_LightGBM", **m_lgb})
        rows.append({"fold": fold_idx, "model": "Hybrid_Huber_Ensemble", **m_ens})

    df_res = pd.DataFrame(rows)
    return df_res.groupby("model")[["mae", "rmse", "r2", "norm_mae", "norm_rmse", "norm_r2"]].mean().round(4).to_dict("index")


def run_target_formulation_by_distance(oof_preds: dict[str, list[pd.DataFrame]]) -> list[dict]:
    """Compare Direct Rate, Log-Rate, Direct RPM, and Hybrid Huber+RPM across distance regimes (including <100 mi)."""
    models = ["LightGBM_L1_Rate", "LightGBM_L1_LogRate", "LightGBM_L1_RPM", "Hybrid_Huber_LightGBM"]
    bins = [0, 100, 250, 500, 1000, 1500, 2200, 4000]
    rows = []
    for name in models:
        df = pd.concat(oof_preds[name], ignore_index=True)
        df["abs_err"] = (df["posted_rate"] - df["predicted_rate"]).abs()
        df["sq_err"] = (df["posted_rate"] - df["predicted_rate"]) ** 2
        df["rpm"] = df["posted_rate"] / df["distance"]
        df["is_normal"] = df["rpm"].between(1.4, 3.6)
        df["dist_bin"] = pd.cut(df["distance"], bins=bins)
        for key, g in df.groupby("dist_bin", observed=False):
            gn = g[g["is_normal"]]
            rows.append({
                "model": name,
                "dist_bin": str(key),
                "count": int(len(g)),
                "mae_all": float(g["abs_err"].mean()),
                "rmse_all": float(np.sqrt(g["sq_err"].mean())),
                "mae_norm": float(gn["abs_err"].mean()) if len(gn) > 0 else np.nan,
                "rmse_norm": float(np.sqrt(gn["sq_err"].mean())) if len(gn) > 0 else np.nan,
            })
    return rows


def run_error_analysis_and_plots(oof_df: pd.DataFrame, summary_df: pd.DataFrame) -> dict:
    """Analyze errors across months, equipment, distance, weight, rate quintiles, and route novelty."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })
    df = oof_df.copy()
    df["err"] = df["posted_rate"] - df["predicted_rate"]
    df["abs_err"] = df["err"].abs()
    df["sq_err"] = df["err"] ** 2
    df["rpm"] = df["posted_rate"] / df["distance"]
    df["is_normal"] = df["rpm"].between(1.4, 3.6)

    def summarize_group(frame: pd.DataFrame, col: str) -> list[dict]:
        rows = []
        for key, g in frame.groupby(col, observed=False):
            gn = g[g["is_normal"]]
            rows.append({
                col: str(key),
                "count": int(len(g)),
                "mae_all": float(g["abs_err"].mean()),
                "rmse_all": float(np.sqrt(g["sq_err"].mean())),
                "mae_norm": float(gn["abs_err"].mean()) if len(gn) > 0 else np.nan,
                "rmse_norm": float(np.sqrt(gn["sq_err"].mean())) if len(gn) > 0 else np.nan,
            })
        return rows

    df["dist_bin"] = pd.cut(df["distance"], bins=[0, 100, 250, 500, 1000, 1500, 2200, 4000])
    df["rate_bin"] = pd.qcut(df["posted_rate"], q=5)
    df["weight_bin"] = pd.qcut(df["abs_weight"], q=5)
    df["weight_condition"] = np.where(
        df["weight"].isna(),
        "missing",
        np.where(df["weight"] < 0, "negative_fixed_abs", "positive"),
    )

    by_month = summarize_group(df, "val_month")
    by_equipment = summarize_group(df, "equipment")
    by_distance = summarize_group(df, "dist_bin")
    by_weight_quintile = summarize_group(df, "weight_bin")
    by_weight_condition = summarize_group(df, "weight_condition")
    by_rate_quintile = summarize_group(df, "rate_bin")
    by_route_seen = summarize_group(df, "is_seen_route")

    # Plot 9: Model comparison + Error by distance range (strictly monochrome 300 DPI)
    dist_df = pd.DataFrame(by_distance)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))
    plot_df = summary_df.sort_values("mae", ascending=True)
    bar_colors = ["#000000" if m == "Hybrid_Huber_LightGBM" else ("#555555" if "Hybrid" in m else "#A8A8A8") for m in plot_df["model"]]
    axes[0].barh(plot_df["model"], plot_df["mae"], color=bar_colors, edgecolor="#000000", linewidth=0.6)
    axes[0].set_title("Dev Rolling Chronological CV (M6–M9): Model MAE ($)", fontweight="bold")
    axes[0].set_xlabel("Mean Absolute Error ($)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", linestyle=":", linewidth=0.5, color="#888888", alpha=0.7)

    x = np.arange(len(dist_df))
    axes[1].bar(
        x - 0.19, dist_df["mae_all"], width=0.38,
        color="#CCCCCC", edgecolor="#000000", linewidth=0.7, hatch="///",
        label="All Loads (incl. outliers)",
    )
    axes[1].bar(
        x + 0.19, dist_df["mae_norm"], width=0.38,
        color="#222222", edgecolor="#000000", linewidth=0.7,
        label="Normal Core Loads",
    )
    axes[1].set_title("Selected Model Error Across Distance Ranges (M6–M10)", fontweight="bold")
    axes[1].set_xlabel("Distance Range (miles)")
    axes[1].set_ylabel("MAE ($)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dist_df["dist_bin"], rotation=28, ha="right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle=":", linewidth=0.5, color="#888888", alpha=0.7)
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#000000")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_model_comparison_and_distance_errors.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Plot 10: Predicted vs Actual & Residual Diagnostics (strictly monochrome 300 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    sub = df.sample(n=min(6000, len(df)), random_state=42)
    norm_sub = sub[sub["is_normal"]]
    out_sub = sub[~sub["is_normal"]]
    axes[0].scatter(norm_sub["posted_rate"], norm_sub["predicted_rate"], s=9, alpha=0.35, color="#444444", marker="o", label="Normal Core")
    axes[0].scatter(out_sub["posted_rate"], out_sub["predicted_rate"], s=22, alpha=0.85, facecolors="none", edgecolors="#000000", marker="^", linewidths=0.9, label="Target Anomalies")
    lim = max(sub["posted_rate"].max(), sub["predicted_rate"].max())
    axes[0].plot([0, lim], [0, lim], color="#000000", linestyle="--", linewidth=1.1, label="Identity (y = x)")
    axes[0].set_title("Out-of-Time Predicted vs. Actual Posted Rate", fontweight="bold")
    axes[0].set_xlabel("Actual Posted Rate ($)")
    axes[0].set_ylabel("Predicted Posted Rate ($)")
    axes[0].grid(linestyle=":", linewidth=0.5, color="#888888", alpha=0.7)
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#000000")

    axes[1].hist(df.loc[df["is_normal"], "err"], bins=70, color="#666666", alpha=0.85, edgecolor="#000000", linewidth=0.4)
    axes[1].axvline(0, color="#000000", linestyle="--", linewidth=1.4)
    axes[1].set_title("Out-of-Time Residual Distribution (Normal Core Loads)", fontweight="bold")
    axes[1].set_xlabel("Actual - Predicted ($)")
    axes[1].set_ylabel("Shipment Count")
    axes[1].grid(axis="y", linestyle=":", linewidth=0.5, color="#888888", alpha=0.7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_residual_diagnostics.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    return {
        "by_month": by_month,
        "by_equipment": by_equipment,
        "by_distance": by_distance,
        "by_weight_quintile": by_weight_quintile,
        "by_weight_condition": by_weight_condition,
        "by_rate_quintile": by_rate_quintile,
        "by_route_seen": by_route_seen,
    }


def run_all_evaluations() -> dict:
    """Run validation methodology, negative-weight check, ablation, dev CV, final M10 holdout, and error analysis."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_train_test()

    print("1. Running validation methodology comparison...", flush=True)
    val_comp = run_validation_methodology_comparison(train_df)
    print(val_comp.round(3).to_string(index=False), flush=True)

    print("\n2. Running negative-weight strategy comparison on Dev CV (M6-M9)...", flush=True)
    neg_w_comp = run_negative_weight_comparison(train_df)
    print(neg_w_comp.round(3).to_string(index=False), flush=True)

    print("\n3. Running feature ablation on Dev CV (M6-M9)...", flush=True)
    ablation = run_feature_ablation(train_df)
    print(ablation.round(3).to_string(index=False), flush=True)

    print("\n4. Running model family comparison on Dev CV (M6-M9)...", flush=True)
    dev_summary_df, dev_per_fold_df, dev_oof_preds = run_model_comparison(train_df, DEV_MONTHS)
    print(dev_summary_df.round(3).to_string(index=False), flush=True)

    print("\n5. Checking ensemble prediction & residual correlation on Dev CV (M6-M9)...", flush=True)
    ens_corr = run_ensemble_contribution_analysis(dev_oof_preds)
    print("Prediction correlation (LGBM, CatBoost, XGBoost):", flush=True)
    print(pd.DataFrame(ens_corr["prediction_correlation"]).round(6).to_string(), flush=True)

    print("\n6. Running controlled LightGBM hyperparameter check on Dev CV (M6-M9)...", flush=True)
    tuning_df = run_tuning_check(train_df)
    print(tuning_df.round(3).to_string(index=False), flush=True)

    print("\n7. Evaluating final chronological holdout (Month 10, Oct 2025, trained on Jan-Sep)...", flush=True)
    holdout_summary_df, holdout_per_fold_df, holdout_oof_preds = run_model_comparison(train_df, [FINAL_HOLDOUT_MONTH])
    print(holdout_summary_df.round(3).to_string(index=False), flush=True)

    print("\n8. Checking Unseen-Pickup-City 8-Fold GroupKFold comparison...", flush=True)
    unseen_city_comp = run_unseen_city_error_check(train_df)
    print(pd.DataFrame(unseen_city_comp).T.round(3).to_string(), flush=True)

    # Error analysis combines all 5 chronological OOF months (M6-M9 Dev + M10 Holdout) for top model
    best_model = dev_summary_df.iloc[0]["model"]
    combined_oof = pd.concat(dev_oof_preds[best_model] + holdout_oof_preds[best_model], ignore_index=True)
    err_summary = run_error_analysis_and_plots(combined_oof, dev_summary_df)
    target_dist_comp = run_target_formulation_by_distance(dev_oof_preds)

    results = {
        "dev_months": DEV_MONTHS,
        "final_holdout_month": FINAL_HOLDOUT_MONTH,
        "validation_methodology": val_comp.to_dict("records"),
        "negative_weight_comparison": neg_w_comp.to_dict("records"),
        "feature_ablation": ablation.to_dict("records"),
        "dev_model_comparison_summary": dev_summary_df.to_dict("records"),
        "dev_model_comparison_per_fold": dev_per_fold_df.to_dict("records"),
        "target_formulation_by_distance_dev": target_dist_comp,
        "ensemble_correlation_dev": ens_corr,
        "hyperparameter_tuning_dev": tuning_df.to_dict("records"),
        "final_holdout_m10_summary": holdout_summary_df.to_dict("records"),
        "unseen_city_group_kfold": unseen_city_comp,
        "best_dev_model": best_model,
        "error_analysis": err_summary,
    }
    with open(REPORTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    run_all_evaluations()
