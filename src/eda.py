"""Exploratory Data Analysis and data-quality audit for Spotter Freight Rate Prediction."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loading import (
    PROJECT_ROOT,
    load_train_test,
    load_validation,
    load_december_inputs,
)
from src.feature_engineering import haversine_miles


FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports"


def setup_style() -> None:
    """Configure publication-grade monochrome matplotlib styling."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.edgecolor"] = "#222222"
    plt.rcParams["text.color"] = "#000000"
    plt.rcParams["axes.labelcolor"] = "#000000"
    plt.rcParams["xtick.color"] = "#000000"
    plt.rcParams["ytick.color"] = "#000000"


def run_eda() -> dict:
    """Run full data audit, compute summary statistics, and generate grayscale EDA figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    train = load_train_test()
    val = load_validation()
    dec = load_december_inputs()

    train["abs_weight"] = train["weight"].abs()
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["haversine"] = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    train["dist_ratio"] = train["distance"] / np.maximum(train["haversine"], 1e-6)
    train["ym"] = train["date"].dt.to_period("M").astype(str)

    val["abs_weight"] = val["weight"].abs()
    val["haversine"] = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )
    val["dist_ratio"] = val["distance"] / np.maximum(val["haversine"], 1e-6)
    val["ym"] = val["date"].dt.to_period("M").astype(str)

    norm_mask = train["rpm"].between(1.4, 3.6)
    norm = train[norm_mask].copy()

    tr_routes = set(zip(train["pickup"], train["delivery"]))
    va_routes = set(zip(val["pickup"], val["delivery"]))
    unseen_cities = sorted(set(val["pickup"]) - set(train["pickup"]))

    audit = {
        "train_shape": list(train.shape),
        "val_shape": list(val.shape),
        "dec_shape": list(dec.shape),
        "train_missing": train.isna().sum().to_dict(),
        "val_missing": val.isna().sum().to_dict(),
        "train_neg_weights": int((train["weight"] < 0).sum()),
        "val_neg_weights": int((val["weight"] < 0).sum()),
        "train_unique_cities": int(train["pickup"].nunique()),
        "val_unique_cities": int(val["pickup"].nunique()),
        "unseen_cities_in_val": unseen_cities,
        "unseen_routes_in_val": int(len(va_routes - tr_routes)),
        "val_rows_on_unseen_routes": int(
            sum((p, d) not in tr_routes for p, d in zip(val["pickup"], val["delivery"]))
        ),
        "normal_rpm_count": int(norm_mask.sum()),
        "low_rpm_outliers_lt_1_2": int((train["rpm"] < 1.2).sum()),
        "high_rpm_outliers_gt_3_6": int((train["rpm"] > 3.6).sum()),
        "posted_rate_stats": {
            "mean": float(train["posted_rate"].mean()),
            "median": float(train["posted_rate"].median()),
            "std": float(train["posted_rate"].std()),
            "min": float(train["posted_rate"].min()),
            "max": float(train["posted_rate"].max()),
            "skew": float(train["posted_rate"].skew()),
        },
        "rpm_stats": {
            "mean": float(train["rpm"].mean()),
            "median": float(train["rpm"].median()),
            "std": float(train["rpm"].std()),
            "min": float(train["rpm"].min()),
            "max": float(train["rpm"].max()),
        },
        "distance_haversine_corr": float(train[["distance", "haversine"]].corr().iloc[0, 1]),
    }

    # 1. Freight-rate and RPM distributions (Monochrome)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].hist(train["posted_rate"], bins=60, color="#4D4D4D", edgecolor="#FFFFFF", linewidth=0.4)
    axes[0].axvline(train["posted_rate"].median(), color="#000000", linestyle="--", linewidth=1.6,
                    label=f"Median: ${train['posted_rate'].median():,.0f}")
    axes[0].set_title("Posted Rate Distribution (All 48,000 Loads)", fontweight="bold")
    axes[0].set_xlabel("Posted Rate ($)")
    axes[0].set_ylabel("Shipment Count")
    axes[0].legend(frameon=True, edgecolor="#333333")

    axes[1].hist(train["rpm"], bins=80, color="#4D4D4D", edgecolor="#FFFFFF", linewidth=0.4)
    axes[1].axvspan(1.4, 3.6, color="#D9D9D9", alpha=0.5, label="Normal Core [1.4, 3.6] (98.6%)")
    axes[1].set_title("Rate per Mile (RPM) Showing Bimodal Outliers", fontweight="bold")
    axes[1].set_xlabel("Rate per Mile ($ / mile)")
    axes[1].set_ylabel("Shipment Count")
    axes[1].legend(frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_and_rpm_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Distance vs Posted Rate & RPM (Monochrome markers)
    sample_all = train.sample(n=4500, random_state=42)
    sample_norm = norm.sample(n=4500, random_state=42)
    eq_styles = [("Dry Van", "#000000", "o"), ("Flatbed", "#666666", "^"), ("Reefer", "#999999", "s")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for eq, col, mk in eq_styles:
        grp = sample_all[sample_all["equipment"] == eq]
        axes[0].scatter(grp["distance"], grp["posted_rate"], s=8, alpha=0.35, color=col, marker=mk, label=eq)
    axes[0].set_title("Distance vs. Posted Rate (All Loads, r = 0.909)", fontweight="bold")
    axes[0].set_xlabel("Transportation Distance (miles)")
    axes[0].set_ylabel("Posted Rate ($)")
    axes[0].legend(markerscale=1.8, frameon=True, edgecolor="#333333")

    for eq, col, mk in eq_styles:
        grp = sample_norm[sample_norm["equipment"] == eq]
        axes[1].scatter(grp["distance"], grp["rpm"], s=8, alpha=0.32, color=col, marker=mk, label=eq)
    axes[1].set_title("Distance vs. Rate per Mile (Normal Core Loads)", fontweight="bold")
    axes[1].set_xlabel("Transportation Distance (miles)")
    axes[1].set_ylabel("Rate per Mile ($ / mile)")
    axes[1].legend(markerscale=1.8, frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_distance_vs_rate_and_rpm.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Weight investigation: negative sign flip & weight vs RPM (Monochrome)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    pos_w = train[train["weight"] > 0]["weight"]
    neg_abs_w = train[train["weight"] < 0]["weight"].abs()
    axes[0].hist(pos_w, bins=40, density=True, alpha=0.55, color="#888888", edgecolor="#333333",
                 label=f"Positive weight (n={len(pos_w):,})")
    axes[0].hist(neg_abs_w, bins=25, density=True, histtype="step", linewidth=1.8, color="#000000",
                 label=f"|Negative weight| (n={len(neg_abs_w)})")
    axes[0].set_title("Negative Weights Match Positive Weight Distribution", fontweight="bold")
    axes[0].set_xlabel("Weight Magnitude (lbs)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True, edgecolor="#333333")

    mid_loads = norm[norm["distance"].between(800, 1200)].copy()
    mid_loads["w_bin"] = pd.qcut(mid_loads["abs_weight"], q=8)
    w_curve = mid_loads.groupby(["w_bin", "equipment"], observed=False)["rpm"].median().unstack()
    x_pos = np.arange(len(w_curve))
    for eq, ls, mk, col in [("Dry Van", "-", "o", "#000000"), ("Flatbed", "--", "^", "#444444"), ("Reefer", ":", "s", "#777777")]:
        axes[1].plot(x_pos, w_curve[eq], linestyle=ls, marker=mk, linewidth=1.8, color=col, label=eq)
    axes[1].set_title("Median RPM vs. Weight Octile (800–1,200 mi)", fontweight="bold")
    axes[1].set_xlabel("Weight Octile (Light to Heavy)")
    axes[1].set_ylabel("Median Rate per Mile ($ / mile)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"Q{i+1}" for i in x_pos])
    axes[1].legend(frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_weight_sign_anomaly_and_effect.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Equipment-wise RPM by distance bucket (Monochrome)
    norm["dist_bin"] = pd.cut(norm["distance"], bins=[0, 100, 250, 500, 1000, 1500, 2200, 4000])
    eq_dist = norm.groupby(["dist_bin", "equipment"], observed=False)["rpm"].median().unstack()
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    for eq, ls, mk, col in [("Dry Van", "-", "o", "#000000"), ("Flatbed", "--", "^", "#444444"), ("Reefer", ":", "s", "#777777")]:
        ax.plot(np.arange(len(eq_dist)), eq_dist[eq], linestyle=ls, marker=mk, linewidth=2.0, color=col, label=eq)
    ax.set_title("Median Rate per Mile by Equipment Type & Distance Range", fontweight="bold")
    ax.set_xlabel("Distance Bucket (miles)")
    ax.set_ylabel("Median Rate per Mile ($ / mile)")
    ax.set_xticks(np.arange(len(eq_dist)))
    ax.set_xticklabels([str(idx) for idx in eq_dist.index], rotation=15)
    ax.legend(frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_equipment_by_distance_rpm.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Market Index & Monthly Temporal Patterns (Monochrome)
    tr_monthly = norm.groupby("ym")[["rpm", "market_index", "quote_signal"]].mean()
    va_monthly = val.groupby("ym")[["market_index", "quote_signal"]].mean()
    all_mi = pd.concat([tr_monthly["market_index"], va_monthly["market_index"]])

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    l1 = axes[0].plot(tr_monthly.index, tr_monthly["rpm"], marker="o", linewidth=2.0, color="#000000", label="Mean Normal RPM ($/mi)")
    ax2 = axes[0].twinx()
    l2 = ax2.plot(all_mi.index, all_mi.values, marker="s", linestyle="--", linewidth=1.7, color="#666666", label="Mean Market Index (Train+Val)")
    axes[0].set_title("Monthly Mean RPM vs. Market Index (2025)", fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Mean RPM ($ / mile)")
    ax2.set_ylabel("Market Index")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(True, alpha=0.4)
    lines = l1 + l2
    axes[0].legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.5, frameon=True, edgecolor="#333333")

    dow_stats = norm.groupby(norm["date"].dt.dayofweek)[["rpm", "market_index"]].mean()
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    l3 = axes[1].plot(dow_labels, dow_stats["rpm"], marker="o", linewidth=2.0, color="#000000", label="Mean RPM")
    ax3 = axes[1].twinx()
    l4 = ax3.plot(dow_labels, dow_stats["market_index"], marker="s", linestyle="--", linewidth=1.7, color="#666666", label="Market Index")
    axes[1].set_title("Day-of-Week Cycle: RPM Tracks Market Index", fontweight="bold")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Mean RPM ($ / mile)")
    ax3.set_ylabel("Market Index")
    lines2 = l3 + l4
    axes[1].legend(lines2, [ln.get_label() for ln in lines2], loc="upper right", fontsize=7.5, frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_temporal_and_market_index_patterns.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Quote signal regime-switching trap (Monochrome with hatching)
    qs_corrs = norm.groupby("ym").apply(lambda g: g["quote_signal"].corr(g["rpm"]), include_groups=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    bar_colors = ["#222222" if v > 0.5 else ("#999999" if v < -0.5 else "#CCCCCC") for v in qs_corrs.values]
    hatches = ["" if v > 0.5 else ("///" if v < -0.5 else "xxx") for v in qs_corrs.values]
    bars = axes[0].bar(qs_corrs.index, qs_corrs.values, color=bar_colors, edgecolor="#000000", linewidth=0.7)
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)
    axes[0].axhline(0, color="#000000", linewidth=0.8)
    axes[0].set_title("Monthly Correlation: quote_signal vs. Actual RPM", fontweight="bold")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("Pearson Correlation")
    axes[0].set_ylim(-1.15, 1.15)
    axes[0].tick_params(axis="x", rotation=45)

    for label, m_num, col, mk in [("Mar (+0.997)", 3, "#000000", "o"), ("Apr (-0.993)", 4, "#666666", "^"), ("Aug (-0.020)", 8, "#AAAAAA", "x")]:
        sub = norm[norm["date"].dt.month == m_num].sample(n=600, random_state=42)
        axes[1].scatter(sub["quote_signal"], sub["rpm"], s=11, alpha=0.55, color=col, marker=mk, label=label)
    axes[1].set_title("quote_signal Regime Switches (Direct, Inverted, Noise)", fontweight="bold")
    axes[1].set_xlabel("quote_signal")
    axes[1].set_ylabel("Actual Rate per Mile ($ / mile)")
    axes[1].legend(markerscale=1.6, frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_quote_signal_regime_trap.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Geographic distribution & Haversine comparison (Grayscale)
    city_stats = norm.groupby("pickup").agg(
        lat=("pickup_lat", "first"),
        lon=("pickup_lon", "first"),
        median_rpm=("rpm", "median"),
        count=("rpm", "count"),
    ).reset_index()
    val_unseen = val[val["pickup"].isin(unseen_cities)].groupby("pickup").agg(
        lat=("pickup_lat", "first"),
        lon=("pickup_lon", "first"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    sc = axes[0].scatter(
        city_stats["lon"], city_stats["lat"], c=city_stats["median_rpm"],
        cmap="gray_r", s=city_stats["count"] * 0.08 + 30, alpha=0.92, edgecolor="#000000", linewidth=0.6,
        label="Train Pickup Cities (64)"
    )
    axes[0].scatter(
        val_unseen["lon"], val_unseen["lat"], marker="^", s=95, color="#FFFFFF", edgecolor="#000000", linewidth=1.2,
        label="Unseen Val Cities (8)"
    )
    plt.colorbar(sc, ax=axes[0], label="Median Outbound RPM ($ / mi)")
    axes[0].set_title("Geographic Outbound RPM & Unseen Validation Cities", fontweight="bold")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].set_ylim(24.0, 47.0)
    axes[0].legend(loc="upper left", frameon=True, edgecolor="#333333")

    s_hav = train.sample(n=5000, random_state=42)
    axes[1].scatter(s_hav["haversine"], s_hav["distance"], s=8, alpha=0.35, color="#555555")
    lim = max(s_hav["distance"].max(), s_hav["haversine"].max())
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=1.1, label="1:1 line")
    axes[1].plot([0, lim], [0, 1.182 * lim], color="#000000", linewidth=1.6, label="Median ratio (1.182x)")
    axes[1].set_title("Provided Distance vs. Haversine Distance (r = 0.9995)", fontweight="bold")
    axes[1].set_xlabel("Haversine Distance (miles)")
    axes[1].set_ylabel("Provided Transportation Distance (miles)")
    axes[1].legend(frameon=True, edgecolor="#333333")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_geography_and_distance_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 8. Controlled correlation matrix (Grayscale)
    sub_corr = norm[norm["distance"].between(800, 1200)][
        ["posted_rate", "rpm", "distance", "haversine", "abs_weight", "market_index", "pickup_lon", "delivery_lon"]
    ].corr()
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    sns.heatmap(sub_corr, annot=True, fmt=".2f", cmap="Greys", vmin=-0.3, vmax=1.0, square=True, ax=ax, cbar=True)
    ax.set_title("Feature Correlation Matrix (Normal Loads, 800–1,200 Miles)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    audit["quote_signal_monthly_corr"] = qs_corrs.round(4).to_dict()

    with open(RESULTS_DIR / "eda_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return audit


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))
