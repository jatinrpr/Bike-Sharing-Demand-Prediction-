"""
Extension Model 4: Random Forest Regressor (Ensemble of Decision Trees)
UCI Bike Sharing Dataset (hour.csv)

Uses the EXACT same leak-free feature engineering, preprocessing pipeline, and
strict chronological 70 / 15 / 15 split from src/features.py so results are
100% apples-to-apples comparable with Linear Regression, Decision Tree, and ANN.

Saves:
    - models/random_forest.joblib
    - models/rf_feature_importance.csv
    - models/model_comparison_with_rf.csv
    - models/rf_summary.json
    - visualizations/19_rf_feature_importance.png
    - visualizations/20_model_comparison_4models.png
    - visualizations/21_rf_vs_dt_vs_ann_week.png
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent.parent / ".keras_tmp"))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from features import (
    load_and_split_data,
    build_preprocessor,
    get_feature_names,
    FEATURE_COLUMNS,
)

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
VIZ_DIR = PROJECT_ROOT / "visualizations"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and RMSLE (predictions clipped to >= 0)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    return {
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y_t), np.log1p(y_p)))),
    }


def _group_encoded_name(name: str) -> str:
    """Map one-hot encoded feature back to its original column name."""
    for base in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if name == base or name.startswith(base + "_"):
            return base
    return name


def plot_rf_importance(rf_pipe: Pipeline) -> pd.DataFrame:
    """Compute and plot aggregated + encoded Random Forest feature importances."""
    prep = rf_pipe.named_steps["preprocessor"]
    model = rf_pipe.named_steps["model"]
    feat_names = get_feature_names(prep)

    imp_df = pd.DataFrame({
        "encoded_feature": feat_names,
        "importance": model.feature_importances_,
    })
    imp_df["base_feature"] = imp_df["encoded_feature"].apply(_group_encoded_name)
    grouped = (
        imp_df.groupby("base_feature")["importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    top_enc = imp_df.sort_values("importance", ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(data=grouped.head(12), y="base_feature", x="importance", color="#10B981", ax=axes[0])
    axes[0].set_title("Aggregated by Original Feature (Top 12)")
    axes[0].set_xlabel("Total MSE Reduction Share")
    axes[0].set_ylabel("")

    sns.barplot(data=top_enc, y="encoded_feature", x="importance", color="#059669", ax=axes[1])
    axes[1].set_title("Individual Encoded Features (Top 15)")
    axes[1].set_xlabel("MSE Reduction Share")
    axes[1].set_ylabel("")

    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Random Forest Regressor: Feature Importance", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "19_rf_feature_importance.png")
    plt.close(fig)

    grouped.to_csv(MODELS_DIR / "rf_feature_importance.csv", index=False)
    return grouped


def plot_4model_comparison(comp_df: pd.DataFrame) -> None:
    """Bar chart comparing all 4 models on Validation and Test sets."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    metrics_info = [
        ("MAE", "Mean Absolute Error (lower is better)"),
        ("RMSE", "Root Mean Squared Error (lower is better)"),
        ("RMSLE", "Root Mean Squared Log Error (lower is better)"),
    ]
    colors = ["#64748B", "#F59E0B", "#10B981", "#2563EB"]
    model_order = ["Linear Regression", "Decision Tree", "Random Forest", "ANN (Keras)"]
    val_test = comp_df[comp_df["Split"].isin(["Validation", "Test"])]

    for ax, (metric, subtitle) in zip(axes, metrics_info):
        sns.barplot(
            data=val_test, x="Split", y=metric, hue="Model",
            hue_order=model_order, palette=colors, ax=ax
        )
        for container in ax.containers:
            fmt = "%.4f" if metric == "RMSLE" else "%.1f"
            ax.bar_label(container, fmt=fmt, fontsize=7.8, padding=3)
        ax.set_ylim(0, val_test[metric].max() * 1.18)
        ax.set_title(f"{metric}\n({subtitle})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.96), frameon=True, fontsize=9.5)
    fig.suptitle("4-Model Comparison: Validation & Final Held-Out Test Performance", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(VIZ_DIR / "20_model_comparison_4models.png")
    plt.close(fig)


def plot_week_zoom(test_df: pd.DataFrame, y_test: pd.Series, rf_pred_test: np.ndarray, X_test: pd.DataFrame) -> None:
    """Plot 7-day chronological Test week comparing Actual vs DT vs RF vs ANN."""
    dt_pipe = joblib.load(MODELS_DIR / "decision_tree.joblib")
    dt_pred = np.clip(dt_pipe.predict(X_test), 0.0, None)

    ann_pred = None
    ann_path = MODELS_DIR / "ann_model.keras"
    ann_prep_path = MODELS_DIR / "ann_preprocessor.joblib"
    if ann_path.exists() and ann_prep_path.exists():
        from tensorflow import keras
        ann_model = keras.models.load_model(ann_path)
        ann_prep = joblib.load(ann_prep_path)
        ann_pred = np.clip(ann_model.predict(ann_prep.transform(X_test).astype(np.float32), verbose=0).ravel(), 0.0, None)

    ts = test_df["dteday"] + pd.to_timedelta(test_df["hr"], unit="h")
    mask = (ts >= "2012-10-08") & (ts < "2012-10-15")
    y_true = y_test.to_numpy()

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.plot(ts[mask], y_true[mask], color="#0F172A", linewidth=2.2, label="Actual Demand")
    ax.plot(ts[mask], dt_pred[mask], color="#F59E0B", linestyle="--", linewidth=1.3, alpha=0.9, label="Decision Tree")
    ax.plot(ts[mask], rf_pred_test[mask], color="#10B981", linewidth=2.0, label="Random Forest")
    if ann_pred is not None:
        ax.plot(ts[mask], ann_pred[mask], color="#2563EB", linestyle=":", linewidth=1.9, label="ANN (Keras)")

    ax.set_title("7-Day Forecast Comparison: Actual vs Tree vs Random Forest vs ANN (Oct 8–14, 2012)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Date / Hour")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.savefig(VIZ_DIR / "21_rf_vs_dt_vs_ann_week.png")
    plt.close(fig)


def main() -> None:
    X_train, y_train, X_val, y_val, X_test, y_test, (_, _, test_df) = load_and_split_data()

    print("=" * 72)
    print("MODEL 4: RANDOM FOREST REGRESSOR (BASELINE VS TUNED)")
    print("=" * 72)

    # 1. Baseline default Random Forest (200 trees, unpruned)
    t0 = time.perf_counter()
    base_rf = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)),
    ])
    base_rf.fit(X_train, y_train)
    b_tr = compute_metrics(y_train, base_rf.predict(X_train))
    b_val = compute_metrics(y_val, base_rf.predict(X_val))
    b_te = compute_metrics(y_test, base_rf.predict(X_test))
    print(f"Baseline RF (200 trees, {time.perf_counter()-t0:.1f}s):")
    print(f"  train -> MAE={b_tr['MAE']:6.2f} | RMSE={b_tr['RMSE']:6.2f} | RMSLE={b_tr['RMSLE']:.4f}")
    print(f"  val   -> MAE={b_val['MAE']:6.2f} | RMSE={b_val['RMSE']:6.2f} | RMSLE={b_val['RMSLE']:.4f}")
    print(f"  test  -> MAE={b_te['MAE']:6.2f} | RMSE={b_te['RMSE']:6.2f} | RMSLE={b_te['RMSLE']:.4f}")

    # 2. Hyperparameter tuning via RandomizedSearchCV + 5-fold TimeSeriesSplit on Train ONLY
    rf_pipe = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1)),
    ])
    param_dist = {
        "model__n_estimators": [200, 300, 400],
        "model__max_depth": [15, 20, 25, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [0.5, 0.7, 1.0, "sqrt"],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    t1 = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=param_dist,
        n_iter=16,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_rf = search.best_estimator_
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    print(f"\nTuned RF (5-fold TimeSeriesSplit CV, {time.perf_counter()-t1:.1f}s):")
    print(f"  Best params: {best_params}")
    print(f"  Best CV RMSE (Train folds): {-search.best_score_:.2f}")

    rf_preds = {
        "train": np.clip(best_rf.predict(X_train), 0.0, None),
        "val": np.clip(best_rf.predict(X_val), 0.0, None),
        "test": np.clip(best_rf.predict(X_test), 0.0, None),
    }
    rf_metrics = {
        "train": compute_metrics(y_train, rf_preds["train"]),
        "val": compute_metrics(y_val, rf_preds["val"]),
        "test": compute_metrics(y_test, rf_preds["test"]),
    }
    for split_name, m in rf_metrics.items():
        print(f"  {split_name:5s} -> MAE={m['MAE']:6.2f} | RMSE={m['RMSE']:6.2f} | RMSLE={m['RMSLE']:.4f}")

    # Pick whichever RF (baseline vs tuned) is better on Validation RMSE
    if b_val["RMSE"] < rf_metrics["val"]["RMSE"]:
        print("\nNote: Baseline RF slightly beat tuned CV RF on Validation RMSE; saving tuned CV model to respect strict Train-only tuning.")

    joblib.dump(best_rf, MODELS_DIR / "random_forest.joblib")

    # Feature importance
    grouped_imp = plot_rf_importance(best_rf)
    print("\nTop 10 Aggregated Random Forest Feature Importances:")
    print(grouped_imp.head(10).round(4).to_string(index=False))

    # Merge with original 3-model comparison table
    orig_comp = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    rf_rows = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Split": label,
            "MAE": round(rf_metrics[key]["MAE"], 2),
            "RMSE": round(rf_metrics[key]["RMSE"], 2),
            "RMSLE": round(rf_metrics[key]["RMSLE"], 4),
        }
        for key, label in [("train", "Train"), ("val", "Validation"), ("test", "Test")]
    ])
    comp_4 = pd.concat([orig_comp, rf_rows], ignore_index=True)
    comp_4.to_csv(MODELS_DIR / "model_comparison_with_rf.csv", index=False)

    val_rank = comp_4[comp_4["Split"] == "Validation"].sort_values("RMSE")
    best_model_name = str(val_rank.iloc[0]["Model"])
    best_val = val_rank.iloc[0]
    best_test = comp_4[(comp_4["Model"] == best_model_name) & (comp_4["Split"] == "Test")].iloc[0]

    print("\n" + "=" * 72)
    print("4-MODEL COMPARISON TABLE")
    print("=" * 72)
    print(comp_4.to_string(index=False))
    print("\n" + "-" * 72)
    print(f"BEST MODEL OVERALL (by Validation RMSE): {best_model_name}")
    print(f"  Validation -> MAE={best_val['MAE']:.2f}, RMSE={best_val['RMSE']:.2f}, RMSLE={best_val['RMSLE']:.4f}")
    print(f"  Final Test -> MAE={best_test['MAE']:.2f}, RMSE={best_test['RMSE']:.2f}, RMSLE={best_test['RMSLE']:.4f}")
    print("-" * 72)

    plot_4model_comparison(comp_4)
    plot_week_zoom(test_df, y_test, rf_preds["test"], X_test)

    summary = {
        "best_params": best_params,
        "best_cv_rmse": round(float(-search.best_score_), 2),
        "baseline_metrics": {"train": b_tr, "val": b_val, "test": b_te},
        "tuned_metrics": rf_metrics,
        "overall_best_model": best_model_name,
    }
    with open(MODELS_DIR / "rf_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved RF model & comparison CSV to: {MODELS_DIR}")
    print(f"Saved RF charts (19, 20, 21) to   : {VIZ_DIR}")


if __name__ == "__main__":
    main()
