"""
Stage 6: Model Explainability & Feature Influence Analysis
UCI Bike Sharing Dataset (hour.csv)

Covers all three trained models:
    1. Linear Regression: exact signed coefficients (numeric = per 1 std dev; binary/dummies = delta vs baseline)
    2. Decision Tree Regressor: impurity-based (MDI) feature importance aggregated back to original features
    3. ANN (Keras): model-agnostic Permutation Feature Importance on Validation set + partial-dependence-style
       feature effect plots for temp, hum, hour, and workingday.
"""

from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

from features import load_and_split_data, get_feature_names, FEATURE_COLUMNS
from train_evaluate import LR_NUMERIC, LR_BINARY, LR_CATEGORICAL

SEED = 42
rng = np.random.default_rng(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
VIZ_DIR = PROJECT_ROOT / "visualizations"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"


def explain_linear_regression(lr_pipe) -> pd.DataFrame:
    """Extract, print, and plot Linear Regression coefficients."""
    prep = lr_pipe.named_steps["preprocessor"]
    model = lr_pipe.named_steps["model"]
    raw_names = list(prep.get_feature_names_out())
    clean_names = [
        n.replace("num__", "").replace("bin__", "").replace("cat__", "")
        for n in raw_names
    ]
    coef_df = pd.DataFrame({
        "feature": clean_names,
        "coefficient": model.coef_,
        "abs_coef": np.abs(model.coef_),
    }).sort_values("abs_coef", ascending=False)

    print("\n" + "=" * 70)
    print("EXPLAINABILITY 1: LINEAR REGRESSION COEFFICIENTS")
    print("=" * 70)
    print(f"Intercept (baseline: hr=0, month=1, weekday=0(Sun), weather=1, year=0, avg weather): {model.intercept_:.2f}")
    print("\nTop 15 largest-magnitude coefficients:")
    print(coef_df.head(15)[["feature", "coefficient"]].round(2).to_string(index=False))

    top_pos = coef_df.sort_values("coefficient", ascending=False).head(10)
    top_neg = coef_df.sort_values("coefficient", ascending=True).head(10)
    plot_df = pd.concat([top_neg, top_pos]).sort_values("coefficient")

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    colors = ["#DC2626" if c < 0 else "#2563EB" for c in plot_df["coefficient"]]
    ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
    ax.axvline(0, color="#0F172A", linewidth=1.0)
    ax.set_title("Linear Regression: Top 10 Positive & Top 10 Negative Coefficients\n(Numeric features: per +1 SD; Binary/Dummies: rental change vs baseline)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Coefficient Value (Change in Hourly Rentals, cnt)")
    fig.savefig(VIZ_DIR / "14_lr_coefficients.png")
    plt.close(fig)

    coef_df.to_csv(MODELS_DIR / "lr_coefficients.csv", index=False)
    return coef_df


def _group_encoded_name(name: str) -> str:
    """Map one-hot encoded column name back to its original raw/engineered feature."""
    for base in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if name == base or name.startswith(base + "_"):
            return base
    return name


def explain_decision_tree(dt_pipe) -> pd.DataFrame:
    """Plot both detailed encoded importances and aggregated feature importances."""
    prep = dt_pipe.named_steps["preprocessor"]
    model = dt_pipe.named_steps["model"]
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
    top_encoded = imp_df.sort_values("importance", ascending=False).head(15)

    print("\n" + "=" * 70)
    print("EXPLAINABILITY 2: DECISION TREE FEATURE IMPORTANCE (MDI)")
    print("=" * 70)
    print("Aggregated importance by original feature (top 12):")
    print(grouped.head(12).round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(data=grouped.head(12), y="base_feature", x="importance", color="#F59E0B", ax=axes[0])
    axes[0].set_title("Aggregated by Original Feature (Top 12)")
    axes[0].set_xlabel("Total MSE Reduction Share")
    axes[0].set_ylabel("")

    sns.barplot(data=top_encoded, y="encoded_feature", x="importance", color="#D97706", ax=axes[1])
    axes[1].set_title("Individual Encoded Features (Top 15)")
    axes[1].set_xlabel("MSE Reduction Share")
    axes[1].set_ylabel("")

    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Decision Tree Regressor: Feature Importance", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "15_dt_feature_importance.png")
    plt.close(fig)

    grouped.to_csv(MODELS_DIR / "dt_feature_importance.csv", index=False)
    return grouped


def explain_ann(ann_model, ann_prep, X_val: pd.DataFrame, y_val: pd.Series) -> pd.DataFrame:
    """
    Explain ANN using:
      1) Permutation Feature Importance on raw input columns (Validation set)
         -> Shuffling each original column measures exact RMSE increase (handles
            one-hot groups cleanly and accurately!).
      2) One-dimensional partial-dependence-style effect curves for temp, hum,
         and hour (split by workingday).
    """
    print("\n" + "=" * 70)
    print("EXPLAINABILITY 3: ANN PERMUTATION IMPORTANCE (VALIDATION SET)")
    print("=" * 70)

    y_true = y_val.to_numpy(dtype=float)
    X_va_base = ann_prep.transform(X_val).astype(np.float32)
    base_pred = np.clip(ann_model.predict(X_va_base, verbose=0).ravel(), 0.0, None)
    base_rmse = float(np.sqrt(mean_squared_error(y_true, base_pred)))
    print(f"Baseline ANN Validation RMSE: {base_rmse:.2f}")

    # Repeat 5 permutations per feature for stability
    n_repeats = 5
    results = []
    for col in FEATURE_COLUMNS:
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_val.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            # Keep derived columns consistent? No — standard permutation measures marginal sensitivity
            X_p_enc = ann_prep.transform(X_perm).astype(np.float32)
            p_pred = np.clip(ann_model.predict(X_p_enc, verbose=0).ravel(), 0.0, None)
            p_rmse = float(np.sqrt(mean_squared_error(y_true, p_pred)))
            deltas.append(p_rmse - base_rmse)
        results.append({
            "feature": col,
            "rmse_increase_mean": float(np.mean(deltas)),
            "rmse_increase_std": float(np.std(deltas)),
        })

    perm_df = pd.DataFrame(results).sort_values("rmse_increase_mean", ascending=False)
    print("\nPermutation Importance (RMSE increase when feature is shuffled):")
    print(perm_df.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.barh(
        perm_df["feature"][::-1],
        perm_df["rmse_increase_mean"][::-1],
        xerr=perm_df["rmse_increase_std"][::-1],
        color="#2563EB",
        capsize=3,
    )
    ax.axvline(0, color="#0F172A", linewidth=1.0)
    ax.set_title("ANN (Keras): Permutation Feature Importance (Validation Set)\n(Increase in RMSE when feature values are randomly shuffled)", fontsize=12, fontweight="bold")
    ax.set_xlabel("RMSE Increase (rentals/hour)")
    fig.savefig(VIZ_DIR / "16_ann_permutation_importance.png")
    plt.close(fig)

    # Partial-dependence-style feature effect plots (average predicted demand across Validation rows)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # 1) Temperature effect (°C)
    temp_grid = np.linspace(0.05, 0.95, 25)
    temp_preds = []
    for t in temp_grid:
        X_tmp = X_val.copy()
        X_tmp["temp"] = t
        p = np.clip(ann_model.predict(ann_prep.transform(X_tmp).astype(np.float32), verbose=0).ravel(), 0.0, None)
        temp_preds.append(p.mean())
    axes[0].plot(temp_grid * 41.0, temp_preds, color="#DC2626", linewidth=2.4, marker="o", markersize=4)
    axes[0].set_title("ANN Effect: Temperature (°C)")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Avg Predicted Rentals/hr")

    # 2) Humidity effect (%)
    hum_grid = np.linspace(0.15, 1.0, 20)
    hum_preds = []
    for h in hum_grid:
        X_tmp = X_val.copy()
        X_tmp["hum"] = h
        p = np.clip(ann_model.predict(ann_prep.transform(X_tmp).astype(np.float32), verbose=0).ravel(), 0.0, None)
        hum_preds.append(p.mean())
    axes[1].plot(hum_grid * 100.0, hum_preds, color="#0D9488", linewidth=2.4, marker="o", markersize=4)
    axes[1].set_title("ANN Effect: Humidity (%)")
    axes[1].set_xlabel("Relative Humidity (%)")
    axes[1].set_ylabel("Avg Predicted Rentals/hr")

    # 3) Hour × Workingday effect (shows ANN learned the interaction!)
    hours = list(range(24))
    for wd, color, label in [(1, "#2563EB", "Working Day"), (0, "#F97316", "Non-Working Day")]:
        h_preds = []
        for hr in hours:
            X_tmp = X_val.copy()
            X_tmp["hour"] = hr
            X_tmp["workingday"] = wd
            X_tmp["is_weekend"] = 1 - wd
            X_tmp["is_rush_hour"] = int((wd == 1) and (hr in [7, 8, 9, 17, 18, 19]))
            X_tmp["time_period"] = (
                "night" if hr <= 5 else "morning" if hr <= 11 else "afternoon" if hr <= 16 else "evening"
            )
            p = np.clip(ann_model.predict(ann_prep.transform(X_tmp).astype(np.float32), verbose=0).ravel(), 0.0, None)
            h_preds.append(p.mean())
        axes[2].plot(hours, h_preds, color=color, linewidth=2.2, marker="o", markersize=4, label=label)
    axes[2].set_xticks(range(0, 24, 2))
    axes[2].set_title("ANN Learned Interaction: Hour × Working Day")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("Avg Predicted Rentals/hr")
    axes[2].legend(fontsize=8.5)

    fig.suptitle("ANN (Keras) Feature Effects — Partial Dependence Analysis (Validation Set)", fontsize=13, fontweight="bold", y=1.03)
    fig.savefig(VIZ_DIR / "17_ann_feature_effects.png")
    plt.close(fig)

    perm_df.to_csv(MODELS_DIR / "ann_permutation_importance.csv", index=False)
    return perm_df


def main() -> None:
    from tensorflow import keras

    _, _, X_val, y_val, _, _, _ = load_and_split_data()

    lr_pipe = joblib.load(MODELS_DIR / "linear_regression.joblib")
    dt_pipe = joblib.load(MODELS_DIR / "decision_tree.joblib")
    ann_model = keras.models.load_model(MODELS_DIR / "ann_model.keras")
    ann_prep = joblib.load(MODELS_DIR / "ann_preprocessor.joblib")

    explain_linear_regression(lr_pipe)
    explain_decision_tree(dt_pipe)
    explain_ann(ann_model, ann_prep, X_val, y_val)

    print(f"\nAll explainability charts saved to: {VIZ_DIR}")


if __name__ == "__main__":
    main()
