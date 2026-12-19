"""
Stage 4 & 5: Model Building, Hyperparameter Tuning, and Chronological Evaluation
UCI Bike Sharing Dataset (hour.csv)

Trains EXACTLY three regression models required by the project:
    1. Linear Regression (baseline, full-rank non-redundant feature set for stable coefficients)
    2. Decision Tree Regressor (baseline unpruned vs TimeSeriesSplit-tuned pruned tree)
    3. Artificial Neural Network (TensorFlow/Keras feed-forward MLP, ReLU, Adam, MSE, EarlyStopping)

Evaluation:
    - Metrics: MAE, RMSE, RMSLE (predictions clipped to >= 0 before RMSLE and final count reporting)
    - Strict chronological Train (70%) / Validation (15%) / Test (15%) split (NO shuffling)
    - Best model selected by Validation RMSE (and cross-checked with Validation MAE & RMSLE)
    - Final unbiased performance reported on the held-out Test set
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, Any, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Quiet TF INFO logs

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import (
    load_and_split_data,
    build_preprocessor,
    get_feature_names,
    NUMERIC_FEATURES,
)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
VIZ_DIR = PROJECT_ROOT / "visualizations"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# Clean plotting theme
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

# For Linear Regression ONLY: drop exact linear combinations that cause SVD/collinearity
# blow-up in unregularized OLS coefficients while preserving identical predictive power:
#   - time_period is an exact sum of hour dummies
#   - is_weekend is an exact sum of weekday_0 + weekday_6 (and workingday = 1 - weekend - holiday)
#   - season overlaps almost completely with month dummies
#   - workingday = 1 - holiday - weekday_0 - weekday_6 (exact linear combination with intercept)
LR_NUMERIC = ["temp", "hum", "windspeed", "day"]
LR_BINARY = ["year", "holiday", "is_rush_hour"]
LR_CATEGORICAL = ["month", "hour", "weekday", "weathersit"]


def build_lr_preprocessor() -> ColumnTransformer:
    """Full-rank, scaled preprocessor specifically for clean OLS Linear Regression."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    bin_pipe = Pipeline([("passthrough", "passthrough")])  # Keep 0/1 interpretable as exact rental delta
    cat_pipe = Pipeline([
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, LR_NUMERIC),
            ("bin", bin_pipe, LR_BINARY),
            ("cat", cat_pipe, LR_CATEGORICAL),
        ],
        remainder="drop",
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE, RMSE, and RMSLE.
    Predictions are clipped to >= 0 because bike rental counts cannot be negative
    (and log1p(x) requires x > -1).
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_clipped = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_clipped)))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true_arr), np.log1p(y_pred_clipped))))
    return {"MAE": mae, "RMSE": rmse, "RMSLE": rmsle}


def train_linear_regression(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> Tuple[Pipeline, Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Train baseline Linear Regression (no extensive tuning, as specified)."""
    print("\n" + "=" * 70)
    print("MODEL 1: LINEAR REGRESSION (BASELINE)")
    print("=" * 70)

    lr_pipe = Pipeline([
        ("preprocessor", build_lr_preprocessor()),
        ("model", LinearRegression()),
    ])
    lr_pipe.fit(X_train, y_train)

    # Check numerical rank to confirm zero exact multicollinearity blow-up
    X_tr_enc = lr_pipe.named_steps["preprocessor"].transform(X_train)
    rank = np.linalg.matrix_rank(X_tr_enc)
    print(f"Encoded LR matrix shape: {X_tr_enc.shape} | Matrix rank: {rank}")

    preds = {
        "train": np.clip(lr_pipe.predict(X_train), 0.0, None),
        "val": np.clip(lr_pipe.predict(X_val), 0.0, None),
        "test": np.clip(lr_pipe.predict(X_test), 0.0, None),
    }
    raw_val_neg = int((lr_pipe.predict(X_val) < 0).sum())
    print(f"Raw negative predictions on Validation (clipped to 0): {raw_val_neg} / {len(y_val)}")

    metrics = {
        "train": compute_metrics(y_train, preds["train"]),
        "val": compute_metrics(y_val, preds["val"]),
        "test": compute_metrics(y_test, preds["test"]),
    }
    for split_name, m in metrics.items():
        print(f"  {split_name:5s} -> MAE={m['MAE']:6.2f} | RMSE={m['RMSE']:6.2f} | RMSLE={m['RMSLE']:.4f}")

    # Save trained pipeline
    joblib.dump(lr_pipe, MODELS_DIR / "linear_regression.joblib")
    return lr_pipe, metrics, preds


def train_and_tune_decision_tree(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> Tuple[Pipeline, Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Train an unpruned Decision Tree (to demonstrate overfitting) and tune a pruned
    Decision Tree using TimeSeriesSplit CV inside Train (ZERO validation/test leakage).
    """
    print("\n" + "=" * 70)
    print("MODEL 2: DECISION TREE REGRESSOR (DEFAULT VS TUNED)")
    print("=" * 70)

    # 1. Default unpruned tree (for overfitting illustration)
    unpruned_pipe = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", DecisionTreeRegressor(random_state=SEED)),
    ])
    unpruned_pipe.fit(X_train, y_train)
    u_tr = compute_metrics(y_train, unpruned_pipe.predict(X_train))
    u_val = compute_metrics(y_val, unpruned_pipe.predict(X_val))
    print(f"Unpruned DT (depth={unpruned_pipe.named_steps['model'].get_depth()}): "
          f"Train RMSE={u_tr['RMSE']:.2f} vs Val RMSE={u_val['RMSE']:.2f} (classic overfitting!)")

    # 2. Overfitting curve across max_depth (diagnostic chart)
    depths = [3, 5, 7, 9, 11, 13, 15, 18, 22, 28, None]
    tr_rmses, val_rmses, depth_labels = [], [], []
    prep_diag = build_preprocessor(scale_numeric=False, drop_first=False)
    Xt_diag = prep_diag.fit_transform(X_train)
    Xv_diag = prep_diag.transform(X_val)
    for d in depths:
        dt = DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=SEED)
        dt.fit(Xt_diag, y_train)
        tr_rmses.append(compute_metrics(y_train, dt.predict(Xt_diag))["RMSE"])
        val_rmses.append(compute_metrics(y_val, dt.predict(Xv_diag))["RMSE"])
        depth_labels.append("None" if d is None else str(d))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x_idx = range(len(depths))
    ax.plot(x_idx, tr_rmses, marker="o", linewidth=2.2, color="#2563EB", label="Train RMSE")
    ax.plot(x_idx, val_rmses, marker="s", linewidth=2.2, color="#DC2626", label="Validation RMSE")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(depth_labels)
    ax.set_title("Decision Tree Bias–Variance Trade-off: max_depth vs RMSE", fontsize=13, fontweight="bold")
    ax.set_xlabel("max_depth (with min_samples_leaf=5)")
    ax.set_ylabel("RMSE (rentals/hour)")
    ax.legend()
    fig.savefig(VIZ_DIR / "10_dt_overfitting_curve.png")
    plt.close(fig)

    # 3. Hyperparameter tuning via TimeSeriesSplit CV inside Train ONLY
    dt_pipe = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False, drop_first=False)),
        ("model", DecisionTreeRegressor(random_state=SEED)),
    ])
    param_grid = {
        "model__max_depth": [8, 12, 16, 20, None],
        "model__min_samples_split": [2, 10, 20, 40],
        "model__min_samples_leaf": [1, 3, 5, 10],
    }
    tscv = TimeSeriesSplit(n_splits=5)
    grid = GridSearchCV(
        estimator=dt_pipe,
        param_grid=param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_dt = grid.best_estimator_
    best_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    print(f"Best DT params (5-fold TimeSeriesSplit CV on Train): {best_params}")
    print(f"Best CV RMSE (Train folds): {-grid.best_score_:.2f}")
    print(f"Actual tree depth={best_dt.named_steps['model'].get_depth()}, "
          f"n_leaves={best_dt.named_steps['model'].get_n_leaves()}")

    preds = {
        "train": np.clip(best_dt.predict(X_train), 0.0, None),
        "val": np.clip(best_dt.predict(X_val), 0.0, None),
        "test": np.clip(best_dt.predict(X_test), 0.0, None),
    }
    metrics = {
        "train": compute_metrics(y_train, preds["train"]),
        "val": compute_metrics(y_val, preds["val"]),
        "test": compute_metrics(y_test, preds["test"]),
    }
    for split_name, m in metrics.items():
        print(f"  {split_name:5s} -> MAE={m['MAE']:6.2f} | RMSE={m['RMSE']:6.2f} | RMSLE={m['RMSLE']:.4f}")

    joblib.dump(best_dt, MODELS_DIR / "decision_tree.joblib")
    meta = {
        "best_params": best_params,
        "unpruned_train_rmse": u_tr["RMSE"],
        "unpruned_val_rmse": u_val["RMSE"],
        "unpruned_depth": int(unpruned_pipe.named_steps["model"].get_depth()),
        "tuned_depth": int(best_dt.named_steps["model"].get_depth()),
        "tuned_leaves": int(best_dt.named_steps["model"].get_n_leaves()),
    }
    return best_dt, metrics, preds, meta


def build_ann(input_dim: int, units: Tuple[int, ...], dropout: float, learning_rate: float):
    """Build a feed-forward Keras MLP for regression (ReLU hidden layers, 1 linear output, Adam, MSE)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(SEED)
    model = keras.Sequential(name="bike_demand_ann")
    model.add(layers.Input(shape=(input_dim,)))
    for u in units:
        model.add(layers.Dense(u, activation="relu"))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="linear"))  # Continuous regression output

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def train_and_tune_ann(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> Tuple[Any, Pipeline, Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Tune a TensorFlow/Keras feed-forward ANN on the chronological Validation set
    (with EarlyStopping restoring best weights) using a leak-free scaled preprocessor
    fitted ONLY on Train.
    """
    import tensorflow as tf
    from tensorflow import keras

    print("\n" + "=" * 70)
    print(f"MODEL 3: ARTIFICIAL NEURAL NETWORK (TENSORFLOW {tf.__version__} / KERAS)")
    print("=" * 70)

    preprocessor = build_preprocessor(scale_numeric=True, drop_first=False)
    X_tr = preprocessor.fit_transform(X_train).astype(np.float32)
    X_va = preprocessor.transform(X_val).astype(np.float32)
    X_te = preprocessor.transform(X_test).astype(np.float32)

    y_tr = y_train.to_numpy(dtype=np.float32)
    y_va = y_val.to_numpy(dtype=np.float32)
    y_te = y_test.to_numpy(dtype=np.float32)

    # Small, principled hyperparameter search over architecture, dropout, LR, and batch size
    configs = [
        {"units": (64, 32), "dropout": 0.0, "lr": 1e-3, "batch_size": 64},
        {"units": (128, 64, 32), "dropout": 0.1, "lr": 1e-3, "batch_size": 64},
        {"units": (128, 64, 32), "dropout": 0.0, "lr": 2e-3, "batch_size": 128},
        {"units": (256, 128, 64), "dropout": 0.15, "lr": 1e-3, "batch_size": 64},
    ]

    best_cfg = None
    best_model = None
    best_history = None
    best_val_rmse = float("inf")
    tuning_results = []

    for i, cfg in enumerate(configs, start=1):
        model = build_ann(
            input_dim=X_tr.shape[1],
            units=cfg["units"],
            dropout=cfg["dropout"],
            learning_rate=cfg["lr"],
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        )
        history = model.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=80,
            batch_size=cfg["batch_size"],
            callbacks=[early_stop],
            verbose=0,
        )
        va_preds = np.clip(model.predict(X_va, verbose=0).ravel(), 0.0, None)
        va_metrics = compute_metrics(y_va, va_preds)
        epochs_ran = len(history.history["loss"])
        tuning_results.append({
            **cfg,
            "units": str(cfg["units"]),
            "epochs_ran": epochs_ran,
            "val_MAE": va_metrics["MAE"],
            "val_RMSE": va_metrics["RMSE"],
            "val_RMSLE": va_metrics["RMSLE"],
        })
        print(
            f"  Config {i}/{len(configs)} units={str(cfg['units']):15s} drop={cfg['dropout']:.2f} "
            f"lr={cfg['lr']:.0e} bs={cfg['batch_size']:3d} | epochs={epochs_ran:2d} | "
            f"Val RMSE={va_metrics['RMSE']:6.2f} | Val RMSLE={va_metrics['RMSLE']:.4f}"
        )

        if va_metrics["RMSE"] < best_val_rmse:
            best_val_rmse = va_metrics["RMSE"]
            best_cfg = cfg
            best_model = model
            best_history = history.history

    print(f"\nSelected best ANN config: {best_cfg}")
    preds = {
        "train": np.clip(best_model.predict(X_tr, verbose=0).ravel(), 0.0, None),
        "val": np.clip(best_model.predict(X_va, verbose=0).ravel(), 0.0, None),
        "test": np.clip(best_model.predict(X_te, verbose=0).ravel(), 0.0, None),
    }
    metrics = {
        "train": compute_metrics(y_tr, preds["train"]),
        "val": compute_metrics(y_va, preds["val"]),
        "test": compute_metrics(y_te, preds["test"]),
    }
    for split_name, m in metrics.items():
        print(f"  {split_name:5s} -> MAE={m['MAE']:6.2f} | RMSE={m['RMSE']:6.2f} | RMSLE={m['RMSLE']:.4f}")

    # Plot learning curve (MSE loss and RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    epochs_x = range(1, len(best_history["loss"]) + 1)
    axes[0].plot(epochs_x, best_history["loss"], linewidth=2.0, color="#2563EB", label="Train MSE")
    axes[0].plot(epochs_x, best_history["val_loss"], linewidth=2.0, color="#DC2626", label="Validation MSE")
    axes[0].set_title("ANN Training vs Validation Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()

    axes[1].plot(epochs_x, best_history["rmse"], linewidth=2.0, color="#2563EB", label="Train RMSE")
    axes[1].plot(epochs_x, best_history["val_rmse"], linewidth=2.0, color="#DC2626", label="Validation RMSE")
    axes[1].set_title("ANN Training vs Validation RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (rentals/hour)")
    axes[1].legend()

    fig.suptitle(f"Best ANN Learning Curves — Layers {best_cfg['units']}, Early Stopping", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "11_ann_learning_curve.png")
    plt.close(fig)

    # Save Keras model + its fitted preprocessor
    best_model.save(MODELS_DIR / "ann_model.keras")
    joblib.dump(preprocessor, MODELS_DIR / "ann_preprocessor.joblib")
    pd.DataFrame(tuning_results).to_csv(MODELS_DIR / "ann_tuning_results.csv", index=False)

    meta = {
        "best_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_cfg.items()},
        "epochs_ran": len(best_history["loss"]),
        "input_dim": int(X_tr.shape[1]),
        "total_params": int(best_model.count_params()),
    }
    return best_model, preprocessor, metrics, preds, meta


def plot_model_comparison(comp_df: pd.DataFrame) -> None:
    """Bar charts comparing MAE, RMSE, and RMSLE across Validation and Test sets."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    metrics_info = [
        ("MAE", "Mean Absolute Error (lower is better)"),
        ("RMSE", "Root Mean Squared Error (lower is better)"),
        ("RMSLE", "Root Mean Squared Log Error (lower is better)"),
    ]
    colors = ["#64748B", "#F59E0B", "#2563EB"]
    val_test = comp_df[comp_df["Split"].isin(["Validation", "Test"])]

    for ax, (metric, subtitle) in zip(axes, metrics_info):
        sns.barplot(
            data=val_test, x="Split", y=metric, hue="Model",
            palette=colors, ax=ax
        )
        for container in ax.containers:
            fmt = "%.4f" if metric == "RMSLE" else "%.1f"
            ax.bar_label(container, fmt=fmt, fontsize=8.5, padding=3)
        ax.set_ylim(0, val_test[metric].max() * 1.18)
        ax.set_title(f"{metric}\n({subtitle})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), frameon=True, fontsize=9.5)
    fig.suptitle("Model Comparison: Validation & Final Held-Out Test Performance", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(VIZ_DIR / "12_model_comparison.png")
    plt.close(fig)


def plot_actual_vs_predicted(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    all_preds: Dict[str, Dict[str, np.ndarray]],
    best_model_name: str,
) -> None:
    """Plot actual vs predicted scatter and a 7-day chronological forecast zoom on the Test set."""
    y_true = y_test.to_numpy()
    best_pred = all_preds[best_model_name]["test"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.5]})

    # Scatter plot
    axes[0].scatter(y_true, best_pred, alpha=0.22, s=14, color="#2563EB", edgecolor=None)
    max_val = max(y_true.max(), best_pred.max())
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"Test Set: Actual vs Predicted\n({best_model_name})")
    axes[0].set_xlabel("Actual Hourly Rentals (cnt)")
    axes[0].set_ylabel("Predicted Hourly Rentals")
    axes[0].legend()

    # 7-day zoom window in early October 2012 (representative normal week in Test)
    ts = test_df["dteday"] + pd.to_timedelta(test_df["hr"], unit="h")
    mask = (ts >= "2012-10-08") & (ts < "2012-10-15")
    axes[1].plot(ts[mask], y_true[mask], color="#0F172A", linewidth=2.0, label="Actual Demand")
    axes[1].plot(ts[mask], all_preds["Linear Regression"]["test"][mask], color="#64748B", linestyle=":", linewidth=1.5, label="Linear Regression")
    axes[1].plot(ts[mask], all_preds["Decision Tree"]["test"][mask], color="#F59E0B", linestyle="--", linewidth=1.4, label="Decision Tree")
    axes[1].plot(ts[mask], all_preds["ANN (Keras)"]["test"][mask], color="#2563EB", linewidth=1.8, label="ANN (Keras)")
    axes[1].set_title("7-Day Forecast Comparison (Test Week: Oct 8–14, 2012)")
    axes[1].set_xlabel("Date / Hour")
    axes[1].set_ylabel("Hourly Rentals (cnt)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Held-Out Test Set Prediction Diagnostics", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "13_actual_vs_predicted.png")
    plt.close(fig)


def main() -> None:
    X_train, y_train, X_val, y_val, X_test, y_test, (train_df, val_df, test_df) = load_and_split_data()

    lr_pipe, lr_metrics, lr_preds = train_linear_regression(X_train, y_train, X_val, y_val, X_test, y_test)
    dt_pipe, dt_metrics, dt_preds, dt_meta = train_and_tune_decision_tree(X_train, y_train, X_val, y_val, X_test, y_test)
    ann_model, ann_prep, ann_metrics, ann_preds, ann_meta = train_and_tune_ann(X_train, y_train, X_val, y_val, X_test, y_test)

    # Assemble comparison table
    all_metrics = {
        "Linear Regression": lr_metrics,
        "Decision Tree": dt_metrics,
        "ANN (Keras)": ann_metrics,
    }
    all_preds = {
        "Linear Regression": lr_preds,
        "Decision Tree": dt_preds,
        "ANN (Keras)": ann_preds,
    }

    rows = []
    for model_name, split_dict in all_metrics.items():
        for split_key, split_label in [("train", "Train"), ("val", "Validation"), ("test", "Test")]:
            rows.append({
                "Model": model_name,
                "Split": split_label,
                "MAE": round(split_dict[split_key]["MAE"], 2),
                "RMSE": round(split_dict[split_key]["RMSE"], 2),
                "RMSLE": round(split_dict[split_key]["RMSLE"], 4),
            })
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    # Select best model strictly based on Validation RMSE
    val_df_res = comp_df[comp_df["Split"] == "Validation"].sort_values("RMSE")
    best_model_name = str(val_df_res.iloc[0]["Model"])
    best_val_row = val_df_res.iloc[0]
    best_test_row = comp_df[(comp_df["Model"] == best_model_name) & (comp_df["Split"] == "Test")].iloc[0]

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON TABLE")
    print("=" * 70)
    print(comp_df.to_string(index=False))
    print("\n" + "-" * 70)
    print(f"BEST MODEL (selected on Validation RMSE): {best_model_name}")
    print(f"  Validation -> MAE={best_val_row['MAE']:.2f}, RMSE={best_val_row['RMSE']:.2f}, RMSLE={best_val_row['RMSLE']:.4f}")
    print(f"  Final Test -> MAE={best_test_row['MAE']:.2f}, RMSE={best_test_row['RMSE']:.2f}, RMSLE={best_test_row['RMSLE']:.4f}")
    print("-" * 70)

    # Save visual comparisons
    plot_model_comparison(comp_df)
    plot_actual_vs_predicted(test_df, y_test, all_preds, best_model_name)

    # Save metadata JSON for explainability & reporting
    summary = {
        "best_model": best_model_name,
        "selection_metric": "Validation RMSE",
        "decision_tree": dt_meta,
        "ann": ann_meta,
        "comparison_table": rows,
    }
    with open(MODELS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved models & tables to: {MODELS_DIR}")
    print(f"Saved model charts to:    {VIZ_DIR}")


if __name__ == "__main__":
    main()
