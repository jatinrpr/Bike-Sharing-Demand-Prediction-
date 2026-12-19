"""
Full GPU Training & Hyperparameter Tuning Script — TensorFlow/Keras ANN
UCI Bike Sharing Dataset (hour.csv)

IMPORTANT (Windows + NVIDIA GPU):
    TensorFlow 2.11+ dropped NATIVE Windows GPU support.
    To train on your NVIDIA GeForce RTX 3050 GPU with TensorFlow/Keras, run this
    script inside ONE of the following Linux environments:
      1. WSL2 (Ubuntu) on your PC:
             pip install "tensorflow[and-cuda]" pandas numpy scikit-learn matplotlib joblib
             python3 src/train_ann_gpu.py
      2. Google Colab / Kaggle Notebook (enable GPU runtime T4):
             Upload the project folder (or data/hour.csv + src/features.py + src/train_ann_gpu.py)
             !python src/train_ann_gpu.py

What this script does:
    - Detects GPU and enables memory growth (safe for 4 GB VRAM GPUs like RTX 3050)
    - Uses exact leak-free chronological 70 / 15 / 15 split from src/features.py
    - Trains up to 300 epochs with EarlyStopping (patience=25) & ReduceLROnPlateau
    - Tunes multiple ANN architectures, dropout, learning rate, and batch size
    - Saves best evaluated model, preprocessor, tuning table, and learning curve PNG
    - Optional `--refit-production` flag retrains the winning config on Train + Val
      using the best epoch count (for final deployment, without touching evaluation)
    - Optional `--require-gpu` flag aborts immediately if no GPU is detected
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple, Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from features import load_and_split_data, build_preprocessor

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
VIZ_DIR = PROJECT_ROOT / "visualizations"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)


def configure_gpu(require_gpu: bool = False) -> str:
    """Detect NVIDIA GPU, enable memory growth, and report active device."""
    gpus = tf.config.list_physical_devices("GPU")
    print("=" * 72)
    print(f"TensorFlow version : {tf.__version__}")
    print(f"Detected GPUs      : {len(gpus)} -> {gpus}")
    print(f"Detected CPUs      : {len(tf.config.list_physical_devices('CPU'))}")

    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            details = tf.config.experimental.get_device_details(gpus[0])
            gpu_name = details.get("device_name", gpus[0].name)
            print(f"Active device      : GPU ({gpu_name}) [memory growth enabled]")
            print("=" * 72)
            return gpu_name
        except RuntimeError as exc:
            print(f"Warning while configuring GPU: {exc}")
            return "GPU"

    print("WARNING: No GPU detected by TensorFlow!")
    print("  - On native Windows, TensorFlow 2.11+ is CPU-only.")
    print("  - Run inside WSL2 (Ubuntu) with `pip install \"tensorflow[and-cuda]\"`")
    print("    OR on Google Colab / Kaggle with a GPU runtime.")
    print("=" * 72)
    if require_gpu:
        raise SystemExit("Aborting because --require-gpu was set and no GPU was found.")
    return "CPU"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and RMSLE after clipping negative predictions to 0."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    return {
        "MAE": float(mean_absolute_error(y_t, y_p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y_t), np.log1p(y_p)))),
    }


def build_model(
    input_dim: int,
    units: Tuple[int, ...],
    dropout: float,
    use_batchnorm: bool,
    learning_rate: float,
    loss_name: str = "mse",
) -> keras.Model:
    """Build a feed-forward MLP regression model for bike demand prediction."""
    tf.keras.utils.set_random_seed(SEED)
    model = keras.Sequential(name="bike_demand_ann_gpu")
    model.add(layers.Input(shape=(input_dim,)))
    for u in units:
        model.add(layers.Dense(u))
        if use_batchnorm:
            model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="linear"))  # Regression output

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_name,
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def save_learning_curve(history_dict: Dict[str, Any], cfg: Dict[str, Any], device_label: str) -> None:
    """Plot and save training vs validation MSE loss and RMSE curves."""
    epochs_x = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].plot(epochs_x, history_dict["loss"], linewidth=2.0, color="#2563EB", label="Train Loss")
    axes[0].plot(epochs_x, history_dict["val_loss"], linewidth=2.0, color="#DC2626", label="Validation Loss")
    axes[0].set_title("Training vs Validation Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()

    axes[1].plot(epochs_x, history_dict["rmse"], linewidth=2.0, color="#2563EB", label="Train RMSE")
    axes[1].plot(epochs_x, history_dict["val_rmse"], linewidth=2.0, color="#DC2626", label="Validation RMSE")
    axes[1].set_title("Training vs Validation RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (rentals/hour)")
    axes[1].legend()

    fig.suptitle(
        f"Full ANN Training ({device_label}) — Layers {cfg['units']}, dropout={cfg['dropout']}, lr={cfg['lr']}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    out_path = VIZ_DIR / "18_ann_gpu_learning_curve.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved learning curve -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full GPU training for Bike Sharing Keras ANN")
    parser.add_argument("--epochs", type=int, default=300, help="Max epochs per config (default: 300)")
    parser.add_argument("--patience", type=int, default=25, help="EarlyStopping patience (default: 25)")
    parser.add_argument("--require-gpu", action="store_true", help="Exit if no GPU is detected")
    parser.add_argument(
        "--refit-production",
        action="store_true",
        help="Also refit winning architecture on Train + Validation and save models/ann_gpu_production.keras",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="Keras fit verbosity (0=silent, 1=progress bar, 2=one line per epoch)",
    )
    args = parser.parse_args()

    device_label = configure_gpu(require_gpu=args.require_gpu)

    # Load engineered features & strict chronological split (ZERO leakage)
    X_train, y_train, X_val, y_val, X_test, y_test, _ = load_and_split_data()
    preprocessor = build_preprocessor(scale_numeric=True, drop_first=False)

    X_tr = preprocessor.fit_transform(X_train).astype(np.float32)
    X_va = preprocessor.transform(X_val).astype(np.float32)
    X_te = preprocessor.transform(X_test).astype(np.float32)

    y_tr = y_train.to_numpy(dtype=np.float32)
    y_va = y_val.to_numpy(dtype=np.float32)
    y_te = y_test.to_numpy(dtype=np.float32)

    print(f"Data shapes -> Train: {X_tr.shape} | Val: {X_va.shape} | Test: {X_te.shape}\n")

    # Comprehensive search grid tailored for RTX 3050 / T4 GPU
    configs = [
        {"units": (64, 32),           "dropout": 0.00, "bn": False, "lr": 1e-3, "batch_size": 64},
        {"units": (128, 64),          "dropout": 0.05, "bn": False, "lr": 1e-3, "batch_size": 64},
        {"units": (128, 64, 32),      "dropout": 0.10, "bn": False, "lr": 1e-3, "batch_size": 128},
        {"units": (128, 64, 32),      "dropout": 0.10, "bn": True,  "lr": 1e-3, "batch_size": 128},
        {"units": (256, 128, 64),     "dropout": 0.15, "bn": False, "lr": 1e-3, "batch_size": 128},
        {"units": (256, 128, 64, 32), "dropout": 0.20, "bn": True,  "lr": 8e-4, "batch_size": 256},
    ]

    best_val_rmse = float("inf")
    best_cfg = None
    best_epoch = None
    best_history = None
    best_model_path = MODELS_DIR / "ann_gpu_best.keras"
    temp_ckpt = MODELS_DIR / "_tmp_ann_gpu.keras"
    results = []

    for i, cfg in enumerate(configs, start=1):
        print(f"\n--- Config {i}/{len(configs)}: {cfg} ---")
        t0 = time.perf_counter()

        model = build_model(
            input_dim=X_tr.shape[1],
            units=cfg["units"],
            dropout=cfg["dropout"],
            use_batchnorm=cfg["bn"],
            learning_rate=cfg["lr"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(8, args.patience // 3),
                min_lr=1e-5,
                verbose=1,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(temp_ckpt),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            ),
        ]

        history = model.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=args.epochs,
            batch_size=cfg["batch_size"],
            callbacks=callbacks,
            verbose=args.verbose,
        )
        elapsed = time.perf_counter() - t0

        val_losses = history.history["val_loss"]
        cfg_best_epoch = int(np.argmin(val_losses) + 1)
        epochs_ran = len(val_losses)

        va_pred = np.clip(model.predict(X_va, verbose=0).ravel(), 0.0, None)
        te_pred = np.clip(model.predict(X_te, verbose=0).ravel(), 0.0, None)
        va_m = compute_metrics(y_va, va_pred)
        te_m = compute_metrics(y_te, te_pred)

        print(
            f"Finished Config {i} in {elapsed:.1f}s | best_epoch={cfg_best_epoch}/{epochs_ran} | "
            f"Val RMSE={va_m['RMSE']:.2f}, Val MAE={va_m['MAE']:.2f}, Val RMSLE={va_m['RMSLE']:.4f} | "
            f"Test RMSE={te_m['RMSE']:.2f}"
        )

        results.append({
            "config_id": i,
            "units": str(cfg["units"]),
            "dropout": cfg["dropout"],
            "batch_norm": cfg["bn"],
            "lr": cfg["lr"],
            "batch_size": cfg["batch_size"],
            "best_epoch": cfg_best_epoch,
            "epochs_ran": epochs_ran,
            "time_sec": round(elapsed, 2),
            "val_MAE": round(va_m["MAE"], 2),
            "val_RMSE": round(va_m["RMSE"], 2),
            "val_RMSLE": round(va_m["RMSLE"], 4),
            "test_MAE": round(te_m["MAE"], 2),
            "test_RMSE": round(te_m["RMSE"], 2),
            "test_RMSLE": round(te_m["RMSLE"], 4),
        })

        if va_m["RMSE"] < best_val_rmse:
            best_val_rmse = va_m["RMSE"]
            best_cfg = cfg
            best_epoch = cfg_best_epoch
            best_history = history.history
            model.save(best_model_path)

    if temp_ckpt.exists():
        temp_ckpt.unlink()

    # Save preprocessor, results table, learning curve, and JSON summary
    joblib.dump(preprocessor, MODELS_DIR / "ann_gpu_preprocessor.joblib")
    results_df = pd.DataFrame(results).sort_values("val_RMSE")
    results_df.to_csv(MODELS_DIR / "ann_gpu_tuning_results.csv", index=False)
    save_learning_curve(best_history, best_cfg, device_label)

    # Reload best evaluated model for clean final summary
    best_model = keras.models.load_model(best_model_path)
    final_metrics = {
        "train": compute_metrics(y_tr, best_model.predict(X_tr, verbose=0).ravel()),
        "validation": compute_metrics(y_va, best_model.predict(X_va, verbose=0).ravel()),
        "test": compute_metrics(y_te, best_model.predict(X_te, verbose=0).ravel()),
    }

    print("\n" + "=" * 72)
    print("ALL CONFIGS RANKED BY VALIDATION RMSE")
    print("=" * 72)
    print(results_df.to_string(index=False))

    print("\n" + "=" * 72)
    print(f"BEST MODEL (saved to {best_model_path})")
    print(f"Config     : {best_cfg}")
    print(f"Best Epoch : {best_epoch}")
    for split_name, m in final_metrics.items():
        print(f"  {split_name:10s} -> MAE={m['MAE']:6.2f} | RMSE={m['RMSE']:6.2f} | RMSLE={m['RMSLE']:.4f}")
    print("=" * 72)

    summary = {
        "device": device_label,
        "best_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_cfg.items()},
        "best_epoch": best_epoch,
        "metrics": final_metrics,
    }

    # Optional: refit on Train + Validation using locked best_epoch for production inference
    if args.refit_production:
        print("\n" + "=" * 72)
        print(f"REFITTING PRODUCTION MODEL ON TRAIN + VALIDATION ({best_epoch} epochs)...")
        print("=" * 72)
        X_tv_raw = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
        y_tv = np.concatenate([y_tr, y_va])

        prod_prep = build_preprocessor(scale_numeric=True, drop_first=False)
        X_tv = prod_prep.fit_transform(X_tv_raw).astype(np.float32)

        prod_model = build_model(
            input_dim=X_tv.shape[1],
            units=best_cfg["units"],
            dropout=best_cfg["dropout"],
            use_batchnorm=best_cfg["bn"],
            learning_rate=best_cfg["lr"],
        )
        prod_model.fit(
            X_tv, y_tv,
            epochs=best_epoch,
            batch_size=best_cfg["batch_size"],
            verbose=args.verbose,
        )
        prod_model_path = MODELS_DIR / "ann_gpu_production.keras"
        prod_model.save(prod_model_path)
        joblib.dump(prod_prep, MODELS_DIR / "ann_gpu_production_preprocessor.joblib")
        prod_te_m = compute_metrics(y_te, prod_model.predict(prod_prep.transform(X_test).astype(np.float32), verbose=0).ravel())
        print(f"Production model saved -> {prod_model_path}")
        print(f"Production Test check  -> MAE={prod_te_m['MAE']:.2f} | RMSE={prod_te_m['RMSE']:.2f} | RMSLE={prod_te_m['RMSLE']:.4f}")
        summary["production_test_metrics"] = prod_te_m

    with open(MODELS_DIR / "ann_gpu_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
