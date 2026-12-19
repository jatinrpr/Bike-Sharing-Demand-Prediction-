"""
Stage 3: Feature Engineering, Chronological Split & Preprocessing Pipeline
UCI Bike Sharing Dataset (hour.csv)

Design principles:
    1. Zero data leakage: drop 'casual', 'registered', 'instant', 'dteday' from X.
    2. Chronological split ONLY (no random shuffling) because demand is time-dependent.
    3. All stateful preprocessing (median imputation, scaling, one-hot encoding) lives
       inside scikit-learn Pipelines/ColumnTransformers fitted ONLY on training data.
    4. Multicollinearity awareness: drop 'atemp' (r=0.9877 with 'temp').
    5. Clean reusable functions imported by Stage 4 (models), Stage 5 (tuning),
       and Stage 6 (explainability).
"""

from pathlib import Path
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"

# Columns that must NEVER enter the feature matrix X
LEAKAGE_COLS = ["casual", "registered"]
ID_DATE_COLS = ["instant", "dteday"]
MULTICOLLINEAR_DROP = ["atemp"]  # Pearson r = 0.9877 with 'temp'
TARGET_COL = "cnt"

# Feature groups after feature engineering
NUMERIC_FEATURES = ["temp", "hum", "windspeed", "day"]
BINARY_FEATURES = ["year", "holiday", "workingday", "is_weekend", "is_rush_hour"]
CATEGORICAL_FEATURES = ["season", "month", "hour", "weekday", "weathersit", "time_period"]
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def assign_time_period(hour: pd.Series) -> pd.Series:
    """
    Group 24 hours into intuitive business time periods:
        night      : 00:00 - 05:59 (overnight lull)
        morning    : 06:00 - 11:59 (morning commute & late morning)
        afternoon  : 12:00 - 16:59 (midday & early afternoon)
        evening    : 17:00 - 23:59 (evening commute & night leisure)
    """
    conditions = [
        hour.between(0, 5),
        hour.between(6, 11),
        hour.between(12, 16),
        hour.between(17, 23),
    ]
    labels = ["night", "morning", "afternoon", "evening"]
    return pd.Series(np.select(conditions, labels, default="unknown"), index=hour.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven calendar, time-period, and interaction features,
    and clean known disguised anomalies WITHOUT using any global statistics
    (so it is completely safe before splitting).
    """
    out = df.copy()
    out["dteday"] = pd.to_datetime(out["dteday"])

    # Sort strictly chronologically before anything else
    out = out.sort_values(["dteday", "hr"]).reset_index(drop=True)

    # Disguised sensor anomaly found in Stage 1 & 2:
    # 22 rows on 2011-03-10 have hum == 0. Mark as NaN so the pipeline imputes
    # them using ONLY the TRAINING SET median (zero leakage!).
    out["hum"] = out["hum"].replace(0.0, np.nan)

    # Collapse rare weathersit=4 (only 3 rows / 0.02%) into weathersit=3
    # ("adverse precipitation weather") to prevent unstable dummy columns.
    out["weathersit"] = out["weathersit"].replace(4, 3)

    # Explicit, readable time features
    out["hour"] = out["hr"]
    out["day"] = out["dteday"].dt.day
    out["month"] = out["mnth"]
    out["year"] = out["yr"]
    # 'weekday' already exists (0=Sun ... 6=Sat)

    # Weekend indicator (Sat=6, Sun=0)
    out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)

    # Rush hour indicator (derived from Stage 2 workingday x hour interaction!)
    # Captures commuter spikes on working days only (7-9 AM, 5-7 PM).
    out["is_rush_hour"] = (
        (out["workingday"] == 1) & (out["hour"].isin([7, 8, 9, 17, 18, 19]))
    ).astype(int)

    # Morning / afternoon / evening / night periods
    out["time_period"] = assign_time_period(out["hour"])

    return out


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split sorted hourly data chronologically into train / validation / test sets.
    NO random shuffling is allowed because bike demand is time-dependent.
    """
    df_sorted = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()

    # Safety assertions: strictly non-overlapping forward time order
    assert train_df["dteday"].max() <= val_df["dteday"].min()
    assert val_df["dteday"].max() <= test_df["dteday"].min()

    return train_df, val_df, test_df


def load_and_split_data(
    path: Path = DATA_PATH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
):
    """
    Convenience loader returning engineered (X_train, y_train, X_val, y_val,
    X_test, y_test) plus raw split DataFrames for inspection & plotting.
    """
    raw_df = pd.read_csv(path)
    fe_df = engineer_features(raw_df)
    train_df, val_df, test_df = chronological_split(fe_df, train_ratio, val_ratio)

    # Verify zero leakage columns in feature list
    forbidden = set(LEAKAGE_COLS + ID_DATE_COLS + MULTICOLLINEAR_DROP + [TARGET_COL])
    assert forbidden.isdisjoint(FEATURE_COLUMNS), f"Forbidden cols leaked: {forbidden & set(FEATURE_COLUMNS)}"

    X_train, y_train = train_df[FEATURE_COLUMNS].copy(), train_df[TARGET_COL].copy()
    X_val, y_val = val_df[FEATURE_COLUMNS].copy(), val_df[TARGET_COL].copy()
    X_test, y_test = test_df[FEATURE_COLUMNS].copy(), test_df[TARGET_COL].copy()

    return X_train, y_train, X_val, y_val, X_test, y_test, (train_df, val_df, test_df)


def build_preprocessor(scale_numeric: bool = True, drop_first: bool = True) -> ColumnTransformer:
    """
    Build a leak-free scikit-learn ColumnTransformer.

    Parameters
    ----------
    scale_numeric : bool
        True for Linear Regression & ANN (gradient/coefficient scale sensitivity).
        False for Decision Tree (scale-invariant splits).
    drop_first : bool
        True to avoid the dummy variable trap (collinearity) for Linear Regression.
        False can be nice for tree feature importance / ANN clarity.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(steps=num_steps)

    # Binary 0/1 flags are already numeric & clean; pass through (scale if desired for ANN/LR)
    bin_pipeline = Pipeline(
        steps=[("scaler", StandardScaler())] if scale_numeric else [("passthrough", "passthrough")]
    )

    cat_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERIC_FEATURES),
            ("bin", bin_pipeline, BINARY_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return clean human-readable output feature names after fitting."""
    names = list(preprocessor.get_feature_names_out())
    return [n.replace("num__", "").replace("bin__", "").replace("cat__", "") for n in names]


def main() -> None:
    """Run Stage 3 diagnostics and verify the chronological split & pipelines."""
    X_train, y_train, X_val, y_val, X_test, y_test, (train_df, val_df, test_df) = load_and_split_data()

    print("=" * 70)
    print("STAGE 3: CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT")
    print("=" * 70)
    for name, df_part, y_part in [
        ("Train", train_df, y_train),
        ("Validation", val_df, y_val),
        ("Test", test_df, y_test),
    ]:
        start_dt = f"{df_part['dteday'].min().date()} {int(df_part.iloc[0]['hr']):02d}:00"
        end_dt = f"{df_part['dteday'].max().date()} {int(df_part.iloc[-1]['hr']):02d}:00"
        seasons = sorted(df_part["season"].unique().tolist())
        years = sorted(df_part["year"].unique().tolist())
        n_hum_na = df_part["hum"].isna().sum()
        print(
            f"  {name:10s}: {len(df_part):6,} rows ({len(df_part)/len(pd.concat([train_df,val_df,test_df]))*100:5.1f}%) | "
            f"{start_dt} -> {end_dt} | mean cnt={y_part.mean():6.1f} | years={years} | seasons={seasons} | hum NaN={n_hum_na}"
        )

    print("\n" + "=" * 70)
    print("ENGINEERED FEATURES CHECK")
    print("=" * 70)
    print(f"Total raw-input features in X: {len(FEATURE_COLUMNS)}")
    print(f"  Numeric     ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    print(f"  Binary      ({len(BINARY_FEATURES)}): {BINARY_FEATURES}")
    print(f"  Categorical ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
    print(f"Dropped leakage cols: {LEAKAGE_COLS}")
    print(f"Dropped ID/date cols: {ID_DATE_COLS}")
    print(f"Dropped multicollinear: {MULTICOLLINEAR_DROP}")

    print("\nSample engineered rows (from Train):")
    sample_cols = ["hour", "day", "month", "year", "weekday", "workingday", "is_weekend", "is_rush_hour", "time_period", "weathersit", "temp", "hum"]
    print(X_train[sample_cols].head(10).to_string(index=False))

    # Fit & verify both preprocessors on TRAIN ONLY
    prep_lr = build_preprocessor(scale_numeric=True, drop_first=True)
    Xt_lr = prep_lr.fit_transform(X_train)
    Xv_lr = prep_lr.transform(X_val)
    feat_names_lr = get_feature_names(prep_lr)

    prep_tree = build_preprocessor(scale_numeric=False, drop_first=False)
    Xt_tree = prep_tree.fit_transform(X_train)
    Xv_tree = prep_tree.transform(X_val)

    print("\n" + "=" * 70)
    print("PIPELINE TRANSFORMATION VERIFICATION (FIT ON TRAIN ONLY)")
    print("=" * 70)
    print(f"Linear/ANN matrix (drop_first=True, scaled=True) : Train={Xt_lr.shape}, Val={Xv_lr.shape}, NaNs={np.isnan(Xt_lr).sum()}")
    print(f"Tree matrix       (drop_first=False, scaled=False): Train={Xt_tree.shape}, Val={Xv_tree.shape}, NaNs={np.isnan(Xt_tree).sum()}")
    train_hum_median = prep_lr.named_transformers_["num"].named_steps["imputer"].statistics_[1]
    print(f"Imputed humidity median learned ONLY from Train   : {train_hum_median:.4f} ({train_hum_median*100:.1f}%)")
    print(f"First 12 encoded feature names (LR/ANN): {feat_names_lr[:12]}")
    print(f"Last  12 encoded feature names (LR/ANN): {feat_names_lr[-12:]}")

    # Check if any category in val/test is unseen in train
    print("\nUnseen category check (Val & Test vs Train):")
    for col in CATEGORICAL_FEATURES:
        tr_vals = set(X_train[col].unique())
        unseen_val = set(X_val[col].unique()) - tr_vals
        unseen_test = set(X_test[col].unique()) - tr_vals
        if unseen_val or unseen_test:
            print(f"  {col}: unseen in val={sorted(unseen_val)}, unseen in test={sorted(unseen_test)}")
    print("Check complete.")


if __name__ == "__main__":
    main()
