"""
Stage 1: Data Understanding and Quality Checks
UCI Bike Sharing Dataset (hour.csv and day.csv)

Purpose:
    Load the dataset, inspect structure and data types, check for missing values,
    duplicates, missing timestamps, outliers, unusual values, consistency rules,
    and identify data leakage columns before any modeling begins.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Project paths (relative to this script so it works from anywhere)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HOUR_PATH = DATA_DIR / "hour.csv"
DAY_PATH = DATA_DIR / "day.csv"


def load_data(path: Path) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame and parse dteday as datetime."""
    df = pd.read_csv(path)
    if "dteday" in df.columns:
        df["dteday"] = pd.to_datetime(df["dteday"])
    return df


def inspect_structure(df: pd.DataFrame, name: str) -> None:
    """Print shape, columns, data types, and sample rows."""
    print(f"\n{'=' * 70}")
    print(f"DATASET STRUCTURE: {name}")
    print(f"{'=' * 70}")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"Date range: {df['dteday'].min().date()} to {df['dteday'].max().date()}")
    print(f"Unique calendar days: {df['dteday'].nunique()}")
    print("\nColumns & Data Types:")
    print(df.dtypes.to_string())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


def check_missing_and_duplicates(df: pd.DataFrame, name: str) -> None:
    """Check for null values, duplicate full rows, and duplicate keys."""
    print(f"\n{'=' * 70}")
    print(f"MISSING VALUES & DUPLICATES: {name}")
    print(f"{'=' * 70}")

    missing = df.isna().sum()
    print(f"Total missing cells: {missing.sum()}")
    if missing.sum() > 0:
        print(missing[missing > 0])

    print(f"Exact duplicate rows: {df.duplicated().sum()}")
    print(f"Duplicate 'instant' IDs: {df['instant'].duplicated().sum()}")

    if "hr" in df.columns:
        dup_dt_hr = df.duplicated(subset=["dteday", "hr"]).sum()
        print(f"Duplicate (dteday, hr) timestamps: {dup_dt_hr}")
    else:
        dup_dt = df.duplicated(subset=["dteday"]).sum()
        print(f"Duplicate dteday records: {dup_dt}")


def check_time_continuity(df_hour: pd.DataFrame, df_day: pd.DataFrame) -> None:
    """
    Check for missing hours/days in the time series.
    Important for chronological splits and time-series reasoning.
    """
    print(f"\n{'=' * 70}")
    print("TIME CONTINUITY CHECK")
    print(f"{'=' * 70}")

    expected_days = pd.date_range(
        df_day["dteday"].min(), df_day["dteday"].max(), freq="D"
    )
    missing_days = expected_days.difference(df_day["dteday"])
    print(f"Expected calendar days: {len(expected_days)} | Actual in day.csv: {len(df_day)} | Missing: {len(missing_days)}")

    # Build hourly timestamps
    actual_hours = pd.DatetimeIndex(
        df_hour["dteday"] + pd.to_timedelta(df_hour["hr"], unit="h")
    )
    expected_hours = pd.date_range(actual_hours.min(), actual_hours.max(), freq="h")
    missing_hours = expected_hours.difference(actual_hours)
    print(f"Expected hourly slots: {len(expected_hours):,} | Actual in hour.csv: {len(df_hour):,} | Missing: {len(missing_hours)}")

    if len(missing_hours) > 0:
        missing_by_date = missing_hours.normalize().value_counts().sort_index()
        print(f"Number of days with missing hours: {len(missing_by_date)}")
        print("\nTop 10 days with the most missing hours:")
        print(missing_by_date.sort_values(ascending=False).head(10).to_string())


def check_feature_types_and_uniques(df: pd.DataFrame, name: str) -> None:
    """Summarize unique values and classify features into logical types."""
    print(f"\n{'=' * 70}")
    print(f"FEATURE CARDINALITY & SUMMARY: {name}")
    print(f"{'=' * 70}")

    for col in df.columns:
        n_unique = df[col].nunique()
        sample_vals = sorted(df[col].unique())[:6] if n_unique <= 12 else f"range [{df[col].min()} .. {df[col].max()}]"
        print(f"  {col:12s} | dtype={str(df[col].dtype):14s} | nunique={n_unique:5d} | values={sample_vals}")

    # Numerical summary statistics
    num_cols = [c for c in ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"] if c in df.columns]
    print("\nNumerical & Target Summary Statistics:")
    print(df[num_cols].describe().round(4).to_string())


def check_consistency_and_anomalies(df: pd.DataFrame, name: str) -> None:
    """Verify domain rules, data leakage identity, and unusual values."""
    print(f"\n{'=' * 70}")
    print(f"CONSISTENCY, ANOMALIES & LEAKAGE CHECK: {name}")
    print(f"{'=' * 70}")

    # 1. Data leakage identity: cnt == casual + registered
    leakage_mismatch = (df["casual"] + df["registered"] != df["cnt"]).sum()
    print(f"Rows where casual + registered != cnt: {leakage_mismatch}")

    # 2. Negative values check
    for col in ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            print(f"WARNING: {col} has {neg_count} negative values!")
    print("Negative values check completed (none printed = 0 negative values).")

    # 3. Unusual zero values in weather features
    print(f"hum == 0 count: {(df['hum'] == 0).sum()}")
    if (df["hum"] == 0).sum() > 0:
        print("  Dates with hum == 0:", sorted(df.loc[df["hum"] == 0, "dteday"].dt.strftime("%Y-%m-%d").unique()))
    print(f"windspeed == 0 count: {(df['windspeed'] == 0).sum()} ({(df['windspeed'] == 0).mean() * 100:.2f}%)")
    print(f"atemp == 1.0 count: {(df['atemp'] == 1.0).sum()} | temp == 1.0 count: {(df['temp'] == 1.0).sum()}")
    print(f"cnt == 0 count: {(df['cnt'] == 0).sum()}")

    # 4. weathersit category distribution
    print("\nweathersit distribution:")
    ws_counts = df["weathersit"].value_counts().sort_index()
    for code, count in ws_counts.items():
        print(f"  weathersit={code}: {count:,} rows ({count / len(df) * 100:.2f}%)")
    if (df["weathersit"] == 4).sum() > 0:
        print("  Rows with weathersit=4 (Heavy Rain/Ice/Snow+Fog):")
        cols = ["dteday", "hr", "temp", "hum", "windspeed", "cnt"] if "hr" in df.columns else ["dteday", "temp", "hum", "windspeed", "cnt"]
        print(df.loc[df["weathersit"] == 4, cols].to_string(index=False))

    # 5. workingday logic consistency: workingday == 1 iff weekday not in (0, 6) and holiday == 0
    expected_workingday = ((~df["weekday"].isin([0, 6])) & (df["holiday"] == 0)).astype(int)
    wd_mismatch = (df["workingday"] != expected_workingday).sum()
    print(f"\nRows where workingday violates (not weekend & not holiday): {wd_mismatch}")

    # 6. Exact correlation between temp and atemp (multicollinearity preview)
    corr_temp_atemp = df["temp"].corr(df["atemp"])
    print(f"Pearson correlation between temp and atemp: {corr_temp_atemp:.4f}")

    # 7. Exact season vs month mapping check
    print("\nSeason vs Month mapping:")
    print(df.groupby("season")["mnth"].unique().to_string())

    # 8. Record-level anomaly check: Hurricane Sandy (2012-10-29 & 2012-10-30)
    sandy = df[df["dteday"].isin(pd.to_datetime(["2012-10-29", "2012-10-30"]))]
    print(f"\nHurricane Sandy rows (2012-10-29 to 2012-10-30): {len(sandy)} rows")
    if len(sandy) > 0:
        cols = ["dteday", "hr", "weathersit", "windspeed", "cnt"] if "hr" in df.columns else ["dteday", "weathersit", "windspeed", "cnt"]
        print(sandy[cols].head(5).to_string(index=False))


def check_outliers_iqr(df: pd.DataFrame, name: str) -> None:
    """Detect outliers using the IQR rule (Q1 - 1.5*IQR, Q3 + 1.5*IQR)."""
    print(f"\n{'=' * 70}")
    print(f"OUTLIER CHECK (IQR METHOD): {name}")
    print(f"{'=' * 70}")

    cols = ["temp", "atemp", "hum", "windspeed", "cnt"]
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_low = (df[col] < lower).sum()
        n_high = (df[col] > upper).sum()
        total = n_low + n_high
        print(
            f"  {col:10s} | Q1={q1:7.3f} Q3={q3:7.3f} IQR={iqr:6.3f} | "
            f"Bounds=[{lower:7.3f}, {upper:7.3f}] | "
            f"Outliers: {total:5d} ({total / len(df) * 100:5.2f}%) [low={n_low}, high={n_high}]"
        )

    # Check skewness of target cnt
    print(f"\nTarget 'cnt' skewness: {df['cnt'].skew():.3f}")
    print(f"Target 'cnt' mean={df['cnt'].mean():.2f}, median={df['cnt'].median():.2f}, std={df['cnt'].std():.2f}")


def cross_check_hour_vs_day(df_hour: pd.DataFrame, df_day: pd.DataFrame) -> None:
    """Verify whether summing hour.csv matches day.csv counts."""
    print(f"\n{'=' * 70}")
    print("CROSS-CHECK: hour.csv vs day.csv")
    print(f"{'=' * 70}")

    hourly_sum = df_hour.groupby("dteday")["cnt"].sum().reset_index(name="cnt_hour_sum")
    merged = df_day[["dteday", "cnt"]].merge(hourly_sum, on="dteday", how="outer")
    mismatches = (merged["cnt"] != merged["cnt_hour_sum"]).sum()
    print(f"Days where sum(hour.cnt) != day.cnt: {mismatches}")


def main() -> None:
    df_hour = load_data(HOUR_PATH)
    df_day = load_data(DAY_PATH)

    inspect_structure(df_hour, "hour.csv (Primary)")
    inspect_structure(df_day, "day.csv (Optional Reference)")

    check_missing_and_duplicates(df_hour, "hour.csv")
    check_missing_and_duplicates(df_day, "day.csv")

    check_time_continuity(df_hour, df_day)
    check_feature_types_and_uniques(df_hour, "hour.csv")
    check_consistency_and_anomalies(df_hour, "hour.csv")
    check_outliers_iqr(df_hour, "hour.csv")
    cross_check_hour_vs_day(df_hour, df_day)

    print("\nStage 1 data understanding & quality checks complete.")


if __name__ == "__main__":
    main()
