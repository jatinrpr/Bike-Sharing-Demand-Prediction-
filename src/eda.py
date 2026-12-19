"""
Stage 2: Exploratory Data Analysis (EDA) & Visualizations
UCI Bike Sharing Dataset (hour.csv)

Generates clear, presentation-ready charts saved to visualizations/ and prints
exact summary statistics for each visualization so every business insight is
backed by real numbers.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving PNGs cleanly
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
VIZ_DIR = PROJECT_ROOT / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# Clean visual styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

# Mappings verified in Stage 1
# Note: Readme.txt labels 1=springer, 2=summer, 3=fall, 4=winter,
# but actual months show 1=[12,1,2,3] (Winter), 2=[3,4,5,6] (Spring),
# 3=[6,7,8,9] (Summer), 4=[9,10,11,12] (Fall).
SEASON_MAP = {1: "Winter\n(Dec-Mar)", 2: "Spring\n(Mar-Jun)", 3: "Summer\n(Jun-Sep)", 4: "Fall\n(Sep-Dec)"}
WEEKDAY_MAP = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}
WEEKDAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEATHER_MAP = {
    1: "1: Clear /\nPartly Cloudy",
    2: "2: Mist /\nCloudy",
    3: "3: Light Rain /\nSnow",
    4: "4: Heavy Rain /\nSnow + Fog (n=3)",
}
WORKINGDAY_MAP = {0: "Non-Working Day\n(Weekend/Holiday)", 1: "Working Day"}


def load_prepared_data() -> pd.DataFrame:
    """Load hour.csv and add human-readable labels for plotting ONLY (no modeling changes)."""
    df = pd.read_csv(DATA_PATH)
    df["dteday"] = pd.to_datetime(df["dteday"])
    df["season_label"] = df["season"].map(SEASON_MAP)
    df["weekday_label"] = df["weekday"].map(WEEKDAY_MAP)
    df["weather_label"] = df["weathersit"].map(WEATHER_MAP)
    df["workingday_label"] = df["workingday"].map(WORKINGDAY_MAP)
    df["temp_c"] = df["temp"] * 41.0
    df["hum_pct"] = df["hum"] * 100.0
    df["year_label"] = df["yr"].map({0: "2011", 1: "2012"})
    return df


def plot_target_distribution(df: pd.DataFrame) -> None:
    """Plot histogram of cnt and log1p(cnt) to illustrate right-skewness."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["cnt"], bins=40, kde=True, color="#2563EB", ax=axes[0])
    axes[0].axvline(df["cnt"].mean(), color="#DC2626", linestyle="--", label=f"Mean = {df['cnt'].mean():.1f}")
    axes[0].axvline(df["cnt"].median(), color="#16A34A", linestyle="-.", label=f"Median = {df['cnt'].median():.1f}")
    axes[0].set_title("Hourly Bike Demand Distribution (cnt)")
    axes[0].set_xlabel("Total Rentals per Hour (cnt)")
    axes[0].set_ylabel("Frequency (Hours)")
    axes[0].legend()

    sns.histplot(np.log1p(df["cnt"]), bins=40, kde=True, color="#0D9488", ax=axes[1])
    axes[1].set_title("Log-Transformed Demand: log(1 + cnt)")
    axes[1].set_xlabel("log(1 + cnt)")
    axes[1].set_ylabel("Frequency (Hours)")

    fig.suptitle("Target Variable Skewness & Effect of Log Transformation", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "00_target_distribution.png")
    plt.close(fig)


def plot_demand_by_hour(df: pd.DataFrame) -> None:
    """Plot average hourly bike demand with IQR shaded band and highlight peak/low hours."""
    hourly = df.groupby("hr")["cnt"].agg(["mean", "median", "std", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    hourly.columns = ["mean", "median", "std", "q25", "q75"]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(hourly.index, hourly["mean"], marker="o", linewidth=2.5, color="#2563EB", label="Mean Demand")
    ax.plot(hourly.index, hourly["median"], marker="s", linewidth=1.8, linestyle="--", color="#0D9488", label="Median Demand")
    ax.fill_between(hourly.index, hourly["q25"], hourly["q75"], alpha=0.18, color="#2563EB", label="IQR (25th–75th pct)")

    # Highlight morning & evening peaks
    ax.axvspan(7, 9, color="#F59E0B", alpha=0.14, label="Morning Commute (7–9)")
    ax.axvspan(17, 19, color="#EF4444", alpha=0.14, label="Evening Commute (17–19)")
    ax.axvspan(0, 5, color="#64748B", alpha=0.12, label="Overnight Low (0–5)")

    ax.set_xticks(range(0, 24))
    ax.set_title("Average Hourly Bike Demand (All Days)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day (0 = Midnight, 23 = 11 PM)")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(VIZ_DIR / "01_demand_by_hour.png")
    plt.close(fig)

    print("\n--- 1. DEMAND BY HOUR ---")
    top5 = hourly["mean"].sort_values(ascending=False).head(5)
    bot5 = hourly["mean"].sort_values(ascending=True).head(5)
    print("Top 5 peak hours (mean cnt):")
    for hr, val in top5.items():
        print(f"  hr={hr:2d}: mean={val:6.2f} (median={hourly.loc[hr, 'median']:.1f}, q75={hourly.loc[hr, 'q75']:.1f})")
    print("Bottom 5 lowest hours (mean cnt):")
    for hr, val in bot5.items():
        print(f"  hr={hr:2d}: mean={val:6.2f} (median={hourly.loc[hr, 'median']:.1f})")


def plot_demand_by_weekday(df: pd.DataFrame) -> None:
    """Plot average hourly bike demand and distribution across weekdays."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    stats = df.groupby("weekday_label")["cnt"].agg(["mean", "median"]).reindex(WEEKDAY_ORDER)
    sns.barplot(x=stats.index, y=stats["mean"], palette="Blues_d", hue=stats.index, legend=False, ax=axes[0])
    for i, val in enumerate(stats["mean"]):
        axes[0].text(i, val + 3, f"{val:.1f}", ha="center", fontsize=9)
    axes[0].set_title("Mean Hourly Demand by Weekday")
    axes[0].set_xlabel("Day of Week")
    axes[0].set_ylabel("Mean Rentals per Hour (cnt)")
    axes[0].set_ylim(0, stats["mean"].max() * 1.15)

    sns.boxplot(x="weekday_label", y="cnt", data=df, order=WEEKDAY_ORDER, color="#93C5FD", ax=axes[1])
    axes[1].set_title("Distribution of Hourly Demand by Weekday")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Rentals per Hour (cnt)")

    fig.suptitle("Bike Sharing Demand by Day of Week", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "02_demand_by_weekday.png")
    plt.close(fig)

    print("\n--- 2. DEMAND BY WEEKDAY ---")
    print(stats.round(2).to_string())


def plot_demand_by_season(df: pd.DataFrame) -> None:
    """Plot hourly demand by season (using corrected D.C. astronomical labels) and by year."""
    season_order = [SEASON_MAP[i] for i in [1, 2, 3, 4]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        x="season_label", y="cnt", hue="year_label",
        data=df, order=season_order, palette=["#60A5FA", "#1D4ED8"],
        errorbar=None, ax=axes[0]
    )
    axes[0].set_title("Mean Hourly Demand by Season & Year")
    axes[0].set_xlabel("Season (Verified From Months)")
    axes[0].set_ylabel("Mean Rentals per Hour (cnt)")
    axes[0].legend(title="Year")

    sns.boxplot(x="season_label", y="cnt", data=df, order=season_order, color="#A7F3D0", ax=axes[1])
    axes[1].set_title("Hourly Demand Spread by Season")
    axes[1].set_xlabel("Season (Verified From Months)")
    axes[1].set_ylabel("Rentals per Hour (cnt)")

    fig.suptitle("Seasonal Demand & Year-over-Year Growth (2011 vs 2012)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "03_demand_by_season.png")
    plt.close(fig)

    print("\n--- 3. DEMAND BY SEASON (CORRECTED LABELS) ---")
    s_stats = df.groupby("season")["cnt"].agg(["count", "mean", "median"])
    s_stats["label"] = [SEASON_MAP[i].replace("\n", " ") for i in s_stats.index]
    print(s_stats[["label", "count", "mean", "median"]].round(2).to_string())
    yr_stats = df.groupby("yr")["cnt"].agg(["count", "mean", "median"])
    print("Year-over-year growth (0=2011, 1=2012):")
    print(yr_stats.round(2).to_string())
    growth_pct = (yr_stats.loc[1, "mean"] - yr_stats.loc[0, "mean"]) / yr_stats.loc[0, "mean"] * 100
    print(f"Mean hourly demand increase 2011 -> 2012: +{growth_pct:.1f}%")


def plot_demand_by_weather(df: pd.DataFrame) -> None:
    """Plot bike demand across the four weather situation categories."""
    weather_order = [WEATHER_MAP[i] for i in [1, 2, 3, 4]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    w_stats = df.groupby("weathersit")["cnt"].agg(["count", "mean", "median"])
    bar_colors = ["#10B981", "#F59E0B", "#EF4444", "#7C3AED"]
    bars = axes[0].bar(range(4), w_stats["mean"], color=bar_colors)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(weather_order, fontsize=9)
    for bar, val, cnt in zip(bars, w_stats["mean"], w_stats["count"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 4, f"{val:.1f}\n(n={cnt:,})", ha="center", fontsize=8.5)
    axes[0].set_title("Mean Hourly Demand by Weather Situation")
    axes[0].set_ylabel("Mean Rentals per Hour (cnt)")
    axes[0].set_ylim(0, w_stats["mean"].max() * 1.22)

    sns.boxplot(x="weather_label", y="cnt", data=df, order=weather_order, palette=bar_colors, hue="weather_label", legend=False, ax=axes[1])
    axes[1].set_title("Distribution of Hourly Demand by Weather")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Rentals per Hour (cnt)")
    axes[1].tick_params(axis="x", labelsize=8.5)

    fig.suptitle("Impact of Weather Conditions on Bike Demand", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "04_demand_by_weather.png")
    plt.close(fig)

    print("\n--- 4. DEMAND BY WEATHER SITUATION ---")
    print(w_stats.round(2).to_string())


def plot_temperature_vs_demand(df: pd.DataFrame) -> None:
    """Plot scatter + binned mean curve of temperature (Celsius) vs bike demand."""
    df_tmp = df.copy()
    bins = np.arange(0, 44, 4)
    df_tmp["temp_bin"] = pd.cut(df_tmp["temp_c"], bins=bins, right=False)
    binned = df_tmp.groupby("temp_bin", observed=False)["cnt"].agg(["count", "mean"]).reset_index()
    binned["mid"] = binned["temp_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.scatterplot(x="temp_c", y="cnt", data=df, alpha=0.14, s=16, color="#3B82F6", edgecolor=None, ax=ax, label="Individual Hours")
    ax.plot(binned["mid"], binned["mean"], color="#DC2626", marker="o", linewidth=2.5, markersize=7, label="Mean Demand (4°C bins)")

    ax.set_title("Temperature (°C) vs Hourly Bike Demand", fontsize=13, fontweight="bold")
    ax.set_xlabel("Temperature (°C)  [denormalized: temp × 41]")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.legend()
    fig.savefig(VIZ_DIR / "05_temp_vs_demand.png")
    plt.close(fig)

    print("\n--- 5. TEMPERATURE VS DEMAND ---")
    print(f"Pearson correlation (temp, cnt): {df['temp'].corr(df['cnt']):.4f}")
    print(binned[["temp_bin", "count", "mean"]].dropna().to_string(index=False))


def plot_humidity_vs_demand(df: pd.DataFrame) -> None:
    """Plot scatter + binned mean curve of humidity (%) vs bike demand, highlighting hum=0 anomaly."""
    df_tmp = df.copy()
    bins = np.arange(0, 110, 10)
    df_tmp["hum_bin"] = pd.cut(df_tmp["hum_pct"], bins=bins, right=True, include_lowest=True)
    binned = df_tmp.groupby("hum_bin", observed=False)["cnt"].agg(["count", "mean"]).reset_index()
    binned["mid"] = binned["hum_bin"].apply(lambda x: x.mid if pd.notna(x) else np.nan)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.scatterplot(x="hum_pct", y="cnt", data=df[df["hum"] > 0], alpha=0.14, s=16, color="#0D9488", edgecolor=None, ax=ax, label="Normal Hours (hum > 0%)")
    sns.scatterplot(x="hum_pct", y="cnt", data=df[df["hum"] == 0], color="#EF4444", s=50, zorder=5, ax=ax, label="hum = 0% Anomaly (2011-03-10, n=22)")
    ax.plot(binned["mid"], binned["mean"], color="#1E293B", marker="o", linewidth=2.5, markersize=7, label="Mean Demand (10% bins)")

    ax.set_title("Humidity (%) vs Hourly Bike Demand", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Humidity (%)  [denormalized: hum × 100]")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.legend()
    fig.savefig(VIZ_DIR / "06_humidity_vs_demand.png")
    plt.close(fig)

    print("\n--- 6. HUMIDITY VS DEMAND ---")
    print(f"Pearson correlation (hum, cnt): {df['hum'].corr(df['cnt']):.4f}")
    print(f"Pearson correlation excluding hum==0: {df.loc[df['hum'] > 0, 'hum'].corr(df.loc[df['hum'] > 0, 'cnt']):.4f}")
    print(binned[["hum_bin", "count", "mean"]].dropna().to_string(index=False))


def plot_workingday_vs_nonworkingday(df: pd.DataFrame) -> None:
    """Compare hourly demand pattern on working days vs non-working days (weekends/holidays)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [2, 1]})

    hourly_wd = df.groupby(["workingday", "hr"])["cnt"].mean().reset_index()
    for wd, color, label in [(1, "#2563EB", "Working Day"), (0, "#F97316", "Non-Working Day (Weekend/Holiday)")]:
        sub = hourly_wd[hourly_wd["workingday"] == wd]
        axes[0].plot(sub["hr"], sub["cnt"], marker="o", linewidth=2.4, color=color, label=label)
    axes[0].set_xticks(range(0, 24))
    axes[0].set_title("Hourly Demand Pattern: Working vs Non-Working Days")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Mean Rentals per Hour (cnt)")
    axes[0].legend()

    # Show overall average comparison (casual vs registered breakdown purely for EDA insight!)
    comp = df.groupby("workingday")[["casual", "registered", "cnt"]].mean()
    x_labels = ["Non-Working Day", "Working Day"]
    axes[1].bar(x_labels, comp["registered"], color="#2563EB", label="Registered (EDA only)")
    axes[1].bar(x_labels, comp["casual"], bottom=comp["registered"], color="#F59E0B", label="Casual (EDA only)")
    for i, total in enumerate(comp["cnt"]):
        axes[1].text(i, total + 4, f"Total: {total:.1f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_title("Avg Demand & Rider Mix (EDA Only)")
    axes[1].set_ylabel("Mean Rentals per Hour")
    axes[1].set_ylim(0, comp["cnt"].max() * 1.2)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Working Days vs Non-Working Days: Two Completely Different Behaviors", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(VIZ_DIR / "07_workingday_vs_nonworkingday.png")
    plt.close(fig)

    print("\n--- 7. WORKING DAY VS NON-WORKING DAY ---")
    print(comp.round(2).to_string())
    for wd, name in [(1, "Working Day"), (0, "Non-Working Day")]:
        sub = hourly_wd[hourly_wd["workingday"] == wd].sort_values("cnt", ascending=False).head(3)
        peaks = ", ".join([f"hr {int(r.hr)} ({r.cnt:.1f})" for r in sub.itertuples()])
        print(f"  {name} top 3 peak hours: {peaks}")


def plot_hour_weekday_heatmap(df: pd.DataFrame) -> None:
    """Create a 2D heatmap of average demand by (weekday, hour) to pinpoint peaks & lows."""
    pivot = df.pivot_table(index="weekday_label", columns="hr", values="cnt", aggfunc="mean").reindex(WEEKDAY_ORDER)

    fig, ax = plt.subplots(figsize=(14, 4.8))
    sns.heatmap(pivot, cmap="YlOrRd", linewidths=0.3, annot=False, cbar_kws={"label": "Mean Hourly Rentals (cnt)"}, ax=ax)
    ax.set_title("Peak & Low Demand Heatmap: Weekday × Hour of Day", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Day of Week")
    fig.savefig(VIZ_DIR / "08_hour_weekday_heatmap.png")
    plt.close(fig)

    print("\n--- 8. HEATMAP PEAK / LOW CELLS (WEEKDAY x HOUR) ---")
    stacked = pivot.stack()
    print("Top 5 highest demand slots:")
    for (day, hr), val in stacked.sort_values(ascending=False).head(5).items():
        print(f"  {day} {hr:02d}:00 -> {val:.1f} rentals/hr")
    print("Bottom 5 lowest demand slots:")
    for (day, hr), val in stacked.sort_values(ascending=True).head(5).items():
        print(f"  {day} {hr:02d}:00 -> {val:.1f} rentals/hr")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap of numerical weather features, basic time signals, and target."""
    cols = ["temp", "atemp", "hum", "windspeed", "yr", "hr", "workingday", "weathersit", "cnt"]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix (Excluding Leakage Columns)", fontsize=13, fontweight="bold")
    fig.savefig(VIZ_DIR / "09_correlation_heatmap.png")
    plt.close(fig)

    print("\n--- 9. CORRELATIONS WITH TARGET (cnt) ---")
    print(corr["cnt"].drop("cnt").sort_values(ascending=False).round(4).to_string())


def main() -> None:
    df = load_prepared_data()
    plot_target_distribution(df)
    plot_demand_by_hour(df)
    plot_demand_by_weekday(df)
    plot_demand_by_season(df)
    plot_demand_by_weather(df)
    plot_temperature_vs_demand(df)
    plot_humidity_vs_demand(df)
    plot_workingday_vs_nonworkingday(df)
    plot_hour_weekday_heatmap(df)
    plot_correlation_heatmap(df)

    print(f"\nAll 10 EDA charts saved to: {VIZ_DIR}")


if __name__ == "__main__":
    main()
