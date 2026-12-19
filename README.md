# Bike Sharing Demand Prediction — End-to-End ML Project

Predicting **hourly citywide bike rental demand (`cnt`)** for Capital Bikeshare (Washington D.C., 2011–2012) using historical weather and calendar data from the **UCI Bike Sharing Dataset** (`hour.csv`).

Built as a modular, interview- and resume-ready end-to-end Machine Learning project covering data quality auditing, exploratory analysis, leak-free feature engineering, chronological splitting, hyperparameter tuning, 4-model benchmarking (**Linear Regression, Decision Tree, Random Forest, and TensorFlow/Keras ANN**), explainability, interactive inference, and business recommendations.

---

## 1. Project Structure

```text
Bike-Sharing-Demand-Prediction/
├── data/
│   ├── hour.csv                        # Primary dataset (17,379 rows × 17 cols)
│   ├── day.csv                         # Reference daily aggregates (731 rows × 16 cols)
│   └── Readme.txt                      # Original UCI documentation
├── notebooks/
│   └── bike_sharing_end_to_end.ipynb   # Walk-through portfolio notebook
├── src/
│   ├── data_understanding.py           # Stage 1: Structure, leakage & anomaly checks
│   ├── eda.py                          # Stage 2: 10 EDA charts + statistical summaries
│   ├── features.py                     # Stage 3: Feature engineering, chronological split & pipelines
│   ├── train_evaluate.py               # Stage 4–5: Train/tune/compare LR, DT, and Keras ANN
│   ├── explainability.py               # Stage 6: Coefficients, MDI importance & ANN permutation/PDP
│   ├── train_random_forest.py          # Extension: Tuned 400-tree Random Forest + 4-model comparison
│   ├── train_ann_gpu.py                # Full GPU training script for WSL2 / Google Colab
│   └── predict.py                      # Interactive & demo CLI predictions across all 4 models
├── models/
│   ├── linear_regression.joblib        # Saved baseline Linear Regression pipeline
│   ├── decision_tree.joblib            # Saved tuned Decision Tree pipeline
│   ├── ann_model.keras                 # Saved best TensorFlow/Keras ANN
│   ├── ann_preprocessor.joblib         # Saved ANN scaler/encoder pipeline (train-only fit)
│   ├── model_comparison.csv            # 3-model metrics (MAE, RMSE, RMSLE)
│   ├── model_comparison_with_rf.csv    # 4-model metrics incl. Random Forest
│   ├── rf_feature_importance.csv       # Random Forest aggregated importances
│   ├── rf_summary.json                 # Random Forest tuning & evaluation metadata
│   ├── ann_tuning_results.csv          # ANN architecture search log
│   ├── lr_coefficients.csv             # Linear Regression coefficients
│   ├── dt_feature_importance.csv       # Decision Tree aggregated importances
│   ├── ann_permutation_importance.csv  # ANN Validation permutation importance
│   └── training_summary.json           # Core 3-model metadata
├── visualizations/                     # 22 publication-ready PNG charts (00..21)
├── requirements.txt
└── README.md
```

*(Note: `models/random_forest.joblib` is ~171 MB and exceeds GitHub's 100 MB file limit, so it is excluded via `.gitignore`. Regenerate it locally anytime by running `python src/train_random_forest.py`.)*

---

## 2. Setup & How to Run

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / WSL2 / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the end-to-end pipeline
python src/data_understanding.py
python src/eda.py
python src/features.py
python src/train_evaluate.py
python src/explainability.py
python src/train_random_forest.py

# 4. Run interactive or demo predictions across all 4 models
python src/predict.py --demo
python src/predict.py
```

*(For full GPU training of the Keras ANN in WSL2/Ubuntu or Google Colab T4, run `python src/train_ann_gpu.py --require-gpu --epochs 300 --patience 25 --refit-production`.)*

---

## 3. Data Understanding & Quality Audit Highlights

- **Size:** `17,379` hourly records across `731` days (2011-01-01 to 2012-12-31; 2012 was a leap year). Cross-check confirms `sum(hour.cnt) == day.cnt` on all `731` days.
- **Explicit missing/duplicates:** `0` nulls, `0` duplicate rows, `0` duplicate `(dteday, hr)` timestamps.
- **Target leakage prevented:** `casual + registered == cnt` for **100% of rows**. Both columns are dropped before modeling.
- **Hidden missing timestamps:** Out of `17,544` expected hourly slots (`731 × 24`), **`165` hours are missing across `76` days** (worst: `2012-10-29` missing `23` hrs and `2012-10-30` missing `13` hrs during **Hurricane Sandy**). Also `min(cnt) = 1`, meaning zero-rental hours are omitted.
- **Sensor & category anomalies:**
  - `hum == 0`: `22` rows — all on `2011-03-10` (sensor glitch). Treated as `NaN` and imputed inside the pipeline with the **training-set median (`0.6200`)**.
  - `windspeed == 0`: `2,180` rows (`12.54%`) — likely sensor cutoff/rounding.
  - `weathersit == 4`: only `3` rows (`0.02%`) — collapsed into `weathersit == 3` for stability.
- **Data dictionary mismatch caught:** `Readme.txt` labels `season=1` as `"springer"`, whereas month cross-checks show `1=[12,1,2,3]` (**Winter**), `2=[3,4,5,6]` (Spring), `3=[6,7,8,9]` (Summer), `4=[9,10,11,12]` (Fall).
- **Multicollinearity:** `temp` vs `atemp` Pearson `r = 0.9877` → dropped `atemp`.
- **Target skew:** `cnt` spans `1–977` (mean `189.46`, median `142.00`, skewness `1.277`). All `505` high-demand IQR "outliers" (`> 642.5`) are real rush-hour peaks and are kept.

---

## 4. Key EDA Insights

| Driver | Verified Finding |
| :--- | :--- |
| **Peak vs Low Hours** | Peaks: `17:00` (`461.5`), `18:00` (`425.5`), `08:00` (`359.0`). Lows: `04:00` (`6.4`), `03:00` (`11.7`), `05:00` (`19.9`). |
| **Working vs Non-Working Day** | Working days show sharp bimodal commute peaks (`17:00`: `525.3`, `18:00`: `492.2`, `08:00`: `477.0`); weekends/holidays form a smooth midday curve (`13:00`: `372.7`, `12:00`: `366.3`, `14:00`: `364.6`). |
| **Weekday × Hour Swing** | Top cell: `Tue 17:00` (`544.3`/hr) vs lowest: `Tue 03:00` (`4.2`/hr) — a **~130× swing**. |
| **Season & Growth** | Summer `236.0` > Spring `208.3` > Fall `198.9` > Winter `111.1`. YoY growth `2011` (`143.8`) → `2012` (`234.7`): **+63.2%**. |
| **Weather** | Clear (`204.9`) > Mist (`175.2`) > Light Rain/Snow (`111.6`, **-46% drop**) > Heavy (`74.3`, `n=3`). |
| **Temperature & Humidity** | `temp` (`r=+0.4048`) rises to `337.7`/hr at `32–36°C`, softening slightly above `36°C` (`315.0`). `hum` (`r=-0.3290` excl. `hum=0`) drops from `297.4` (`20–30%`) to `80.4` (`90–100%`). |

---

## 5. Feature Engineering & Chronological Split

**Engineered features:** `hour`, `day`, `month`, `year`, `weekday`, `is_weekend`, `is_rush_hour` (`workingday == 1 & hour in [7,8,9,17,18,19]`), and `time_period` (`night`/`morning`/`afternoon`/`evening`).

**Strict chronological split (NO shuffling):**
- **Train (70%):** `12,165` rows (`2011-01-01 00:00` → `2012-05-27 01:00`, mean `cnt = 159.9`)
- **Validation (15%):** `2,607` rows (`2012-05-27 02:00` → `2012-09-12 16:00`, mean `cnt = 281.0`)
- **Test (15%):** `2,607` rows (`2012-09-12 17:00` → `2012-12-31 23:00`, mean `cnt = 235.7`)

All imputation, scaling (`StandardScaler`), and encoding (`OneHotEncoder`) live inside scikit-learn `ColumnTransformer` pipelines **fitted strictly on Train**.

---

## 6. Model Comparison & Final Results

Predictions are clipped to `>= 0` before computing RMSLE.

| Model | Split | MAE | RMSE | RMSLE |
| :--- | :--- | :---: | :---: | :---: |
| **Linear Regression** *(baseline, full-rank 49×49)* | Validation | 99.13 | 123.38 | 1.0065 |
| **Linear Regression** | Test | 89.85 | 121.08 | 1.0191 |
| **Decision Tree** *(single tree, 5-fold TimeSeriesSplit tuned)* | Validation | 57.06 | 86.24 | 0.3901 |
| **Decision Tree** | Test | 63.38 | 91.38 | 0.5320 |
| **Random Forest** *(400 trees, 5-fold TimeSeriesSplit tuned)* | Validation | 45.91 | 71.31 | **0.3047** |
| **Random Forest** 🏆 *(Best Test MAE & RMSLE)* | Test | **58.13** | 84.33 | **0.4536** |
| **ANN (Keras)** *(64→32 ReLU, Adam, EarlyStopping)* | Validation | **43.18** | **62.62** | 0.4398 |
| **ANN (Keras)** 🏆 *(Best Val & Test RMSE)* | Test | 58.90 | **80.71** | 0.6591 |

*(Full table including Train splits: `models/model_comparison_with_rf.csv`.)*

### Key Model Takeaways
- **Decision Tree → Random Forest:** Unpruned single tree (`depth=38`) severely overfit (`Train RMSE = 0.00`, `Val RMSE = 93.09`). Pruning lowered Val RMSE to `86.24`. Averaging **400 trees** cut Val RMSE another **-17.3%** (`86.24 → 71.31`) and achieved the **best Test RMSLE (`0.4536`)** and **best Test MAE (`58.13`)**.
- **Why ANN won RMSE (`80.71`, `-33.3%` vs baseline):** Tree ensembles cannot extrapolate beyond their highest training-leaf average (`~600–630`), whereas the **ANN** tracked late-2012 rush-hour spikes (`800–960` rentals/hr).

---

## 7. Explainability

- **Linear Regression** (`14_lr_coefficients.png`): Intercept `35.14`; top positive driver **`is_rush_hour` (`+215.98`)** and `year` (`+82.21`); largest weather penalty **`weathersit_3` (`-62`)**.
- **Decision Tree & Random Forest** (`15_dt_feature_importance.png`, `19_rf_feature_importance.png`): Engineered features (`time_period` + `is_rush_hour`) drive **47.4%** of Decision Tree splits and **46.9%** of Random Forest splits, followed by `temp`, `hour`, `year`, and `hum`.
- **ANN Permutation Importance & Feature Effects** (`16_ann_permutation_importance.png`, `17_ann_feature_effects.png`): Shuffling **`is_rush_hour` (`+125.67` RMSE)**, **`hour` (`+104.80`)**, and **`time_period` (`+71.76`)** hurts accuracy most. Partial dependence confirms the ANN learned both the non-linear temperature curve and the sharp working-day vs non-working-day hourly interaction.

---

## 8. Business Recommendations & Limitations

1. **Pre-position capacity ahead of weekday commute peaks:** `07:00–09:00` (`08:00`: `477`/hr) and `16:00–19:00` (`17:00`: `525`/hr).
2. **Shift weekend/holiday operations:** Broad midday leisure window `11:00–16:00` (`13:00`: `373`/hr).
3. **Schedule maintenance overnight:** `01:00–05:00` (`6.4–33.4`/hr) — lowest disruption.
4. **Plan around weather, seasonality & growth:** Rain/snow cuts demand **~46%**; Winter (`111`/hr) → Summer (`236`/hr) more than doubles; **+63.2% YoY growth**.
5. **Limitation:** This dataset contains **citywide aggregated counts only** (no station IDs or origin–destination trips). Forecasts guide *total citywide fleet availability, staffing, and maintenance timing*, **not** station-to-station rebalancing routes.

---

## 9. Demo Predictions (`python src/predict.py --demo`)

| Scenario | Linear Regression | Decision Tree | Random Forest | ANN (Keras) |
| :--- | :---: | :---: | :---: | :---: |
| Weekday Evening Rush (`2012-10-09 17:00`, Clear, 22°C) | 557 | 644 | 617 | **890** |
| Weekday Overnight (`2012-10-09 03:00`, Clear, 14°C) | 76 | 2 | **6** | 33 |
| Saturday Midday (`2012-10-13 13:00`, Clear, 20°C) | 366 | 589 | 602 | **642** |
| Rainy Weekday Morning (`2012-10-10 08:00`, Light Rain, 14°C) | 355 | 630 | **470** | 424 |
