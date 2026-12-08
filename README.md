# Forecasting Walmart Demand at Scale: M5 Benchmark Pipeline

**Classical forecasting models, written from scratch, fitted and scored on 30,490 retail sales series, plus an early GRU experiment that uses them as features.**

![In-sample fits of 20 benchmark models on one intermittent-demand series, labeled with each model's RMSSE](example.PNG)
*In-sample fits of 20 benchmark models on one intermittent-demand Walmart item (`FOODS_3_635_WI_3`). The legend shows each model's RMSSE. Long stretches of zero sales between bursts are typical of the dataset.*

---

## TL;DR

| | |
|---|---|
| **Problem** | Forecast daily unit sales 28 days ahead for 30,490 Walmart product × store series ([M5 Forecasting – Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy), Kaggle 2020). |
| **What I built** | A per-series modeling pipeline. It fits 20 model configurations (moving average, simple and double exponential smoothing, four Croston variants, and grid-searched ARIMA), scores each one with RMSSE, and saves the results in a form that can be resumed after a crash. |
| **Scale** | About 46M rows after reshaping. The full benchmark run took about 32 hours on Google Colab, saved in blocks of 1,000 series. |
| **Stack** | Python, pandas, NumPy, statsmodels, TensorFlow/Keras, seaborn |
| **Status** | Benchmark pipeline is complete. The GRU stage (Section 3) is **exploratory and unfinished**. |

---

## Why this problem is hard

- **Intermittent demand.** Most series are mostly zeros with occasional spikes. Standard error metrics and models like ARIMA assume smooth, continuous data, and they behave badly here. That is why the Croston family of methods is in the model set.
- **Volume.** 30,490 series × 1,913 days of history, plus calendar, price, and SNAP-benefit data. Loading it naively does not fit in Colab's memory.
- **Scale-free evaluation.** The competition metric (RMSSE/WRMSSE) scales each series' error by how much its own history changes from day to day. This makes errors comparable between a product that sells 2 units a day and one that sells 200.

---

## Approach

### 1. Data engineering ([notebook §1](m5_forecast_accuracy.ipynb))
- Melted the wide sales matrix (one column per day) into long format and joined it with the calendar and price tables.
- **Cut memory use** by assigning explicit dtypes on load (`int16`, `float32`, categories stored as integer codes) and by automatically downcasting numeric columns.
- Built lag features (1, 7, 28 days), rolling means over several windows, and calendar features (weekday, week, month, quarter).

> Loading and feature engineering were adapted from the public kernel [M5 under-0.50 optimized](https://www.kaggle.com/poedator/m5-under-0-50-optimized) by @poedator. Everything from Section 2 onward is my own work.

### 2. Benchmark models, implemented from scratch (§2)
I implemented the benchmarks listed in the [M5 Competitor's Guide](M5-Competitors-Guide-Final-10-March-2020.pdf) myself instead of calling a library, so that I understood how each one works.

| Family | Variants | Notes |
|---|---|---|
| Moving average | windows 2, 3, 4 | Recursive multi-step forecast |
| Simple exponential smoothing | α ∈ {0.1, 0.2, 0.3} | |
| Double exponential smoothing (Holt) | α × β grid, 9 configurations | Models level and trend |
| **Croston's method** | Original, Optimized (optCro), **SBA** (Syntetos–Boylan), **TSB** (Teunter–Syntetos–Babai) | Built for intermittent demand. Splits each series into demand size and the interval (or probability) between demands, and smooths each part separately |
| ARIMA | grid over p ∈ {0,1,2}, d ∈ {0,1,2}, q ∈ {0,1} | Turns convergence and Hessian warnings into errors so unstable fits are skipped instead of kept |

All models return the same output dictionary: `series`, `in_sample_fit`, and `forecast`. Because of this, one function, `opt_model()`, can run every model on a series and compare them side by side.

### 3. Orchestration at scale
- `m5_train_test_split()`: builds a rolling-origin split for one series (a 365-day training window followed by a 28-day test window). It warns when a series has too few non-zero sales to train on.
- `opt_model_wrapper()`: loops over all 30,490 series. It **saves results to disk every 100 series** in blocks of 1,000 and can restart from any index. I added this because Colab sessions time out long before a 32-hour job finishes.
- I used `line_profiler` to find where time was going. Most of it came from appending to pandas objects inside Python loops, one row at a time.

### 4. GRU experiment (§3, unfinished)
I sampled saved results blocks and trained a GRU. Its inputs were the raw features **plus every benchmark model's fitted values**, a stacking idea where the network learns which classical model to trust for which kind of series. The data pipeline (`tf.data` windowing, scaling) and training loop with checkpoints work. Forecast generation does not; it was never finished.

---

## Results

On a sample series (`FOODS_1_001_CA_1`, 28-day holdout):

| Model | Holdout RMSSE |
|---|---|
| Moving average (MA4) | 0.541 |
| SES (α = 0.3) | 0.492 |
| **Holt (α = 0.1, β = 0.2)** | **0.426** |

No single model family won consistently across series. The best one depended on whether a series was smooth or intermittent. That observation is the reason for the stacking approach in §3.

> ⚠️ These scores, and the saved notebook outputs, come from the **original 2020 metric**, which had bugs (see the next section). The metric has since been corrected, but the full 32-hour run has not been repeated, so no corrected scores are reported yet. Averages across all series from the 2020 run are left out because a few edge cases distorted them heavily.

---

## What I'd do differently today

I wrote this in 2020. Looking back, these are the changes I would make. I list them because recognizing them is part of the work.

1. **Fix the metric. ✅ Done (2026).** My original `rmsse()` differed from the official definition in four ways:
   - The scaling term `s1[1:] - np.diff(s1)` simplifies to `s1[:-1]`, so it measured the sales *level* instead of the day-to-day *change*.
   - It dropped every zero-sales day before scoring, so forecasting sales on a zero day was never penalized.
   - It took the scale from the 28-day holdout window instead of the training history. A holdout window with a single sale produced a scale near `1e-7` and scores in the thousands.
   - It divided by `h` instead of by the number of points scored.

   The corrected version follows the guide: the scale comes from the training history starting at the first sale, all later zeros are kept, and it returns `NaN` when the scale is undefined instead of dividing by almost nothing. The notebook now includes `assert` tests next to the function. They reproduce each failure; for example, a forecast that over-predicts on every zero-sales day used to score a perfect 0.0. The lesson: **test the metric before trusting the leaderboard it produces.**
2. **Vectorize instead of looping.** About 6 seconds per series × 30K series is where the 32 hours went. Smoothing models can run on all series at once as a NumPy matrix, or I would use `statsforecast`, which does this in minutes.
3. **Train one global model instead of 30K local ones.** The winning M5 solutions trained one LightGBM model across all series, using lag and calendar features like the ones I built in §1. I would make that the main model and keep the classical models as baselines and features.
4. **Score at every level of the hierarchy.** The official metric (WRMSSE) weights errors across 12 aggregation levels (item, store, state, and so on). I only scored at the item-store level.
5. **Restructure the code.** Move the notebook into a package with tests, a config file instead of hard-coded Google Drive paths, and a pinned environment.

---

## Repository contents

| File | Description |
|---|---|
| [`m5_forecast_accuracy.ipynb`](m5_forecast_accuracy.ipynb) | Full pipeline: data loading, model implementations, orchestration, GRU experiment |
| [`M5-Competitors-Guide-Final-10-March-2020.pdf`](M5-Competitors-Guide-Final-10-March-2020.pdf) | Official competition guide (metric definitions, benchmark specs) |
| `example.PNG` | Model comparison plot shown above |

## Running it

The notebook was written for **Google Colab** (Python 3.6, TensorFlow 2.x) with data in Google Drive.

1. Download `calendar.csv`, `sell_prices.csv`, and `sales_train_validation.csv` from the [Kaggle competition page](https://www.kaggle.com/c/m5-forecasting-accuracy/data).
2. Put them in `My Drive/m5_forecast_accuracy/` and mount Drive in Colab.
3. Run Sections 1–2. To test the benchmarks on a single series, use the `opt_model()` example cells. You do not need the full 32-hour loop.

> Note: `statsmodels.tsa.arima_model.ARIMA` has since been removed. On a current environment, use `statsmodels.tsa.arima.model.ARIMA`.

## References
- Makridakis, Spiliotis & Assimakopoulos, *The M5 Accuracy Competition: Results, Findings and Conclusions* (2022)
- Croston, *Forecasting and Stock Control for Intermittent Demands* (1972)
- Syntetos & Boylan, *The Accuracy of Intermittent Demand Estimates* (2005)
- Teunter, Syntetos & Babai, *Intermittent Demand: Linking Forecasting to Inventory Obsolescence* (2011)

## License
See [LICENSE](LICENSE).
