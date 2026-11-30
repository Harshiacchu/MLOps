# TF Transform Lab: Extended (Beijing PM2.5 forecasting)

| notebook | what it is |
|---|---|
| `C2_W4_Lab_1_WeatherData.ipynb` | Original lab: Jena climate, tf.Transform pipeline, windowing (unchanged) |
| `C2_W4_Lab_2_Signals.ipynb` | Original lab: WISDM accelerometer, tf.Transform pipeline, windowing (unchanged) |
| `TFT_Lab_Extended_BeijingPM25.ipynb` | **My extension:** new dataset, models trained on the TFT output, feature-engineering ablation, performance study, and a serving model with the transform graph embedded |

The original labs stop once the data is windowed. The extension uses the same tf.Transform + Beam pattern and then
trains, evaluates, ablates and serves a forecaster.

## What changed compared with the original labs

| | original labs | extension |
|---|---|---|
| Dataset | Jena climate / WISDM | **UCI Beijing PM2.5**: hourly, 2010–2014, 43,824 rows, 2,067 missing target values (longest gap 155 h), categorical wind direction. Downloaded by `src/get_data.py` |
| Task | none (stops after windowing) | **forecast PM2.5 6 h ahead** from the last 24 h, plus a 1–24 h horizon sweep |
| Splits | train / test | **train 2010–12 / val 2013 / test 2014**. TFT analyzers only see the training years, and models and the target transform are chosen on val |
| Missing values | `-9999 → 0` | train mean computed with **two `tft.sum` analyzers**, plus a `pm25_missing` flag. Imputed values are never used as targets |
| Scaling | `scale_to_0_1` on everything | `log1p` on skewed columns + `scale_to_z_score` |
| Categorical | label only | `compute_and_apply_vocabulary` (with an OOV bucket) → one-hot **input**, plus a wind vector (Wx, Wy) |
| Time | `datetime.timestamp()` (local timezone) | UTC epoch, int64 modulo, then hour / day-of-week / day-of-year sin & cos |
| Ordering | trusts TFRecord file order | `ts` is a pass-through column; windows are built after **sorting**, with a gap-free check |
| Models | none | persistence, linear, MLP, dilated causal Conv1D, LSTM, GRU (3 seeds each) |
| Serving | none | **SavedModel = `transform_features_layer()` + GRU**: raw rows in, µg/m³ out |
| Verification | none | `src/verify.py` re-scores the exported model from the raw CSV and checks edge cases |

### Issues found in the original weather lab

1. **The label swap is a no-op.** `values[i], values[-1] = values[i], values[-1]` assigns each value back to itself, so
   the "target" in Lab 1 is the alphabetically last feature (`sh (g/kg)`), not `T (degC)`. A demo cell in the notebook shows this.
2. **The time features depend on the timezone.** `datetime.timestamp()` uses local time, so `Day sin/cos` differ between machines and jump at DST changes.
3. **Order is assumed.** Beam does not guarantee record order. The windows are cut from the files in whatever order they were written.
4. **float32 timestamps.** At ~1.3e9 seconds, float32 can only represent values 128 s apart, which adds error to the periodic features.

## Key results (from the executed notebook)

All metrics are on the **2014 test year** and in µg/m³ unless noted. Each learned model is the mean of 3 seeds.

**1. Architecture comparison** (log1p target, 6 h horizon, selected on 2013 validation RMSE)

| model | params | val RMSE | test RMSE | test MAE | R² | train (s) | latency 1 window (ms) | latency 1024 (ms) |
|---|---|---|---|---|---|---|---|---|
| persistence | 0 | 69.56 | 61.23 | 38.60 | 0.571 | – | – | – |
| linear | 529 | 62.73 | 58.31 ± 0.12 | 36.70 | 0.611 | 5.4 | 0.09 | 0.15 |
| MLP | 76,033 | 73.24 | 69.14 ± 5.22 | 43.81 | 0.451 | 2.3 | 0.12 | 0.44 |
| Conv1D (dilated, causal) | 33,281 | 63.85 | 58.13 ± 2.68 | 36.54 | 0.613 | 9.4 | 0.16 | 3.17 |
| LSTM(64) | 22,337 | 63.96 | 58.86 ± 0.45 | 36.89 | 0.604 | 14.2 | 0.29 | 7.68 |
| **GRU(64)** | 16,961 | **61.25** | **56.36 ± 0.79** | **35.48** | **0.637** | 18.6 | 0.31 | 5.94 |

The MLP overfits: it stops after about 18 epochs and has the highest seed variance. GRU wins on validation and on test.

![model comparison](reports/figures/model_comparison.png)

**2. Target space.** The skewed distribution suggested training on log1p, but it was checked on validation instead of assumed:

| GRU, all features | val RMSE | test RMSE | test MAE | heavy-hour (>150) recall |
|---|---|---|---|---|
| log1p target | 61.25 | 56.36 ± 0.79 | 35.48 | 0.545 |
| **raw µg/m³ target** | **59.35** | **53.15 ± 0.07** | **34.42** | **0.677** |

MSE in log space fits the geometric mean, so it **under-predicts pollution peaks**. With the raw target, the share of heavy-pollution hours flagged in time goes from 55% to 68%, and seed variance drops roughly 10×.
The raw target is selected on validation. **Final model: 13.2% lower RMSE than persistence.**

**3. Feature-engineering ablation** (GRU, 3 seeds; each row re-runs the Beam/TFT pipeline)

| config | features | pipeline (s) | TFRecord (KB) | val RMSE | test RMSE | test MAE |
|---|---|---|---|---|---|---|
| lab_style (min-max, NA→0, no wind, raw target) | 8 | 3.4 | 8,517 | 59.95 | 53.78 ± 0.23 | 34.92 |
| + impute & missing flag | 9 | 4.0 | 9,629 | 60.87 | 54.91 ± 0.48 | 35.32 |
| + log / z-score (+ log target) | 10 | 4.3 | 10,656 | 64.35 | 57.91 ± 2.21 | 36.57 |
| + wind vocab / one-hot / vector | 17 | 5.4 | 16,306 | 60.41 | 56.93 ± 1.68 | 35.73 |
| + calendar sin/cos (= full) | 22 | 5.3 | 21,099 | 61.25 | 56.36 ± 0.79 | 35.48 |
| **full features, raw target** | 22 | 5.2 | 21,099 | **59.35** | **53.15 ± 0.07** | **34.42** |

How to read it: the big jump at `+log` is the **target** change, not the features. Within the log-target rows, wind
direction and calendar features each lower RMSE (57.9 → 56.9 → 56.4). With the target held raw, the full feature set beats the
lab-style pipeline (53.15 ± 0.07 vs 53.78 ± 0.23) and is far more stable. Imputation on its own makes RMSE slightly worse here,
because the GRU already learns to discount zero readings. Its value is in serving robustness (see the verify edge case). The extra features
cost **+2 s of pipeline time** and **2.5× the TFRecord size**.

![ablation](reports/figures/ablation.png)

**4. Forecast horizon** (seed 0, raw target)

| horizon | persistence | GRU | GRU skill |
|---|---|---|---|
| 1 h | 22.08 | 21.16 | 4.2% |
| 3 h | 42.30 | 39.36 | 6.9% |
| 6 h | 61.23 | 53.08 | 13.3% |
| 12 h | 81.95 | 68.14 | 16.9% |
| 24 h | 98.79 | 81.70 | 17.3% |

Persistence is hard to beat at 1 h. The learned model's advantage grows with the horizon, because wind and weather
predict how air quality will change. The linear model does poorly at short horizons with the raw target (42 at 1 h). Its inputs are in
log/z space, so it cannot represent "output = current reading" in µg/m³. The nonlinear GRU can.

![horizon sweep](reports/figures/horizon_sweep.png)

**5. Serving and performance**

| | value |
|---|---|
| Beam/TFT pipeline, full features | 5.3 s for 43,824 rows (~8,200 rows/s, local Prism runner) |
| Transform graph on disk | 66 KB (vs 39 KB lab-style) |
| SavedModel (TFT graph + GRU) | 440 KB |
| max \|served − offline\| prediction, 8,559 test windows | 2.1e-05 µg/m³ |
| latency, 1 window: model only → raw rows through TFT + model | 0.32 → 0.42 ms |
| latency, batch 1,024: model only → raw rows through TFT + model | 6.2 → 6.9 ms (6.7 µs per window) |

Embedding the transform graph adds about **0.1 ms per request**, and in exchange training and serving cannot diverge.

![forecast example](reports/figures/forecast_example.png)

Timings are CPU medians on an Apple-silicon Mac and will vary between machines.

## How to run and verify

TFT 1.21 needs **Python 3.11**.

```bash
cd Labs/Tensorflow_Labs/TFT_Labs
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/get_data.py      # data/beijing_pm25.csv (already committed)
python src/verify.py        # checks the committed SavedModel against reports/ (a few seconds)
jupyter nbconvert --to notebook --execute --inplace TFT_Lab_Extended_BeijingPM25.ipynb   # full study, about 5 min on CPU
```

Expected `verify.py` output:

```
model gru: 8559 test windows, RMSE 53.083, MAE 34.226, AQI-band acc 0.500; persistence RMSE 61.226
PASS window count 8559 == 8559
PASS rmse 53.0826 matches report 53.0826
PASS mae 34.2260 matches report 34.2260
PASS r2 0.6776 matches report 0.6776
PASS aqi_acc 0.5002 matches report 0.5002
PASS beats persistence (53.08 < 61.23 ug/m3)
PASS missing reading + unseen wind code -> [44.3 52.  57.2 56.8]
ALL CHECKS PASSED
```

`verify.py` uses neither Beam nor the transform output directory. It feeds raw CSV rows straight into the SavedModel,
so it checks that the exported model includes the full preprocessing.

## Files

```
TFT_Labs/
├── TFT_Lab_Extended_BeijingPM25.ipynb   executed extension notebook
├── src/
│   ├── get_data.py        download the UCI dataset
│   ├── tft_pipeline.py    clean_fn, partition_fn, configurable preprocessing_fn, Beam pipeline
│   ├── forecast.py        windowing, models, metrics, serving module (TFT layer + model)
│   └── verify.py          re-score the exported model from raw rows
├── data/beijing_pm25.csv
├── models/pm25_forecaster/   SavedModel (raw rows -> forecast)
├── reports/               model_comparison, target_space, ablation, horizon_sweep, serving_* CSVs, final_result.md
│   └── figures/           eda, model_comparison, ablation, horizon_sweep, forecast_example
└── requirements.txt
```
