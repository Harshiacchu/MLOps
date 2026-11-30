"""Check the exported forecaster against the numbers in reports/.

Loads models/pm25_forecaster (a SavedModel with the tf.Transform graph inside),
feeds it raw 2014 rows straight from data/beijing_pm25.csv (no Beam pipeline,
no transform_dir), and checks that:
  1. the test metrics match reports/serving_metrics.csv,
  2. the model beats persistence on the same windows,
  3. a missing pm2.5 reading and an unseen wind direction are handled
     (imputation and the OOV bucket), with no NaN in the output.

Usage: python src/verify.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast as F  # noqa: E402
from tft_pipeline import INPUT_FILE, LAB_DIR  # noqa: E402

failures = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        failures.append(msg)


def main() -> None:
    ref = pd.read_csv(LAB_DIR / "reports" / "serving_metrics.csv").iloc[0]
    hist, horizon = int(ref["hist"]), int(ref["horizon"])
    serve = tf.saved_model.load(str(LAB_DIR / "models" / "pm25_forecaster")).signatures["serving_default"]

    raw = F.raw_frame(INPUT_FILE)
    test = raw[pd.to_datetime(raw.ts, unit="s").dt.year == 2014].reset_index(drop=True)
    pm = test.pm25.to_numpy()
    t = np.arange(hist - 1, len(test) - horizon)
    t = t[(pm[t + horizon] >= 0) & (pm[t] >= 0)]
    y, y_now = pm[t + horizon], pm[t]

    pred = serve(**F.raw_windows(test, test.ts.to_numpy()[t], hist))["pm25_forecast"].numpy()
    m, p = F.metrics(y, pred), F.metrics(y, y_now)
    print(f"model {ref['model']}: {len(t)} test windows, RMSE {m['rmse']:.3f}, MAE {m['mae']:.3f}, "
          f"AQI-band acc {m['aqi_acc']:.3f}; persistence RMSE {p['rmse']:.3f}")

    check(len(t) == int(ref["n_windows"]), f"window count {len(t)} == {int(ref['n_windows'])}")
    for k in ("rmse", "mae", "r2", "aqi_acc"):
        check(abs(m[k] - ref[k]) < 1e-3, f"{k} {m[k]:.4f} matches report {ref[k]:.4f}")
    check(m["rmse"] < p["rmse"], f"beats persistence ({m['rmse']:.2f} < {p['rmse']:.2f} ug/m3)")

    # Edge cases: last hour missing, and a wind code never seen in training
    w = F.raw_windows(test, test.ts.to_numpy()[t[:4]], hist)
    w["pm25"] = tf.concat([w["pm25"][:, :-1], tf.fill([4, 1], -1.0)], axis=1)
    w["cbwd"] = tf.fill(tf.shape(w["cbwd"]), "SW")
    out = serve(**w)["pm25_forecast"].numpy()
    check(np.isfinite(out).all() and (out >= 0).all(), f"missing reading + unseen wind code -> {np.round(out, 1)}")

    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
