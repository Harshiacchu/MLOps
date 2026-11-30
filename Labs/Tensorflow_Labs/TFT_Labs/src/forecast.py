"""Windowing, models, metrics and serving export for the PM2.5 forecasting extension."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
import tensorflow_transform as tft
import keras

from tft_pipeline import LABEL_KEY, TS_KEY, RAW_FEATURE_SPEC, input_feature_names

# China HJ 633-2012 PM2.5 breakpoints (ug/m3): excellent, good, light, moderate, heavy, severe
AQI_BREAKS = np.array([35, 75, 115, 150, 250])
AQI_NAMES = ["excellent", "good", "light", "moderate", "heavy", "severe"]


# --------------------------------------------------------------------------- data
@dataclass
class Split:
    ts: np.ndarray          # [N] epoch seconds, sorted
    X: np.ndarray           # [N, F] transformed input features
    label: np.ndarray       # [N] raw pm2.5 (ug/m3), -1 when missing
    feature_names: list


def load_split(working_dir, split: str) -> Split:
    """Read a transformed split into numpy and sort it by timestamp.

    Beam is free to reorder records, so file order is not trusted.
    """
    tto = tft.TFTransformOutput(str(working_dir))
    spec = tto.transformed_feature_spec()
    names = input_feature_names(tto)
    files = tf.io.gfile.glob(os.path.join(str(working_dir), f"{split}*.tfrecord*"))
    ds = tf.data.TFRecordDataset(files).batch(4096).map(lambda x: tf.io.parse_example(x, spec))
    cols = {k: [] for k in spec}
    for b in ds:
        for k in spec:
            cols[k].append(b[k].numpy())
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(cols[TS_KEY], kind="stable")
    ts = cols[TS_KEY][order]
    assert np.all(np.diff(ts) == 3600), "series is expected to be gap-free and hourly"
    X = np.stack([cols[k][order] for k in names], axis=1).astype(np.float32)
    return Split(ts, X, cols[LABEL_KEY][order].astype(np.float32), names)


def make_windows(s: Split, hist: int, horizon: int):
    """Sliding windows: inputs are hours t-hist+1..t, target is pm2.5 at t+horizon.

    Windows are kept only if the target and the current pm2.5 reading are both
    observed, so the persistence baseline is defined on exactly the same rows.
    """
    t = np.arange(hist - 1, len(s.label) - horizon)
    keep = (s.label[t + horizon] >= 0) & (s.label[t] >= 0)
    t = t[keep]
    idx = t[:, None] + np.arange(-hist + 1, 1)[None, :]
    return s.X[idx], s.label[t + horizon], s.label[t], s.ts[t]


def to_target(y, log_target: bool):
    return np.log1p(y) if log_target else y / 100.0


def from_target(z, log_target: bool):
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    return np.expm1(z) if log_target else z * 100.0


# --------------------------------------------------------------------------- models
def build_model(kind: str, hist: int, n_feat: int, seed: int = 0) -> keras.Model:
    keras.utils.set_random_seed(seed)
    inp = keras.Input((hist, n_feat))
    if kind == "linear":
        x = keras.layers.Flatten()(inp)
    elif kind == "mlp":
        x = keras.layers.Flatten()(inp)
        x = keras.layers.Dense(128, activation="relu")(x)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.Dense(64, activation="relu")(x)
    elif kind == "conv1d":
        x = keras.layers.Conv1D(64, 5, activation="relu", padding="causal")(inp)
        x = keras.layers.Conv1D(64, 5, activation="relu", padding="causal", dilation_rate=2)(x)
        x = keras.layers.GlobalAveragePooling1D()(x)
        x = keras.layers.Concatenate()([x, keras.layers.Flatten()(inp[:, -1:, :])])  # keep the latest hour
        x = keras.layers.Dense(64, activation="relu")(x)
    elif kind == "lstm":
        x = keras.layers.LSTM(64)(inp)
    elif kind == "gru":
        x = keras.layers.GRU(64)(inp)
    else:
        raise ValueError(kind)
    out = keras.layers.Dense(1)(x)
    model = keras.Model(inp, out, name=kind)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def fit(model, Xtr, ytr, Xva, yva, epochs=100, batch=256, patience=8, verbose=0):
    t0 = time.perf_counter()
    hist = model.fit(
        Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch, verbose=verbose, shuffle=True,
        callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)],
    )
    return time.perf_counter() - t0, len(hist.history["loss"])


# --------------------------------------------------------------------------- metrics
def aqi_band(x):
    return np.searchsorted(AQI_BREAKS, np.asarray(x), side="right")


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, np.float64)
    y_pred = np.clip(np.asarray(y_pred, np.float64), 0, None)
    err = y_pred - y_true
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
        "aqi_acc": float(np.mean(aqi_band(y_true) == aqi_band(y_pred))),
        # missing a "heavy or worse" hour (>150) is the costly error for a health alert
        "heavy_recall": float(np.mean(y_pred[y_true > 150] > 150)),
    }


def latency_ms(fn, x, repeats=30) -> float:
    fn(x)  # warm-up / trace
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


# --------------------------------------------------------------------------- serving
def raw_frame(csv_path):
    """The raw CSV in the same layout clean_fn produces (ts in UTC seconds, NA pm2.5 -> -1)."""
    import pandas as pd
    df = pd.read_csv(csv_path, keep_default_na=False)
    ts = (pd.to_datetime(df[["year", "month", "day", "hour"]]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    return pd.DataFrame({
        "ts": ts.to_numpy(np.int64),
        "pm25": pd.to_numeric(df["pm2.5"].replace("NA", "-1")).to_numpy(np.float32),
        "DEWP": df.DEWP.to_numpy(np.float32), "TEMP": df.TEMP.to_numpy(np.float32),
        "PRES": df.PRES.to_numpy(np.float32), "cbwd": df.cbwd.to_numpy(object),
        "Iws": df.Iws.to_numpy(np.float32), "Is": df.Is.to_numpy(np.float32), "Ir": df.Ir.to_numpy(np.float32),
    })


def raw_windows(raw, end_ts, hist):
    """Raw-feature windows of `hist` hours ending at each timestamp in end_ts, as serving inputs."""
    pos = np.searchsorted(raw["ts"].to_numpy(), end_ts)
    idx = pos[:, None] + np.arange(-hist + 1, 1)[None, :]
    out = {}
    for k, spec in RAW_FEATURE_SPEC.items():
        col = raw[k].to_numpy()[idx]
        out[k] = tf.constant(col.astype(str) if spec.dtype == tf.string else col, dtype=spec.dtype)
    return out


class PM25Forecaster(tf.Module):
    """Raw hourly rows in, pm2.5 forecast (ug/m3) out.

    The tf.Transform graph is embedded, so serving applies exactly the same
    imputation, scaling, vocabulary and calendar features as training did.
    """

    def __init__(self, model, working_dir, hist, log_target):
        super().__init__()
        self.tto = tft.TFTransformOutput(str(working_dir))
        self.tft_layer = self.tto.transform_features_layer()
        self.model = model
        self.names = input_feature_names(self.tto)
        self.hist = hist
        self.log_target = log_target
        sig = {k: tf.TensorSpec([None, hist], v.dtype, name=k) for k, v in RAW_FEATURE_SPEC.items()}
        self.serve = tf.function(self._serve, input_signature=[sig])

    def _serve(self, raw):
        b = tf.shape(raw["ts"])[0]
        flat = {k: tf.reshape(v, [-1]) for k, v in raw.items()}
        feats = self.tft_layer(flat)
        x = tf.stack([tf.cast(feats[k], tf.float32) for k in self.names], axis=-1)
        x = tf.reshape(x, [b, self.hist, len(self.names)])
        z = tf.reshape(self.model(x, training=False), [-1])
        y = tf.math.expm1(z) if self.log_target else z * 100.0
        return {"pm25_forecast": tf.maximum(y, 0.0)}


def export_serving(model, working_dir, hist, log_target, path) -> float:
    """Save the forecaster as a SavedModel; return its size in KB."""
    module = PM25Forecaster(model, working_dir, hist, log_target)
    tf.saved_model.save(module, str(path), signatures={"serving_default": module.serve})
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs) / 1024
