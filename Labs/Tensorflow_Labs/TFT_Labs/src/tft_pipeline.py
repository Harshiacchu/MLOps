"""tf.Transform pipeline for the Beijing PM2.5 forecasting extension.

The pipeline follows the same shape as the weather lab:
    ReadFromText -> clean_fn -> Partition -> AnalyzeAndTransformDataset (train)
    -> TransformDataset (val, test) -> TFRecord + transform_fn on disk

Differences from the original lab:
* Timestamps are computed in UTC with calendar.timegm. The lab used
  datetime.timestamp(), which uses the machine's local timezone, so the
  "Day sin/cos" features changed with the machine's timezone and jumped at DST.
* The timestamp is kept as a pass-through column. Beam does not guarantee
  record order, so the windowing code sorts by it instead of trusting file order.
* Three splits (train 2010-2012 / val 2013 / test 2014). Analyzers (mean, var,
  min, max, vocabulary) only see the training years.
* The preprocessing_fn is built from a FeatureConfig so the feature engineering
  steps can be switched on one at a time for the ablation study.
"""
from __future__ import annotations

import calendar
import math
import os
import shutil
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import apache_beam as beam
import tensorflow as tf
import tensorflow_transform as tft
from tensorflow_transform import beam as tft_beam
from tensorflow_transform.tf_metadata import schema_utils
from tfx_bsl.coders.example_coder import RecordBatchToExamplesEncoder
from tfx_bsl.public import tfxio

LAB_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = LAB_DIR / "data" / "beijing_pm25.csv"

# Columns after clean_fn, in CSV order
RAW_COLUMNS = ["ts", "pm25", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]
RAW_FEATURE_SPEC = {
    "ts": tf.io.FixedLenFeature([], tf.int64),
    "pm25": tf.io.FixedLenFeature([], tf.float32),   # -1.0 marks a missing reading
    "DEWP": tf.io.FixedLenFeature([], tf.float32),
    "TEMP": tf.io.FixedLenFeature([], tf.float32),
    "PRES": tf.io.FixedLenFeature([], tf.float32),
    "cbwd": tf.io.FixedLenFeature([], tf.string),
    "Iws": tf.io.FixedLenFeature([], tf.float32),
    "Is": tf.io.FixedLenFeature([], tf.float32),
    "Ir": tf.io.FixedLenFeature([], tf.float32),
}
RAW_SCHEMA = schema_utils.schema_from_feature_spec(RAW_FEATURE_SPEC)

MISSING = -1.0
SPLITS = ("train", "val", "test")
SPLIT_YEARS = {"train": (2010, 2011, 2012), "val": (2013,), "test": (2014,)}
LABEL_KEY = "label_pm25"     # raw ug/m3, -1 when missing; never used as an input
TS_KEY = "ts"                # pass-through, used only for ordering
NON_INPUT_KEYS = (LABEL_KEY, TS_KEY)

# Wind directions in the data are quadrants; "cv" is calm/variable (no direction).
WIND_DEG = {"NE": 45.0, "SE": 135.0, "NW": 315.0}
SECONDS_PER_DAY = 86_400
SECONDS_PER_YEAR = 31_556_952  # 365.2425 days, as in the weather lab


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature-engineering steps the preprocessing_fn applies."""
    name: str
    impute: bool = True       # fill missing pm2.5 with the train mean + add a missing flag (else fill 0)
    log: bool = True          # log1p on skewed columns (pm2.5, Iws, Is, Ir) and z-score instead of 0-1
    wind: bool = True         # wind direction: vocabulary + one-hot, and a wind vector (Wx, Wy)
    calendar: bool = True     # hour-of-day, day-of-week and day-of-year as sin/cos pairs
    log_target: bool = True   # train the model on log1p(pm2.5) (handled in training code)


LAB_STYLE = FeatureConfig("lab_style", impute=False, log=False, wind=False, calendar=False, log_target=False)
FULL = FeatureConfig("full")
ABLATION = [
    LAB_STYLE,
    FeatureConfig("+impute", impute=True, log=False, wind=False, calendar=False, log_target=False),
    FeatureConfig("+log", impute=True, log=True, wind=False, calendar=False, log_target=True),
    FeatureConfig("+wind", impute=True, log=True, wind=True, calendar=False, log_target=True),
    FULL,
    FeatureConfig("full_raw_target", log_target=False),   # same features, separates the target choice
]


# --------------------------------------------------------------------------- Beam helpers
def clean_fn(line: bytes) -> bytes:
    """Turn one raw CSV row into the RAW_COLUMNS layout.

    year,month,day,hour -> one UTC epoch-second timestamp; "NA" pm2.5 -> -1.
    The row number column is dropped.
    """
    f = line.split(b",")
    year, month, day, hour = (int(x) for x in f[1:5])
    ts = calendar.timegm((year, month, day, hour, 0, 0))
    pm = b"-1" if f[5] == b"NA" else f[5]
    return b",".join([str(ts).encode(), pm, *f[6:13]])


def split_of(ts: int) -> int:
    year = time.gmtime(ts).tm_year
    for i, s in enumerate(SPLITS):
        if year in SPLIT_YEARS[s]:
            return i
    raise ValueError(f"year {year} not in any split")


def partition_fn(line: bytes, num_partitions: int) -> int:
    return split_of(int(line[: line.index(b",")]))


# --------------------------------------------------------------------------- preprocessing_fn
def make_preprocessing_fn(cfg: FeatureConfig):
    def scale(x):
        return tft.scale_to_z_score(x) if cfg.log else tft.scale_to_0_1(x)

    def preprocessing_fn(inputs):
        out = {}
        ts = inputs["ts"]
        pm = inputs["pm25"]
        observed = tf.cast(pm >= 0.0, tf.float32)

        out[TS_KEY] = ts
        out[LABEL_KEY] = pm

        # ---- pm2.5 as an input (the value at the current hour)
        pm_value = tf.math.log1p(tf.maximum(pm, 0.0)) if cfg.log else tf.maximum(pm, 0.0)
        if cfg.impute:
            # mean of the *observed* training values, computed by two analyzers
            obs_mean = tft.sum(pm_value * observed) / tft.sum(observed)
            pm_value = observed * pm_value + (1.0 - observed) * obs_mean
            out["pm25_missing"] = 1.0 - observed
        # without impute the lab-style behaviour applies: missing becomes 0 (like wv -9999 -> 0)
        out["pm25"] = scale(pm_value)

        # ---- weather
        for k in ("DEWP", "TEMP", "PRES"):
            out[k] = scale(inputs[k])
        if cfg.log:
            out["dew_spread"] = scale(inputs["TEMP"] - inputs["DEWP"])   # humidity proxy
        for k in ("Iws", "Is", "Ir"):
            v = inputs[k]
            out[k] = scale(tf.math.log1p(v) if cfg.log else v)

        # ---- wind direction
        if cfg.wind:
            idx = tft.compute_and_apply_vocabulary(inputs["cbwd"], vocab_filename="cbwd", num_oov_buckets=1)
            onehot = tf.one_hot(idx, depth=5)   # 4 known directions + 1 OOV bucket
            for i in range(5):
                out[f"cbwd_{i}"] = onehot[:, i]
            d = inputs["cbwd"]
            deg = tf.zeros_like(pm)
            for name, angle in WIND_DEG.items():
                deg = tf.where(tf.equal(d, name), angle, deg)
            calm = tf.cast(tf.equal(d, "cv"), tf.float32)
            speed = tf.math.log1p(inputs["Iws"]) * (1.0 - calm)
            rad = deg * (math.pi / 180.0)
            out["Wx"] = speed * tf.math.cos(rad)
            out["Wy"] = speed * tf.math.sin(rad)

        # ---- calendar (integer arithmetic first: float32 cannot hold epoch seconds exactly)
        if cfg.calendar:
            def cyc(prefix, phase):
                out[f"{prefix}_sin"] = tf.math.sin(2.0 * math.pi * phase)
                out[f"{prefix}_cos"] = tf.math.cos(2.0 * math.pi * phase)
            hour = tf.cast((ts // 3600) % 24, tf.float32)
            dow = tf.cast((ts // SECONDS_PER_DAY + 3) % 7, tf.float32)   # 1970-01-01 was a Thursday -> Mon=0
            yphase = tf.cast(ts % SECONDS_PER_YEAR, tf.float32) / SECONDS_PER_YEAR
            cyc("hour", hour / 24.0)
            cyc("dow", dow / 7.0)
            cyc("year", yphase)
        else:
            # the lab-style variant still gets the time of day, scaled 0-1 like every other column
            out["hour"] = tft.scale_to_0_1(tf.cast((ts // 3600) % 24, tf.float32))
        return out

    return preprocessing_fn


# --------------------------------------------------------------------------- pipeline
def run_pipeline(cfg: FeatureConfig, working_dir: str | os.PathLike, input_file=INPUT_FILE) -> dict:
    """Run the Beam/TFT pipeline and return timing and size statistics."""
    working_dir = str(working_dir)
    if os.path.exists(working_dir):
        shutil.rmtree(working_dir)
    t0 = time.perf_counter()
    with beam.Pipeline() as pipeline:
        with tft_beam.Context(temp_dir=os.path.join(working_dir, "tft_temp")):
            lines = (
                pipeline
                | "Read" >> beam.io.ReadFromText(str(input_file), coder=beam.coders.BytesCoder(), skip_header_lines=1)
                | "Clean" >> beam.Map(clean_fn)
            )
            parts = lines | "Split" >> beam.Partition(partition_fn, len(SPLITS))
            csv_tfxio = tfxio.BeamRecordCsvTFXIO(physical_format="text", column_names=RAW_COLUMNS, schema=RAW_SCHEMA)
            raw = {s: parts[i] | f"Decode_{s}" >> csv_tfxio.BeamSource() for i, s in enumerate(SPLITS)}
            meta = csv_tfxio.TensorAdapterConfig()

            (train_t, transformed_meta), transform_fn = (
                (raw["train"], meta)
                | tft_beam.AnalyzeAndTransformDataset(make_preprocessing_fn(cfg), output_record_batches=True)
            )
            transformed = {"train": train_t}
            for s in ("val", "test"):
                transformed[s], _ = ((raw[s], meta), transform_fn) | f"Transform_{s}" >> tft_beam.TransformDataset(
                    output_record_batches=True)

            encoder = RecordBatchToExamplesEncoder(transformed_meta.schema)
            for s in SPLITS:
                _ = (
                    transformed[s]
                    | f"Encode_{s}" >> beam.FlatMapTuple(lambda batch, _: encoder.encode(batch))
                    | f"Write_{s}" >> beam.io.WriteToTFRecord(os.path.join(working_dir, s), file_name_suffix=".tfrecord")
                )
            _ = transform_fn | "WriteTransformFn" >> tft_beam.WriteTransformFn(working_dir)
    seconds = time.perf_counter() - t0

    def size(pattern):
        return sum(os.path.getsize(p) for p in tf.io.gfile.glob(os.path.join(working_dir, pattern)))

    return {
        "config": cfg.name,
        "pipeline_s": seconds,
        "rows_per_s": sum(1 for _ in open(input_file)) / seconds,
        "raw_csv_kb": os.path.getsize(input_file) / 1024,
        "tfrecord_kb": size("*.tfrecord*") / 1024,
        "transform_graph_kb": sum(
            os.path.getsize(os.path.join(dp, f))
            for dp, _, fs in os.walk(os.path.join(working_dir, "transform_fn")) for f in fs) / 1024,
        "n_features": len([k for k in tft.TFTransformOutput(working_dir).transformed_feature_spec()
                           if k not in NON_INPUT_KEYS]),
        **{f"cfg_{k}": v for k, v in asdict(cfg).items() if k != "name"},
    }


def input_feature_names(tf_transform_output: tft.TFTransformOutput) -> list[str]:
    return sorted(k for k in tf_transform_output.transformed_feature_spec() if k not in NON_INPUT_KEYS)
