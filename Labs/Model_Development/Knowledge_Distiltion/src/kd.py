"""Shared code for the extended knowledge-distillation lab (CIFAR-10).

Used by both Knowledge_Distillation_Extended.ipynb and src/verify.py, so the
data split, the models, the distillation loss and the metrics are defined once.
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=r"\s*Warning: tf.lite.Interpreter is deprecated")

import numpy as np
import tensorflow as tf
import keras
from keras import layers

LAB_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = LAB_DIR / "models"
REPORTS_DIR = LAB_DIR / "reports"
RUNS_DIR = REPORTS_DIR / "runs"
FIG_DIR = REPORTS_DIR / "figures"

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
NUM_CLASSES = 10
VAL_PER_CLASS = 500          # 5,000 validation images taken out of the 50,000 training images
SPLIT_SEED = 42
BATCH_SIZE = 128


# ----------------------------------------------------------------------------- data
def load_splits():
    """CIFAR-10 as uint8 arrays: train 45k / val 5k (500 per class, fixed seed) / test 10k."""
    (x, y), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y, y_test = y.ravel().astype("int64"), y_test.ravel().astype("int64")
    rng = np.random.default_rng(SPLIT_SEED)
    val_idx = np.concatenate([rng.choice(np.flatnonzero(y == c), VAL_PER_CLASS, replace=False)
                              for c in range(NUM_CLASSES)])
    mask = np.zeros(len(y), bool)
    mask[val_idx] = True
    return (x[~mask], y[~mask]), (x[mask], y[mask]), (x_test, y_test)


def _augment(img, label):
    """Random horizontal flip + 4-pixel reflect pad and random 32x32 crop."""
    img = tf.image.random_flip_left_right(img)
    img = tf.pad(img, [[4, 4], [4, 4], [0, 0]], mode="REFLECT")
    img = tf.image.random_crop(img, [32, 32, 3])
    return img, label


def make_ds(x, y, augment=False, shuffle=False, batch=BATCH_SIZE, seed=0):
    """tf.data pipeline. Images stay in 0..255 (float32); models rescale internally.

    Augmentation happens here, before the batch reaches the Distiller, so the
    teacher and the student always see the same augmented image.
    """
    ds = tf.data.Dataset.from_tensor_slices((x.astype("float32"), y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


# ----------------------------------------------------------------------------- models
def _conv_bn(x, filters, name):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def build_teacher(width=32, name="teacher"):
    """VGG-style CNN, 3 stages x 2 convs, BatchNorm + Dropout, outputs logits."""
    inp = keras.Input((32, 32, 3), name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)
    for s, (f, drop) in enumerate([(width, 0.2), (2 * width, 0.3), (4 * width, 0.4)]):
        x = _conv_bn(x, f, f"s{s}a")
        x = _conv_bn(x, f, f"s{s}b")
        x = layers.MaxPooling2D(name=f"s{s}_pool")(x)
        x = layers.Dropout(drop, name=f"s{s}_drop")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(4 * width, activation="relu", name="fc")(x)
    x = layers.Dropout(0.5, name="fc_drop")(x)
    out = layers.Dense(NUM_CLASSES, name="logits")(x)   # no softmax: KD needs raw logits
    return keras.Model(inp, out, name=name)


def build_student(width=16, name="student"):
    """Small CNN, 3 convs (one per stage), no dropout. Outputs logits."""
    inp = keras.Input((32, 32, 3), name="image")
    x = layers.Rescaling(1 / 255.0, name="rescale")(inp)
    for s, f in enumerate([width, 2 * width, 4 * width]):
        x = _conv_bn(x, f, f"s{s}")
        x = layers.MaxPooling2D(name=f"s{s}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    out = layers.Dense(NUM_CLASSES, name="logits")(x)
    return keras.Model(inp, out, name=name)


def count_params(model) -> int:
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def conv_macs(model) -> int:
    """Multiply-accumulates for one image (Conv2D + Dense layers only)."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, layers.Conv2D):
            _, h, w, c_out = layer.output.shape
            kh, kw, c_in, _ = layer.kernel.shape
            total += h * w * c_out * kh * kw * c_in
        elif isinstance(layer, layers.Dense):
            total += int(np.prod(layer.kernel.shape))
    return int(total)


# ----------------------------------------------------------------------------- distillation
def kd_loss_terms(y, student_logits, teacher_logits, temperature, scale_t2=True):
    """Return (hard CE, soft KL). Soft KL = KL(softmax(t/T) || softmax(s/T)), times T^2 if scale_t2.

    Hinton et al. (2015): the gradient of the soft term scales as 1/T^2, so it
    must be multiplied by T^2 to keep the two terms comparable when T changes.
    The original lab omits this factor.
    """
    ce = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, student_logits, from_logits=True))
    p_t = tf.nn.softmax(teacher_logits / temperature, axis=-1)
    log_p_t = tf.nn.log_softmax(teacher_logits / temperature, axis=-1)
    log_p_s = tf.nn.log_softmax(student_logits / temperature, axis=-1)
    kl = tf.reduce_mean(tf.reduce_sum(p_t * (log_p_t - log_p_s), axis=-1))
    if scale_t2:
        kl = kl * (temperature ** 2)
    return ce, kl


class Distiller(keras.Model):
    """Trains `student` on alpha * CE(y, s) + (1 - alpha) * T^2 * KL(teacher_T || student_T).

    Keras 3 version of the lab's Distiller: explicit metric trackers instead of
    the removed `compiled_metrics`, a `call` so `evaluate`/`predict` work, and a
    numerically stable log-softmax KL with the T^2 factor.
    """

    def __init__(self, student, teacher, alpha=0.5, temperature=4.0, scale_t2=True, **kw):
        super().__init__(**kw)
        self.student, self.teacher = student, teacher
        self.teacher.trainable = False
        self.alpha, self.temperature, self.scale_t2 = float(alpha), float(temperature), bool(scale_t2)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.ce_tracker = keras.metrics.Mean(name="student_loss")
        self.kl_tracker = keras.metrics.Mean(name="distillation_loss")
        self.acc = keras.metrics.SparseCategoricalAccuracy(name="accuracy")

    @property
    def metrics(self):
        return [self.loss_tracker, self.ce_tracker, self.kl_tracker, self.acc]

    def call(self, x, training=False):
        return self.student(x, training=training)

    def _kd_loss(self, y, s, t):
        ce, kl = kd_loss_terms(y, s, t, self.temperature, self.scale_t2)
        return self.alpha * ce + (1.0 - self.alpha) * kl, ce, kl

    def train_step(self, data):
        x, y = data
        t = self.teacher(x, training=False)          # frozen teacher, inference mode
        with tf.GradientTape() as tape:
            s = self.student(x, training=True)
            loss, ce, kl = self._kd_loss(y, s, t)
        grads = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        return self._update(loss, ce, kl, y, s)

    def test_step(self, data):
        x, y = data
        s = self.student(x, training=False)
        t = self.teacher(x, training=False)
        loss, ce, kl = self._kd_loss(y, s, t)
        return self._update(loss, ce, kl, y, s)

    def _update(self, loss, ce, kl, y, s):
        self.loss_tracker.update_state(loss)
        self.ce_tracker.update_state(ce)
        self.kl_tracker.update_state(kl)
        self.acc.update_state(y, s)
        return {m.name: m.result() for m in self.metrics}


# ----------------------------------------------------------------------------- training
def _optimizer(epochs, steps_per_epoch, lr=2e-3):
    sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=epochs * steps_per_epoch)
    return keras.optimizers.Adam(sched)


class EpochTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self._t)


def train(model_or_distiller, train_data, val_data, epochs, label_smoothing=0.0, verbose=2):
    """Fit a plain model (CE loss) or a Distiller. Returns (history dict, seconds per epoch list)."""
    (x_tr, y_tr), (x_va, y_va) = train_data, val_data
    steps = int(np.ceil(len(x_tr) / BATCH_SIZE))
    ds_tr = make_ds(x_tr, y_tr, augment=True, shuffle=True, seed=int(tf.random.uniform([], 0, 2**31 - 1, tf.int64)))
    ds_va = make_ds(x_va, y_va)
    opt = _optimizer(epochs, steps)
    if isinstance(model_or_distiller, Distiller):
        model_or_distiller.compile(optimizer=opt)
    else:
        if label_smoothing:
            # CategoricalCrossentropy supports label smoothing; SparseCategorical does not.
            loss = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=label_smoothing)
            ds_tr = ds_tr.map(lambda x, y: (x, tf.one_hot(y, NUM_CLASSES)))
            ds_va = ds_va.map(lambda x, y: (x, tf.one_hot(y, NUM_CLASSES)))
            metric = keras.metrics.CategoricalAccuracy(name="accuracy")
        else:
            loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        model_or_distiller.compile(optimizer=opt, loss=loss, metrics=[metric])
    timer = EpochTimer()
    hist = model_or_distiller.fit(ds_tr, validation_data=ds_va, epochs=epochs, verbose=verbose,
                                  callbacks=[timer], shuffle=False)
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}, timer.times


# ----------------------------------------------------------------------------- evaluation
def predict_logits(model, x, batch=512):
    return model.predict(make_ds(x, np.zeros(len(x), "int64"), batch=batch), verbose=0).astype("float64")


def ece(probs, y, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def softmax_np(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics_from_logits(logits, y, teacher_logits=None):
    probs = softmax_np(logits)
    out = {
        "accuracy": float((probs.argmax(1) == y).mean()),
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean()),
        "ece": ece(probs, y),
    }
    if teacher_logits is not None:
        out["teacher_agreement"] = float((logits.argmax(1) == teacher_logits.argmax(1)).mean())
    return out


# ----------------------------------------------------------------------------- run cache
def run_cached(name, fn, force=False):
    """Run `fn()` (returns a JSON-serialisable dict) once and cache it in reports/runs/<name>.json.

    Lets the notebook be re-executed without re-training every model.
    Set the environment variable KD_FORCE=1 to retrain everything.
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    if path.exists() and not force and os.environ.get("KD_FORCE") != "1":
        return json.loads(path.read_text())
    out = fn()
    path.write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- serving / latency
def save_for_serving(src_path, dst_path):
    """Re-save a trained .keras file with architecture + weights only (no optimizer state),
    so the file sizes of models trained with and without an optimizer attached are comparable."""
    model = keras.models.load_model(src_path, compile=False)
    model.save(dst_path)
    return model


class _QuietStderr:
    """Silence the TFLite converter's C++ log lines (they bypass TF_CPP_MIN_LOG_LEVEL)."""

    def __enter__(self):
        import sys
        sys.stderr.flush()
        self._saved = os.dup(2)
        self._null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._null, 2)

    def __exit__(self, *exc):
        os.dup2(self._saved, 2)
        os.close(self._saved)
        os.close(self._null)


def to_tflite(model, mode="fp32", rep_images=None):
    """Convert a Keras model to TFLite. mode: fp32 | dynamic (int8 weights) | int8 (int8 weights + activations)."""
    with _QuietStderr():
        return _to_tflite(model, mode, rep_images)


def _to_tflite(model, mode, rep_images):
    import tempfile
    tf.get_logger().setLevel("ERROR")
    tmp = tempfile.mkdtemp(prefix="kd_export_")
    model.export(tmp, format="tf_saved_model", verbose=False)    # Keras 3 -> SavedModel (variables frozen by converter)
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
    if mode in ("dynamic", "int8"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "int8":
        def rep():
            for i in range(0, len(rep_images), 1):
                yield [rep_images[i:i + 1].astype("float32")]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return conv.convert()


def tflite_logits(tflite_bytes, x, batch=256):
    interp = tf.lite.Interpreter(model_content=tflite_bytes, num_threads=1)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    res = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].astype("float32")
        interp.resize_tensor_input(inp["index"], xb.shape)
        interp.allocate_tensors()
        interp.set_tensor(inp["index"], xb)
        interp.invoke()
        res.append(interp.get_tensor(out["index"]))
    return np.concatenate(res).astype("float64")


def tflite_latency_ms(tflite_bytes, x_one, n=300, warmup=30):
    """Median single-image latency of the TFLite interpreter, 1 thread."""
    interp = tf.lite.Interpreter(model_content=tflite_bytes, num_threads=1)
    inp = interp.get_input_details()[0]
    interp.resize_tensor_input(inp["index"], x_one.shape)
    interp.allocate_tensors()
    interp.set_tensor(inp["index"], x_one.astype("float32"))
    for _ in range(warmup):
        interp.invoke()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        interp.invoke()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def keras_latency_ms(model, x, n=50, warmup=5):
    """Median latency of a compiled tf.function call on batch `x` (ms)."""
    f = tf.function(lambda t: model(t, training=False), reduce_retracing=True)
    xt = tf.constant(x.astype("float32"))
    for _ in range(warmup):
        f(xt).numpy()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f(xt).numpy()
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))
