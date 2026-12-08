"""Independent check of the exported models and the reported numbers.

Run after the notebook:  python src/verify.py
It loads the files in models/ in a fresh process, re-scores them on the CIFAR-10
test set and checks them against reports/serving_metrics.csv. It also unit-tests
the distillation loss. Exits with code 1 if any check fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kd  # noqa: E402
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

failures = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        failures.append(msg)


def check_split():
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = kd.load_splits()
    check(len(x_tr) == 45000 and len(x_va) == 5000 and len(x_te) == 10000,
          f"split sizes {len(x_tr)}/{len(x_va)}/{len(x_te)} == 45000/5000/10000")
    check((np.bincount(y_va) == kd.VAL_PER_CLASS).all(), "validation set has 500 images per class")
    tr_hash = {hash(x.tobytes()) for x in x_tr}
    overlap = sum(hash(x.tobytes()) in tr_hash for x in x_va)
    # CIFAR-10 has a handful of exact duplicate images inside its training set, so allow a few
    check(overlap <= 10, f"train/val exact-duplicate images: {overlap} (<= 10 allowed for CIFAR's own duplicates)")
    return (x_te, y_te)


def check_loss():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 3, (512, 10)).astype("float32")
    t = rng.normal(0, 3, (512, 10)).astype("float32")
    y = rng.integers(0, 10, 512)
    T = 4.0
    ce, kl = kd.kd_loss_terms(tf.constant(y), tf.constant(s), tf.constant(t), T, scale_t2=True)
    pt, ps = kd.softmax_np(t.astype("float64") / T), kd.softmax_np(s.astype("float64") / T)
    kl_ref = T ** 2 * np.mean(np.sum(pt * (np.log(pt) - np.log(ps)), 1))
    ce_ref = -np.mean(np.log(kd.softmax_np(s.astype("float64"))[np.arange(512), y]))
    check(abs(float(kl) - kl_ref) < 1e-4 and abs(float(ce) - ce_ref) < 1e-4,
          f"loss matches numpy reference (KL*T^2 {float(kl):.5f} vs {kl_ref:.5f}, CE {float(ce):.5f} vs {ce_ref:.5f})")

    def gnorm(T, scale):
        v = tf.Variable(s)
        with tf.GradientTape() as tape:
            _, k = kd.kd_loss_terms(tf.constant(y), v, tf.constant(t), T, scale)
        return float(tf.norm(tape.gradient(k, v)))
    with_t2 = gnorm(8.0, True) / gnorm(1.0, True)
    without = gnorm(8.0, False) / gnorm(1.0, False)
    check(0.5 < with_t2 < 2.0 and without < 1 / 20,
          f"T^2 keeps the soft-gradient scale (T=8 vs T=1: {with_t2:.2f}x with T^2, {without:.4f}x without)")


def check_models(x_te, y_te):
    ref = pd.read_csv(kd.REPORTS_DIR / "serving_metrics.csv")
    teacher = keras.models.load_model(kd.MODELS_DIR / "teacher.keras")
    t_logits = kd.predict_logits(teacher, x_te)
    got = {}
    for i, r in ref.iterrows():
        path = kd.MODELS_DIR / r.file
        if path.suffix == ".keras":
            model = keras.models.load_model(path)
            logits = kd.predict_logits(model, x_te)
            got[r.file] = model
        else:
            logits = kd.tflite_logits(path.read_bytes(), x_te)
        m = kd.metrics_from_logits(logits, y_te, t_logits)
        ok = all(abs(m[k] - r[k]) < 2e-4 for k in ("accuracy", "nll", "ece", "teacher_agreement"))
        check(ok, f"{r.file}: accuracy {m['accuracy']:.4f} nll {m['nll']:.4f} ece {m['ece']:.4f} "
                  f"agreement {m['teacher_agreement']:.4f} match the report")
        ref.loc[i, "acc_now"] = m["accuracy"]

    s, sc, t = got["kd_student.keras"], got["student_scratch.keras"], got["teacher.keras"]
    check(kd.count_params(s) == kd.count_params(sc), "KD student and scratch student have the same architecture size")
    ratio = kd.count_params(t) / kd.count_params(s)
    check(ratio >= 10, f"teacher is {ratio:.1f}x larger than the student (params)")
    acc = ref.set_index("file").acc_now
    check(acc["teacher.keras"] > acc["kd_student.keras"], "teacher is more accurate than the student")
    drop = 100 * (acc["kd_student.keras"] - acc["kd_student_int8.tflite"])
    check(abs(drop) < 1.0, f"int8 TFLite student is within 1 point of the float student ({drop:+.2f} pts)")
    sizes = {f: (kd.MODELS_DIR / f).stat().st_size for f in acc.index}
    check(sizes["kd_student_int8.tflite"] * 10 < sizes["teacher.keras"],
          f"int8 student file is {sizes['teacher.keras'] / sizes['kd_student_int8.tflite']:.0f}x smaller than the teacher file")
    # A raw uint8-range image goes straight in: the model does its own rescaling
    p = kd.softmax_np(s.predict(x_te[:8].astype("float32"), verbose=0).astype("float64"))
    check(np.allclose(p.sum(1), 1) and np.isfinite(p).all(), "student accepts raw 0-255 pixels and returns valid logits")


def check_reported_claims():
    runs = pd.read_csv(kd.REPORTS_DIR / "all_student_runs.csv")
    w16 = runs[runs.width == 16].pivot(index="seed", columns="kind", values="test_accuracy")
    check(len(w16) == 3 and w16.notna().all().all(), "3 seeds for each width-16 method")
    d = (w16["kd"] - w16["scratch"]) * 100
    check(d.mean() > 0, f"tuned KD beats scratch on average over seeds ({d.mean():+.2f} pts, per seed {np.round(d.values, 2).tolist()})")


def main():
    x_te, y_te = check_split()
    check_loss()
    check_models(x_te, y_te)
    check_reported_claims()
    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
